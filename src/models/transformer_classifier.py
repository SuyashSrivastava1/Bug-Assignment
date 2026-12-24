"""
src/models/transformer_classifier.py

Fine-tuned compact pretrained transformer classifier (Dipongkor & Moran, 2023):
distilroberta-base with a multi-class sequence classification head trained
end-to-end on (component: summary) -> developer_id over the training split.

Checkpoint Provenance Policy (schema_version = 2):
- Strictly enforced for cache reuse (any mismatch invalidates cache and retrains):
    schema_version, model_name, revision, data_hash, train_bug_ids_hash,
    n_train, num_classes, class_ids_hash, epochs, batch_size, lr, seed,
    max_length, tokenizer_identity (class_name, model_name, revision,
    vocab_size, pad_token_id), model_config (model_type, num_labels).
- Required in meta.json as informational environment provenance (validated for
  presence and non-empty string type; also compared if explicitly passed in
  expected_meta or strict_env=True):
    torch_version, transformers_version, trained_at_utc.
- Post-load verification in load() confirms the loaded local tokenizer
  (class_name, vocab_size, pad_token_id) and loaded local model.config
  (model_type, num_labels, vocab_size, hidden_size) match meta.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)


class _BugTextDataset(Dataset):
    def __init__(self, encodings: list[dict], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[dict, int]:
        return self.encodings[idx], self.labels[idx]


def _collate_batch(batch: list[tuple[dict, int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(item[0]["input_ids"]) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.empty(bsz, dtype=torch.long)

    for i, (enc, lbl) in enumerate(batch):
        seq_len = len(enc["input_ids"])
        input_ids[i, :seq_len] = torch.tensor(enc["input_ids"], dtype=torch.long)
        attention_mask[i, :seq_len] = torch.tensor(enc["attention_mask"], dtype=torch.long)
        labels[i] = lbl

    return input_ids, attention_mask, labels


PINNED_TRANSFORMER_REVISIONS: dict[str, str] = {
    "distilroberta-base": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
}

CHECKPOINT_SCHEMA_VERSION: int = 2

REQUIRED_CACHE_KEYS: tuple[str, ...] = (
    "schema_version",
    "model_name",
    "revision",
    "data_hash",
    "train_bug_ids_hash",
    "n_train",
    "num_classes",
    "class_ids_hash",
    "epochs",
    "batch_size",
    "lr",
    "seed",
    "max_length",
    "tokenizer_identity",
    "model_config",
    "torch_version",
    "transformers_version",
    "trained_at_utc",
)

REQUIRED_TOKENIZER_IDENTITY_KEYS: tuple[str, ...] = (
    "class_name",
    "model_name",
    "revision",
    "vocab_size",
    "pad_token_id",
)

INFORMATIONAL_ENV_KEYS: tuple[str, ...] = (
    "torch_version",
    "transformers_version",
    "trained_at_utc",
)


def _sha256_json(obj) -> str:
    payload = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_bug_ids_hash(bugs: list) -> str:
    """Deterministic SHA-256 over the ordered training bug IDs."""
    return _sha256_json([str(b.id) for b in bugs])


def compute_class_ids_hash(class_ids: list[int]) -> str:
    """Deterministic SHA-256 over the ordered developer class IDs."""
    return _sha256_json([int(c) for c in class_ids])


def compute_training_data_hash(train_bugs: list, resolutions: dict) -> str:
    """Deterministic fallback SHA-256 over ordered training bug content and labels."""
    records = [
        [str(b.id), str(b.module), str(b.description), int(resolutions[b.id])]
        for b in train_bugs
        if b.id in resolutions
    ]
    return _sha256_json(records)[:16]


class TransformerBugClassifier:
    """Fine-tuned distilroberta-base multi-class bug assignment classifier."""

    def __init__(
        self,
        model_name: str = "distilroberta-base",
        max_length: int = 64,
        revision: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = int(max_length)
        self.revision = (
            revision if revision is not None else PINNED_TRANSFORMER_REVISIONS.get(model_name)
        )
        self.tokenizer = None
        self.model = None
        self.class_ids: list[int] = []
        self.class_to_idx: dict[int, int] = {}
        self.checkpoint_meta: dict | None = None
        self.device = torch.device("cpu")

    @staticmethod
    def _format_text(bug) -> str:
        return f"{bug.module}: {bug.description}"

    def _build_expected_cache_spec(
        self,
        train_bugs: list,
        train_dev_ids: list[int],
        data_hash: str,
        epochs: int,
        batch_size: int,
        lr: float,
        seed: int,
        strict_env: bool = False,
    ) -> dict:
        spec = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_name": self.model_name,
            "revision": self.revision,
            "data_hash": data_hash,
            "train_bug_ids_hash": compute_bug_ids_hash(train_bugs),
            "n_train": len(train_bugs),
            "num_classes": len(train_dev_ids),
            "class_ids_hash": compute_class_ids_hash(train_dev_ids),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "seed": int(seed),
            "max_length": int(self.max_length),
        }
        if strict_env:
            spec["torch_version"] = torch.__version__
            spec["transformers_version"] = transformers.__version__
        return spec

    @staticmethod
    def validate_checkpoint_meta(
        meta: dict,
        expected: dict,
        label_classes: list[int] | None = None,
    ) -> tuple[bool, list[str]]:
        """
        Validate a saved checkpoint's meta.json against an expected training spec.
        Returns (is_valid, list_of_mismatch_reasons).
        """
        if not isinstance(meta, dict):
            return False, ["meta.json is not a JSON object"]

        reasons: list[str] = []
        for key in REQUIRED_CACHE_KEYS:
            if key not in meta:
                reasons.append(f"missing required key '{key}'")

        if reasons:
            return False, reasons

        # Validate required informational environment strings are non-empty
        for env_key in INFORMATIONAL_ENV_KEYS:
            val = meta.get(env_key)
            if not isinstance(val, str) or not val.strip():
                reasons.append(f"invalid or empty '{env_key}': {val!r}")

        # Validate tokenizer_identity structure & base-model provenance
        tok_id = meta.get("tokenizer_identity")
        if not isinstance(tok_id, dict):
            reasons.append("tokenizer_identity must be a dict")
        else:
            for tk in REQUIRED_TOKENIZER_IDENTITY_KEYS:
                if tk not in tok_id:
                    reasons.append(f"tokenizer_identity missing required key '{tk}'")
            if not isinstance(tok_id.get("class_name"), str) or not tok_id.get("class_name"):
                reasons.append("tokenizer_identity.class_name must be a non-empty string")
            if not isinstance(tok_id.get("vocab_size"), int) or tok_id.get("vocab_size", 0) <= 0:
                reasons.append(f"tokenizer_identity.vocab_size must be a positive int, got {tok_id.get('vocab_size')!r}")
            if "model_name" in expected and tok_id.get("model_name") != expected["model_name"]:
                reasons.append(
                    f"tokenizer_identity.model_name mismatch: {tok_id.get('model_name')!r} != {expected['model_name']!r}"
                )
            if "revision" in expected and tok_id.get("revision") != expected["revision"]:
                reasons.append(
                    f"tokenizer_identity.revision mismatch: {tok_id.get('revision')!r} != {expected['revision']!r}"
                )

        # Validate model_config structure & consistency with num_classes
        mcfg = meta.get("model_config")
        if not isinstance(mcfg, dict) or not mcfg:
            reasons.append("model_config must be a non-empty dict")
        else:
            if not isinstance(mcfg.get("model_type"), str) or not mcfg.get("model_type"):
                reasons.append("model_config missing non-empty 'model_type'")
            if mcfg.get("num_labels") != meta.get("num_classes"):
                reasons.append(
                    f"model_config.num_labels {mcfg.get('num_labels')!r} != num_classes {meta.get('num_classes')!r}"
                )

        # Compare every expected provenance/hyperparameter field
        for key, exp_val in expected.items():
            actual_val = meta.get(key)
            if key == "lr":
                try:
                    if abs(float(actual_val) - float(exp_val)) > 1e-12:
                        reasons.append(f"lr mismatch: {actual_val!r} != {exp_val!r}")
                except (TypeError, ValueError):
                    reasons.append(f"lr invalid: {actual_val!r}")
            else:
                if actual_val != exp_val:
                    reasons.append(f"{key} mismatch: {actual_val!r} != {exp_val!r}")

        # Cross-check label_classes.json against recorded class_ids_hash & num_classes
        if label_classes is not None:
            try:
                int_classes = [int(x) for x in label_classes]
            except (TypeError, ValueError):
                reasons.append("label_classes.json contains non-integer class IDs")
            else:
                if len(int_classes) != meta.get("num_classes"):
                    reasons.append(
                        f"label_classes length {len(int_classes)} != num_classes {meta.get('num_classes')}"
                    )
                if compute_class_ids_hash(int_classes) != meta.get("class_ids_hash"):
                    reasons.append("label_classes.json hash does not match meta.json class_ids_hash")

        return len(reasons) == 0, reasons

    @staticmethod
    def _verify_loaded_objects_against_meta(tokenizer, model, meta: dict) -> list[str]:
        """Verify that loaded tokenizer & model.config match saved meta.json."""
        reasons: list[str] = []
        tok_meta = meta.get("tokenizer_identity", {})
        actual_tok_cls = type(tokenizer).__name__
        if tok_meta.get("class_name") and actual_tok_cls != tok_meta["class_name"]:
            reasons.append(
                f"loaded tokenizer class {actual_tok_cls!r} != meta.json {tok_meta['class_name']!r}"
            )
        actual_vocab = getattr(tokenizer, "vocab_size", None)
        if actual_vocab is not None and tok_meta.get("vocab_size") is not None:
            if int(actual_vocab) != int(tok_meta["vocab_size"]):
                reasons.append(
                    f"loaded tokenizer vocab_size {actual_vocab} != meta.json {tok_meta['vocab_size']}"
                )
        actual_pad = getattr(tokenizer, "pad_token_id", None)
        if actual_pad != tok_meta.get("pad_token_id"):
            reasons.append(
                f"loaded tokenizer pad_token_id {actual_pad!r} != meta.json {tok_meta.get('pad_token_id')!r}"
            )

        cfg = getattr(model, "config", None)
        mcfg = meta.get("model_config", {})
        if cfg is not None and isinstance(mcfg, dict):
            for field in ("model_type", "num_labels", "vocab_size", "hidden_size"):
                if field in mcfg:
                    actual_val = getattr(cfg, field, None)
                    if actual_val is not None and actual_val != mcfg[field]:
                        reasons.append(
                            f"loaded model.config.{field} {actual_val!r} != meta.json {mcfg[field]!r}"
                        )
        return reasons

    def _try_load_cached_checkpoint(self, save_path: Path, expected: dict) -> dict | None:
        """
        Attempt to validate and load a cached fine-tuned checkpoint from save_path.
        Returns loaded meta dict if valid, or None if missing/corrupted/incompatible.
        """
        meta_file = save_path / "meta.json"
        classes_file = save_path / "label_classes.json"
        if not meta_file.exists() or not classes_file.exists():
            return None
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            with open(classes_file, "r", encoding="utf-8") as f:
                saved_classes = json.load(f)
        except (OSError, ValueError, TypeError):
            return None

        is_valid, _reasons = self.validate_checkpoint_meta(
            meta, expected, label_classes=saved_classes
        )
        if not is_valid:
            return None

        try:
            self.load(save_path, expected_meta=expected)
        except (FileNotFoundError, ValueError, OSError):
            return None
        return meta

    def _load_pretrained_base(self, num_labels: int) -> None:
        """
        Operation 1: Load pretrained base tokenizer & classification model strictly
        from the pinned HuggingFace revision in the local cache (local_files_only=True).
        """
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                revision=self.revision,
                local_files_only=True,
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                revision=self.revision,
                num_labels=num_labels,
                local_files_only=True,
            )
        except OSError as exc:
            rev_flag = f" --revision {self.revision}" if self.revision else ""
            raise FileNotFoundError(
                f"Pretrained weights for '{self.model_name}' (revision={self.revision!r}) were not found in the local "
                f"HuggingFace cache (local_files_only=True). Pre-download via:\n"
                f"  huggingface-cli download {self.model_name}{rev_flag}\n"
                f"or run with --skip-transformer."
            ) from exc

    def _extract_tokenizer_identity(self) -> dict:
        return {
            "class_name": type(self.tokenizer).__name__,
            "model_name": self.model_name,
            "revision": self.revision,
            "name_or_path": str(getattr(self.tokenizer, "name_or_path", self.model_name)),
            "vocab_size": int(getattr(self.tokenizer, "vocab_size", 0) or 0),
            "pad_token_id": (
                int(self.tokenizer.pad_token_id)
                if getattr(self.tokenizer, "pad_token_id", None) is not None
                else None
            ),
        }

    def _extract_model_config(self) -> dict:
        cfg = getattr(self.model, "config", None)
        if cfg is None:
            return {}
        keys = (
            "model_type",
            "architectures",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "vocab_size",
            "max_position_embeddings",
            "num_labels",
        )
        out = {}
        for k in keys:
            val = getattr(cfg, k, None)
            if val is not None:
                out[k] = val
        return out

    def fit(
        self,
        train_bugs: list,
        resolutions: dict,
        save_dir: str | Path | None = None,
        data_hash: str = "",
        epochs: int = 5,
        batch_size: int = 32,
        lr: float = 5e-5,
        seed: int = 42,
        strict_env: bool = False,
    ) -> dict:
        """Fine-tune distilroberta-base on train_bugs (or load cached if full provenance matches)."""
        resolved_data_hash = data_hash if data_hash else compute_training_data_hash(train_bugs, resolutions)
        train_dev_ids = sorted({resolutions[b.id] for b in train_bugs if b.id in resolutions})
        expected_spec = self._build_expected_cache_spec(
            train_bugs=train_bugs,
            train_dev_ids=train_dev_ids,
            data_hash=resolved_data_hash,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            strict_env=strict_env,
        )

        if save_dir is not None:
            cached_meta = self._try_load_cached_checkpoint(Path(save_dir), expected_spec)
            if cached_meta is not None:
                return cached_meta

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.class_ids = train_dev_ids
        self.class_to_idx = {did: idx for idx, did in enumerate(train_dev_ids)}

        texts = [self._format_text(b) for b in train_bugs]
        labels = [self.class_to_idx[resolutions[b.id]] for b in train_bugs]

        self._load_pretrained_base(num_labels=len(self.class_ids))
        self.model.to(self.device)

        encodings = [
            self.tokenizer(t, truncation=True, max_length=self.max_length)
            for t in texts
        ]
        dataset = _BugTextDataset(encodings, labels)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 1
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda b: _collate_batch(b, pad_id),
        )

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(0.1 * total_steps)),
            num_training_steps=total_steps,
        )

        t0 = time.perf_counter()
        self.model.train()
        epoch_losses = []
        for ep in range(1, epochs + 1):
            ep_loss = 0.0
            for input_ids, attention_mask, y_batch in loader:
                optimizer.zero_grad()
                outputs = self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attention_mask.to(self.device),
                    labels=y_batch.to(self.device),
                )
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                ep_loss += float(loss.item())
            avg_loss = ep_loss / max(len(loader), 1)
            epoch_losses.append(round(avg_loss, 4))
            print(f"    [DistilRoBERTa] Epoch {ep}/{epochs} | Loss: {avg_loss:.4f} | Elapsed: {time.perf_counter()-t0:.1f}s", flush=True)

        train_time_s = round(time.perf_counter() - t0, 2)
        meta = {
            **expected_spec,
            "tokenizer_identity": self._extract_tokenizer_identity(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "model_config": self._extract_model_config(),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "epoch_losses": epoch_losses,
            "train_time_s": train_time_s,
        }
        self.checkpoint_meta = meta

        if save_dir is not None:
            self.save(save_dir, meta)
        return meta

    def save(self, save_dir: str | Path, meta: dict) -> None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(save_path))
        self.tokenizer.save_pretrained(str(save_path))
        with open(save_path / "label_classes.json", "w", encoding="utf-8") as f:
            json.dump(self.class_ids, f)
        with open(save_path / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def load(self, save_dir: str | Path, expected_meta: dict | None = None) -> dict:
        """
        Operation 2: Load a previously fine-tuned local checkpoint from save_dir and
        validate its provenance metadata and loaded tokenizer/model.config against
        this instance's base model/revision (and optional expected_meta).
        Never falls back to untrained base weights.
        """
        save_path = Path(save_dir)
        classes_file = save_path / "label_classes.json"
        meta_file = save_path / "meta.json"
        if not save_path.exists() or not classes_file.exists():
            raise FileNotFoundError(
                f"Saved TransformerBugClassifier checkpoint not found at '{save_path}'. "
                f"Train the classifier first or run with --skip-transformer."
            )
        if not meta_file.exists():
            raise ValueError(
                f"Saved TransformerBugClassifier checkpoint at '{save_path}' is missing required 'meta.json' provenance metadata."
            )

        try:
            with open(classes_file, "r", encoding="utf-8") as f:
                saved_classes = json.load(f)
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(
                f"Corrupted checkpoint metadata in '{save_path}': {exc}"
            ) from exc

        check_spec = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_name": self.model_name,
            "revision": self.revision,
            "max_length": self.max_length,
        }
        if expected_meta:
            if not isinstance(expected_meta, dict):
                raise ValueError("expected_meta must be a dict.")
            # Never allow expected_meta to override the constructed classifier's identity
            for id_key, clf_val in (
                ("model_name", self.model_name),
                ("revision", self.revision),
                ("max_length", self.max_length),
            ):
                if id_key in expected_meta:
                    exp_val = expected_meta[id_key]
                    if id_key == "max_length" and isinstance(exp_val, bool):
                        raise ValueError(
                            f"expected_meta['max_length'] must be a positive int, not bool ({exp_val!r})."
                        )
                    if exp_val != clf_val:
                        raise ValueError(
                            f"expected_meta['{id_key}'] ({exp_val!r}) conflicts with "
                            f"classifier {id_key} ({clf_val!r}); refusing to override classifier identity."
                        )
            for k, v in expected_meta.items():
                if k not in ("model_name", "revision", "max_length"):
                    check_spec[k] = v

        is_valid, reasons = self.validate_checkpoint_meta(
            meta, check_spec, label_classes=saved_classes
        )
        if not is_valid:
            raise ValueError(
                f"Incompatible or corrupted Transformer checkpoint at '{save_path}': "
                + "; ".join(reasons)
            )

        loaded_tok = AutoTokenizer.from_pretrained(str(save_path), local_files_only=True)
        loaded_model = AutoModelForSequenceClassification.from_pretrained(str(save_path), local_files_only=True)

        obj_reasons = self._verify_loaded_objects_against_meta(loaded_tok, loaded_model, meta)
        if obj_reasons:
            raise ValueError(
                f"Loaded Transformer checkpoint at '{save_path}' does not match meta.json: "
                + "; ".join(obj_reasons)
            )

        self.tokenizer = loaded_tok
        self.model = loaded_model
        self.model.to(self.device)
        self.model.eval()
        self.class_ids = [int(x) for x in saved_classes]
        self.class_to_idx = {did: idx for idx, did in enumerate(self.class_ids)}
        self.checkpoint_meta = meta
        return meta

    def predict_logits(self, bugs: list, batch_size: int = 32) -> np.ndarray:
        """Return (len(bugs), num_classes) logits matrix via single forward pass per bug."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("TransformerBugClassifier is not fitted or loaded. Call fit() or load() first.")
        self.model.eval()
        texts = [self._format_text(b) for b in bugs]
        all_logits = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start:start + batch_size]
                enc = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                out = self.model(
                    input_ids=enc["input_ids"].to(self.device),
                    attention_mask=enc["attention_mask"].to(self.device),
                )
                all_logits.append(out.logits.cpu().numpy())
        return np.vstack(all_logits)

    def rank_test_bugs(self, test_bugs: list, cand_pools: list[list[int]] | None = None) -> tuple[list[list[int]], list[list[int]]]:
        """Return (rankings_full_pool, rankings_candidate_space)."""
        logits = self.predict_logits(test_bugs)
        class_arr = np.array(self.class_ids, dtype=int)

        rankings_full = []
        rankings_cand = []
        for i in range(len(test_bugs)):
            row = logits[i]
            rankings_full.append(list(class_arr[np.argsort(row)[::-1]]))
            if cand_pools is not None:
                cands = cand_pools[i]
                scored = sorted(
                    cands,
                    key=lambda cid: float(row[self.class_to_idx[cid]]) if cid in self.class_to_idx else -1e9,
                    reverse=True,
                )
                rankings_cand.append(scored)

        return rankings_full, rankings_cand
