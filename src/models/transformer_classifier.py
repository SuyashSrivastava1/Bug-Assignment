"""
src/models/transformer_classifier.py

Fine-tuned compact pretrained transformer classifier (Dipongkor & Moran, 2023):
distilroberta-base with a multi-class sequence classification head trained
end-to-end on (component: summary) -> developer_id over the training split.
"""

from __future__ import annotations

import json
import time
import random
from pathlib import Path

import numpy as np
import torch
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


class TransformerBugClassifier:
    """Fine-tuned distilroberta-base multi-class bug assignment classifier."""

    def __init__(
        self,
        model_name: str = "distilroberta-base",
        max_length: int = 64,
        revision: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.revision = (
            revision if revision is not None else PINNED_TRANSFORMER_REVISIONS.get(model_name)
        )
        self.tokenizer = None
        self.model = None
        self.class_ids: list[int] = []
        self.class_to_idx: dict[int, int] = {}
        self.device = torch.device("cpu")

    @staticmethod
    def _format_text(bug) -> str:
        return f"{bug.module}: {bug.description}"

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
    ) -> dict:
        """Fine-tune distilroberta-base on train_bugs (or load cached if data_hash matches)."""
        if save_dir is not None:
            save_path = Path(save_dir)
            meta_file = save_path / "meta.json"
            if meta_file.exists():
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("data_hash") == data_hash and meta.get("epochs") == epochs:
                    self.load(save_path)
                    return meta

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        train_dev_ids = sorted({resolutions[b.id] for b in train_bugs if b.id in resolutions})
        self.class_ids = train_dev_ids
        self.class_to_idx = {did: idx for idx, did in enumerate(train_dev_ids)}

        texts = [self._format_text(b) for b in train_bugs]
        labels = [self.class_to_idx[resolutions[b.id]] for b in train_bugs]

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                revision=self.revision,
                local_files_only=True,
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                revision=self.revision,
                num_labels=len(self.class_ids),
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
            "model_name": self.model_name,
            "num_classes": len(self.class_ids),
            "n_train": len(train_bugs),
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
            "data_hash": data_hash,
            "epoch_losses": epoch_losses,
            "train_time_s": train_time_s,
        }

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

    def load(self, save_dir: str | Path) -> None:
        save_path = Path(save_dir)
        if not save_path.exists() or not (save_path / "label_classes.json").exists():
            raise FileNotFoundError(
                f"Saved TransformerBugClassifier checkpoint not found at '{save_path}'. "
                f"Train the classifier first or run with --skip-transformer."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(str(save_path), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(save_path), local_files_only=True)
        self.model.to(self.device)
        self.model.eval()
        with open(save_path / "label_classes.json", "r", encoding="utf-8") as f:
            self.class_ids = [int(x) for x in json.load(f)]
        self.class_to_idx = {did: idx for idx, did in enumerate(self.class_ids)}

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
