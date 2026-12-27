"""
scripts/run_latency_benchmark.py

Hardware-Verified CPU End-to-End Inference Latency Benchmark:
- Records exact hardware & software specs (CPU model, physical/logical cores, RAM, OS,
  Python, NumPy, SciPy, scikit-learn, XGBoost, PyTorch, Transformers, SentenceTransformers).
- Measures single-bug (batch_size=1) CPU end-to-end inference latency (mean, median, p95, std
  in ms/bug) across K in {5, 10, 15, 20, 25, 30}, broken down by:
    1. encoding_ms (SBERT encode + TF-IDF transform)
    2. similarity_search_ms (dense + sparse cosine + hybrid combine + top-K argsort)
    3. feature_extraction_ms (candidate set + prototype cosine + temporal stats + 19-dim matrix)
    4. xgb_predict_ms (XGBRanker.predict + ranking sort)
    5. total_e2e_ms
- Measures single-bug CPU inference latency for Fine-Tuned DistilRoBERTa (Dipongkor & Moran, 2023)
  broken down into tokenization_ms, forward_pass_ms, total_e2e_ms.
- Also measures WSM-SPW and Alkhazi et al. (2020) single-bug CPU latency at K=20.

Run from project root:
    python scripts/run_latency_benchmark.py --datasets eclipse
    python scripts/run_latency_benchmark.py --datasets eclipse thunderbird firefox core
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import psutil
import scipy
import sentence_transformers
import sklearn
import torch
import transformers
import xgboost as xgb
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.dataset_utils import DATASETS, load_canonical_split
from src.models.assigner import BugAssigner
from src.models.ltr_data_builder import LTRDataBuilder
from src.models.ltr_trainer import LTRTrainer
from src.models.alkhazi_ltr import AlkhaziLTRBaseline
from src.models.transformer_classifier import (
    TransformerBugClassifier,
    PINNED_TRANSFORMER_REVISIONS,
    compute_bug_ids_hash,
    compute_class_ids_hash,
    compute_training_data_hash,
)


def get_hardware_specs() -> dict:
    cpu_brand = platform.processor()
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu_brand = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass

    vm = psutil.virtual_memory()
    return {
        "cpu_model": cpu_brand,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(vm.total / 1e9, 2),
        "ram_gib": round(vm.total / (1024 ** 3), 2),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "pytorch": torch.__version__,
        "pytorch_cuda_available": bool(torch.cuda.is_available()),
        "pytorch_num_threads": int(torch.get_num_threads()),
        "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
    }


def summarize_ms(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "std_ms": round(float(arr.std()), 3),
    }


def benchmark_ltr_across_k(
    assigner: BugAssigner,
    test_bugs: list,
    k_values: list[int],
    n_warmup: int = 10,
) -> dict:
    """Measure stage-by-stage single-bug CPU latency across K values."""
    # Force CPU for SentenceTransformer
    try:
        assigner._dense_model.to("cpu")
    except Exception:
        pass

    def _run_one(bug, k: int):
        t0 = time.perf_counter()
        new_dense = assigner._dense_model.encode([bug.description], show_progress_bar=False)
        t_sbert = time.perf_counter()
        new_sparse = assigner._sparse_model.transform([bug.description])
        t1 = time.perf_counter()

        sim_dense = cosine_similarity(new_dense, assigner._historical_dense)[0]
        t_dense = time.perf_counter()
        sim_sparse = cosine_similarity(new_sparse, assigner._historical_sparse)[0]
        similarities = (sim_dense * assigner.alpha) + (sim_sparse * (1.0 - assigner.alpha))
        resolved_state = assigner._resolve_temporal_state(bug, None)
        if resolved_state is not None:
            obs_dev_ids, eff_elig, _, _ = resolved_state
            similarities = similarities.copy()
            similarities[~eff_elig] = -1.0
        else:
            obs_dev_ids = None
        top_k_indices = similarities.argsort()[-k:][::-1]
        t2 = time.perf_counter()

        candidate_ids = set()
        for idx in top_k_indices:
            if similarities[idx] < 0:
                continue
            if obs_dev_ids is not None:
                did = int(obs_dev_ids[idx])
                if did > 0:
                    candidate_ids.add(did)
            else:
                hb = assigner._historical_bugs[idx]
                if hb.id in assigner._resolutions:
                    candidate_ids.add(assigner._resolutions[hb.id])

        available = [d for d in assigner._active_developers if d.id in candidate_ids]
        if not available:
            available = list(assigner._active_developers)

        t_spw0 = time.perf_counter()
        raw_sims = cosine_similarity(new_dense, assigner._prototype_vectors)[0]
        prototype_scores = list((raw_sims + 1.0) / 2.0)
        t_spw1 = time.perf_counter()

        rows = []
        for dev in available:
            valid_indices, exp, ft, ds, comp_match = assigner._get_temporal_stats(
                dev, bug, None, resolved_state=resolved_state
            )
            if len(valid_indices) > 0:
                sims_dev = similarities[valid_indices]
                knn_aff = float(sims_dev.mean())
                sim_max = float(sims_dev.max())
            else:
                knn_aff = 0.0
                sim_max = 0.0
            rows.append([
                exp, ft, dev.success_rate, dev.workload, ds, knn_aff,
                1.0 if comp_match else 0.0, float(len(valid_indices)), sim_max, knn_aff,
                1.0 if bug.severity == "critical" else 0.0,
                1.0 if bug.severity == "normal" else 0.0,
                1.0 if bug.severity == "minor" else 0.0,
                *prototype_scores,
            ])
        X = np.array(rows, dtype=float)
        t3 = time.perf_counter()

        scores = assigner._ltr_model.predict(X)
        _ = scores.argsort()[::-1]
        t4 = time.perf_counter()

        return {
            "encoding_ms": (t1 - t0) * 1000.0,
            "similarity_search_ms": (t2 - t1) * 1000.0,
            "feature_extraction_ms": (t3 - t2) * 1000.0,
            "xgb_predict_ms": (t4 - t3) * 1000.0,
            "total_e2e_ms": (t4 - t0) * 1000.0,
            "sbert_encode_ms": (t_sbert - t0) * 1000.0,
            "tfidf_transform_ms": (t1 - t_sbert) * 1000.0,
            "dense_search_ms": (t_dense - t1) * 1000.0,
            "sparse_search_ms": (t2 - t_dense) * 1000.0,
            "spw_prototype_scoring_ms": (t_spw1 - t_spw0) * 1000.0,
            "candidate_feature_construction_ms": ((t_spw0 - t2) + (t3 - t_spw1)) * 1000.0,
            "n_candidates": len(available),
        }

    # Warmup
    for b in test_bugs[:n_warmup]:
        _run_one(b, k=20)

    results_by_k = {}
    for k in k_values:
        records = [_run_one(b, k=k) for b in test_bugs]
        results_by_k[str(k)] = {
            "encoding": summarize_ms([r["encoding_ms"] for r in records]),
            "similarity_search": summarize_ms([r["similarity_search_ms"] for r in records]),
            "feature_extraction": summarize_ms([r["feature_extraction_ms"] for r in records]),
            "xgb_predict": summarize_ms([r["xgb_predict_ms"] for r in records]),
            "total_e2e": summarize_ms([r["total_e2e_ms"] for r in records]),
            "stage_breakdown": {
                "sbert_encode": summarize_ms([r["sbert_encode_ms"] for r in records]),
                "tfidf_transform": summarize_ms([r["tfidf_transform_ms"] for r in records]),
                "dense_search": summarize_ms([r["dense_search_ms"] for r in records]),
                "sparse_search": summarize_ms([r["sparse_search_ms"] for r in records]),
                "spw_prototype_scoring": summarize_ms([r["spw_prototype_scoring_ms"] for r in records]),
                "candidate_feature_construction": summarize_ms([r["candidate_feature_construction_ms"] for r in records]),
                "xgb_predict": summarize_ms([r["xgb_predict_ms"] for r in records]),
            },
            "avg_candidates": round(float(np.mean([r["n_candidates"] for r in records])), 2),
        }
    return results_by_k


def benchmark_ltr_recency_k20(
    assigner: BugAssigner,
    recency_model,
    test_bugs: list,
    n_warmup: int = 10,
) -> dict:
    """Measure single-bug CPU latency for Hybrid SPW + LTR + Recency at K=20."""
    try:
        assigner._dense_model.to("cpu")
    except Exception:
        pass

    def _run_one(bug):
        t0 = time.perf_counter()
        new_dense = assigner._dense_model.encode([bug.description], show_progress_bar=False)
        new_sparse = assigner._sparse_model.transform([bug.description])
        sim_dense = cosine_similarity(new_dense, assigner._historical_dense)[0]
        sim_sparse = cosine_similarity(new_sparse, assigner._historical_sparse)[0]
        similarities = (sim_dense * assigner.alpha) + (sim_sparse * (1.0 - assigner.alpha))
        resolved_state = assigner._resolve_temporal_state(bug, None)
        if resolved_state is not None:
            obs_dev_ids, eff_elig, _, _ = resolved_state
            similarities = similarities.copy()
            similarities[~eff_elig] = -1.0
            top_k_indices = similarities.argsort()[-20:][::-1]
            candidate_ids = {
                int(obs_dev_ids[idx])
                for idx in top_k_indices
                if similarities[idx] >= 0 and int(obs_dev_ids[idx]) > 0
            }
        else:
            top_k_indices = similarities.argsort()[-20:][::-1]
            candidate_ids = {
                assigner._resolutions[assigner._historical_bugs[idx].id]
                for idx in top_k_indices
                if similarities[idx] >= 0 and assigner._historical_bugs[idx].id in assigner._resolutions
            }
        available = [d for d in assigner._active_developers if d.id in candidate_ids] or list(assigner._active_developers)
        cand_data, _ = assigner._build_candidate_features_from_retrieval(
            bug, None, new_dense, similarities, available, include_recency=True, resolved_state=resolved_state
        )
        X = np.array([f for _, f in cand_data], dtype=float)
        scores = recency_model.predict(X)
        _ = scores.argsort()[::-1]
        return (time.perf_counter() - t0) * 1000.0

    for b in test_bugs[:n_warmup]:
        _run_one(b)
    times = [_run_one(b) for b in test_bugs]
    return summarize_ms(times)


def build_expected_transformer_meta(
    train_bugs: list,
    resolutions: dict,
    data_hash: str,
    model_name: str = "distilroberta-base",
    revision: str | None = None,
    max_length: int = 48,
) -> dict:
    """Build expected dataset/model provenance spec for Transformer latency benchmarking."""
    resolved_revision = (
        revision if revision is not None else PINNED_TRANSFORMER_REVISIONS.get(model_name)
    )
    train_dev_ids = sorted({resolutions[b.id] for b in train_bugs if b.id in resolutions})
    resolved_data_hash = (
        data_hash if data_hash else compute_training_data_hash(train_bugs, resolutions)
    )
    return {
        "model_name": model_name,
        "revision": resolved_revision,
        "max_length": int(max_length),
        "data_hash": resolved_data_hash,
        "train_bug_ids_hash": compute_bug_ids_hash(train_bugs),
        "n_train": len(train_bugs),
        "num_classes": len(train_dev_ids),
        "class_ids_hash": compute_class_ids_hash(train_dev_ids),
    }


REQUIRED_LATENCY_EXPECTED_KEYS: tuple[str, ...] = (
    "model_name",
    "revision",
    "max_length",
    "data_hash",
    "train_bug_ids_hash",
    "n_train",
    "num_classes",
    "class_ids_hash",
)

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _is_sha256_hex(val) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in _HEX_CHARS for c in val)


def _is_positive_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def validate_latency_expected_meta(
    expected_meta: dict,
    clf: TransformerBugClassifier,
) -> None:
    """
    Validate that:
    1. The constructed classifier uses a supported model in PINNED_TRANSFORMER_REVISIONS
       at its exact documented pinned revision (rejecting 'main', tags, arbitrary SHAs,
       or unsupported models in the canonical latency benchmark).
    2. expected_meta contains all required dataset-identity keys with valid types/values.
    3. expected_meta agrees with the constructed classifier's normalized identity
       (model_name, pinned revision, max_length) before any checkpoint load.
    """
    if clf.model_name not in PINNED_TRANSFORMER_REVISIONS:
        raise ValueError(
            f"benchmark_transformer() unsupported model_name {clf.model_name!r}; "
            f"canonical latency benchmark requires a pinned model in {sorted(PINNED_TRANSFORMER_REVISIONS)}."
        )
    pinned_rev = PINNED_TRANSFORMER_REVISIONS[clf.model_name]
    if clf.revision != pinned_rev:
        raise ValueError(
            f"benchmark_transformer() unpinned revision {clf.revision!r} for '{clf.model_name}'; "
            f"canonical latency benchmark requires exact pinned revision {pinned_rev!r}."
        )

    if not isinstance(expected_meta, dict):
        raise ValueError("benchmark_transformer() expected_meta must be a dict.")

    missing_expected = [k for k in REQUIRED_LATENCY_EXPECTED_KEYS if k not in expected_meta]
    if missing_expected:
        raise ValueError(
            f"benchmark_transformer() expected_meta is missing required dataset-identity keys: {missing_expected}"
        )

    errors: list[str] = []
    if not isinstance(expected_meta["model_name"], str) or not expected_meta["model_name"].strip():
        errors.append(f"model_name must be a non-empty string, got {expected_meta['model_name']!r}")
    if not isinstance(expected_meta["revision"], str) or not expected_meta["revision"].strip():
        errors.append(f"revision must be a non-empty string, got {expected_meta['revision']!r}")
    if not _is_positive_int(expected_meta["max_length"]):
        errors.append(f"max_length must be a positive int (not bool), got {expected_meta['max_length']!r}")
    if not isinstance(expected_meta["data_hash"], str) or not expected_meta["data_hash"].strip():
        errors.append(f"data_hash must be a non-empty string, got {expected_meta['data_hash']!r}")
    if not _is_sha256_hex(expected_meta["train_bug_ids_hash"]):
        errors.append(f"train_bug_ids_hash must be a 64-char SHA-256 hex string, got {expected_meta['train_bug_ids_hash']!r}")
    if not _is_positive_int(expected_meta["n_train"]):
        errors.append(f"n_train must be a positive int (not bool), got {expected_meta['n_train']!r}")
    if not _is_positive_int(expected_meta["num_classes"]):
        errors.append(f"num_classes must be a positive int (not bool), got {expected_meta['num_classes']!r}")
    if not _is_sha256_hex(expected_meta["class_ids_hash"]):
        errors.append(f"class_ids_hash must be a 64-char SHA-256 hex string, got {expected_meta['class_ids_hash']!r}")

    if errors:
        raise ValueError(
            "benchmark_transformer() invalid expected_meta values: " + "; ".join(errors)
        )

    # Enforce strict agreement with constructed classifier's normalized pinned identity
    for id_key, clf_val in (
        ("model_name", clf.model_name),
        ("revision", pinned_rev),
        ("max_length", clf.max_length),
    ):
        if expected_meta[id_key] != clf_val:
            raise ValueError(
                f"benchmark_transformer() expected_meta['{id_key}'] ({expected_meta[id_key]!r}) "
                f"conflicts with classifier {id_key} ({clf_val!r})."
            )


def benchmark_transformer(
    clf_dir: Path,
    test_bugs: list,
    n_warmup: int = 10,
    max_length: int = 48,
    train_bugs: list | None = None,
    resolutions: dict | None = None,
    data_hash: str = "",
    expected_meta: dict | None = None,
    model_name: str = "distilroberta-base",
    revision: str | None = None,
) -> dict | None:
    """
    Benchmark CPU inference latency for a fine-tuned Transformer checkpoint.

    Fail-closed checkpoint policy:
    - Returns None ONLY when clf_dir does not exist or is an empty directory
      containing no checkpoint files.
    - Raises ValueError if clf_dir is non-empty but missing required provenance
      files (meta.json, label_classes.json), has corrupted metadata, or fails
      expected dataset-identity or classifier-identity validation.
    - Whenever a checkpoint exists, complete expected dataset identity MUST be
      provided via expected_meta or (train_bugs, resolutions[, data_hash]), and
      expected_meta cannot override the constructed classifier's identity.
    """
    clf_dir = Path(clf_dir)
    if not clf_dir.exists():
        return None
    if not clf_dir.is_dir():
        raise ValueError(f"Transformer checkpoint path '{clf_dir}' is not a directory.")
    if not any(clf_dir.iterdir()):
        return None

    if not (clf_dir / "meta.json").exists():
        raise ValueError(
            f"Incomplete Transformer checkpoint at '{clf_dir}': directory contains files "
            f"but is missing required 'meta.json'."
        )
    if not (clf_dir / "label_classes.json").exists():
        raise ValueError(
            f"Incomplete Transformer checkpoint at '{clf_dir}': missing required 'label_classes.json'."
        )

    clf = TransformerBugClassifier(
        model_name=model_name,
        max_length=max_length,
        revision=revision,
    )

    if expected_meta is None:
        if train_bugs is None or resolutions is None:
            raise ValueError(
                "benchmark_transformer() requires complete expected dataset identity "
                "(pass expected_meta or train_bugs + resolutions + data_hash)."
            )
        expected_meta = build_expected_transformer_meta(
            train_bugs=train_bugs,
            resolutions=resolutions,
            data_hash=data_hash,
            model_name=clf.model_name,
            revision=clf.revision,
            max_length=clf.max_length,
        )

    validate_latency_expected_meta(expected_meta, clf)
    clf.load(clf_dir, expected_meta=expected_meta)
    clf.model.to("cpu")
    clf.model.eval()

    def _run_one(bug):
        text = clf._format_text(bug)
        t0 = time.perf_counter()
        enc = clf.tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=clf.max_length,
            return_tensors="pt",
        )
        t1 = time.perf_counter()
        with torch.no_grad():
            out = clf.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            _ = torch.argsort(out.logits[0], descending=True)
        t2 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t2 - t0) * 1000.0

    for b in test_bugs[:n_warmup]:
        _run_one(b)

    tok_ms, fwd_ms, tot_ms = [], [], []
    for b in test_bugs:
        t_tok, t_fwd, t_tot = _run_one(b)
        tok_ms.append(t_tok)
        fwd_ms.append(t_fwd)
        tot_ms.append(t_tot)

    return {
        "tokenization": summarize_ms(tok_ms),
        "forward_pass": summarize_ms(fwd_ms),
        "total_e2e": summarize_ms(tot_ms),
    }


def benchmark_wsm_and_alkhazi(
    assigner: BugAssigner,
    alkhazi: AlkhaziLTRBaseline,
    test_bugs: list,
    n_warmup: int = 10,
) -> dict:
    assigner._use_ltr = False
    for b in test_bugs[:n_warmup]:
        assigner.assign(b, k=20)
    wsm_times = []
    for b in test_bugs:
        t0 = time.perf_counter()
        assigner.assign(b, k=20)
        wsm_times.append((time.perf_counter() - t0) * 1000.0)

    for b in test_bugs[:n_warmup]:
        alkhazi.rank_test_bugs([b])
    alk_times = []
    for b in test_bugs:
        t0 = time.perf_counter()
        alkhazi.rank_test_bugs([b])
        alk_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "wsm_spw_k20": summarize_ms(wsm_times),
        "alkhazi_2020_k20": summarize_ms(alk_times),
    }


def parse_args():
    p = argparse.ArgumentParser(description="Hardware-verified CPU latency benchmark.")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()), choices=list(DATASETS.keys()))
    p.add_argument("--output-json", default="results/latency_benchmark.json")
    return p.parse_args()


def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)
    hw = get_hardware_specs()

    print("\n=== Hardware & Software Specifications ===")
    for k, v in hw.items():
        print(f"  {k:<24}: {v}")

    k_values = [5, 10, 15, 20, 25, 30]
    dataset_results = {}

    for key in args.datasets:
        split = load_canonical_split(key)
        train_bugs = split["train_bugs"]
        test_bugs = split["test_bugs"]
        resolutions = split["resolutions"]
        data_hash = split["data_hash"]

        print(f"\n{'='*74}\n  Latency Benchmark: {split['name']}\n{'='*74}")
        tctx_tr = split["temporal_context_train"]
        assigner = BugAssigner()
        assigner.fit(train_bugs, split["train_devs"], resolutions, temporal_context=tctx_tr)

        ltr_path = Path("models") / "c1_c2_corrected" / f"canonical_ltr_{key}_{data_hash}.json"
        if not ltr_path.exists():
            builder = LTRDataBuilder(assigner)
            X, y, groups, _ = builder.build_training_data(train_bugs, resolutions, k=20)
            trainer = LTRTrainer()
            trainer.train(X, y, groups)
            trainer.save_model(str(ltr_path))
        assigner.load_ltr_model(str(ltr_path))

        ltr_k = benchmark_ltr_across_k(assigner, test_bugs, k_values)

        print(f"  {'K':<4} {'Encode':>9} {'SimSearch':>10} {'FeatExt':>9} {'XGBPred':>9} {'TotalMean':>10} {'Median':>9} {'P95':>9}")
        for k in k_values:
            r = ltr_k[str(k)]
            print(
                f"  {k:<4} {r['encoding']['mean_ms']:>8.2f}ms {r['similarity_search']['mean_ms']:>9.2f}ms "
                f"{r['feature_extraction']['mean_ms']:>8.2f}ms {r['xgb_predict']['mean_ms']:>8.2f}ms "
                f"{r['total_e2e']['mean_ms']:>9.2f}ms {r['total_e2e']['median_ms']:>8.2f}ms {r['total_e2e']['p95_ms']:>8.2f}ms"
            )

        alkhazi = AlkhaziLTRBaseline(k=20)
        alkhazi.fit(train_bugs, resolutions, temporal_context=tctx_tr, id_to_name=split["id_to_name"])
        alkhazi.train(model_path=Path("models") / "c1_c2_corrected" / f"alkhazi_ltr_{key}_{data_hash}.json")
        other_lat = benchmark_wsm_and_alkhazi(assigner, alkhazi, test_bugs)

        t_split = float(min(b.created_at for b in test_bugs))
        tr_batch_bugs, tr_batch_res, _ = tctx_tr.filter_batch_training_at(train_bugs, t_split)
        tr_lat = benchmark_transformer(
            Path("models") / "c1_c2_corrected" / f"transformer_clf_{key}",
            test_bugs,
            train_bugs=tr_batch_bugs,
            resolutions=tr_batch_res,
            data_hash=data_hash,
            max_length=48,
        )
        if tr_lat is not None:
            print(
                f"  DistilRoBERTa (CPU): mean={tr_lat['total_e2e']['mean_ms']:.2f}ms, "
                f"median={tr_lat['total_e2e']['median_ms']:.2f}ms, p95={tr_lat['total_e2e']['p95_ms']:.2f}ms"
            )

        dataset_results[split["name"]] = {
            "ltr_by_k": ltr_k,
            "distilroberta_cpu": tr_lat,
            **other_lat,
        }

    out = Path(args.output_json)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"hardware": hw, "datasets": dataset_results}, f, indent=2)
    print(f"\n[OK] Saved to {out}")


if __name__ == "__main__":
    main()
