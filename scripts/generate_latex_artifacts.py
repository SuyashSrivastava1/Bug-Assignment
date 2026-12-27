"""
scripts/generate_latex_artifacts.py

Programmatically generates ALL publication-quality PDF figures (in `figures/`)
and ALL LaTeX tables (in `tables/`) strictly from `results/canonical_results.json`.
Zero CSV reads, zero model loads, zero hardcoded metric literals.

Explicitly separates:
  - Track 1 (Strictly Reconstructed Event-History Benchmarks, C-1 + C-2):
      Mozilla Firefox, Mozilla Core, Thunderbird
  - Track 2 (Conservative CSV-Changed Proxy-Only Benchmark, Static CSV):
      Eclipse IDE

Run from project root:
    python scripts/generate_latex_artifacts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Global matplotlib & LaTeX formatting configuration
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TRACK1_ORDER = ["Mozilla Firefox", "Mozilla Core", "Thunderbird"]
TRACK2_ORDER = ["Eclipse IDE"]
DS_ORDER = TRACK1_ORDER + TRACK2_ORDER

DS_SHORT = {
    "Mozilla Firefox": "Firefox",
    "Mozilla Core": "Core",
    "Thunderbird": "Thunderbird",
    "Eclipse IDE": "Eclipse\n(Proxy)",
}

DS_DISPLAY_TEX = {
    "Mozilla Firefox": "Mozilla Firefox",
    "Mozilla Core": "Mozilla Core",
    "Thunderbird": "Thunderbird",
    "Eclipse IDE": r"Eclipse IDE$^{\ddagger}$",
}

DS_SHORT_TITLE = {
    "Mozilla Firefox": "Mozilla Firefox (Track 1: Strict)",
    "Mozilla Core": "Mozilla Core (Track 1: Strict)",
    "Thunderbird": "Thunderbird (Track 1: Strict)",
    "Eclipse IDE": "Eclipse IDE (Track 2: CSV Proxy)",
}

PROTO_LATEX_MAP = {
    "proto_experience": r"$R_{\mathrm{exp}}$",
    "proto_fix_time": r"$R_{\mathrm{fix}}$",
    "proto_success_rate": r"$R_{\mathrm{succ}}$",
    "proto_workload": r"$R_{\mathrm{workload}}$",
    "proto_domain_skill": r"$R_{\mathrm{domain}}$",
    "proto_knn_affinity": r"$R_{\mathrm{knn}}$",
    "experience": r"$R_{\mathrm{exp}}$",
    "fix_time": r"$R_{\mathrm{fix}}$",
    "success_rate": r"$R_{\mathrm{succ}}$",
    "workload": r"$R_{\mathrm{workload}}$",
    "domain_skill": r"$R_{\mathrm{domain}}$",
    "knn_affinity": r"$R_{\mathrm{knn}}$",
}

FEATURE_LATEX_MAP = {
    "experience": r"Experience ($\mathit{Exp}_d$)",
    "fix_time": r"Fix Time ($FT_d$)",
    "success_rate": r"Success Rate ($SR_d$)",
    "workload": r"Workload ($WL_d$)",
    "domain_skill": r"Domain Skill ($DS_d$)",
    "knn_affinity": r"KNN Affinity ($A_d$)",
    "component_match": r"Component Match ($CM_d$)",
    "num_past_bugs_fixed": r"Past Fixes ($N_d$)",
    "cosine_sim_max": r"Max Cosine Sim.\ ($S_{\max}$)",
    "cosine_sim_mean": r"Mean Cosine Sim.\ ($S_{\mathrm{mean}}$)",
    "severity_is_critical": r"Severity: Critical ($c_{\mathrm{crit}}$)",
    "severity_is_normal": r"Severity: Normal ($c_{\mathrm{norm}}$)",
    "severity_is_minor": r"Severity: Minor ($c_{\mathrm{min}}$)",
}


def _nz(x: float) -> float:
    return 0.0 if abs(float(x)) < 1e-12 else float(x)


def fmt_p(p: float) -> str:
    return r"$<0.0001$" if p < 0.0001 else f"{p:.4f}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def generate_figures(data: dict, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    datasets = data["datasets"]

    # 1. figures/perf_grouped_bar.pdf (Figure 2)
    labels = [DS_SHORT[d] for d in DS_ORDER]
    uni_vals = [datasets[d]["single_split_test"]["WSM-Uniform"]["top1"] for d in DS_ORDER]
    spw_vals = [datasets[d]["single_split_test"]["WSM-SPW"]["top1"] for d in DS_ORDER]
    ltr_vals = [datasets[d]["single_split_test"]["Hybrid SPW + LTR (Proposed)"]["top1"] for d in DS_ORDER]
    rec_vals = [datasets[d]["single_split_test"]["Hybrid SPW + LTR + Recency"]["top1"] for d in DS_ORDER]

    x = np.arange(len(labels))
    w = 0.20
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    b1 = ax.bar(x - 1.5 * w, uni_vals, w, label="WSM-Uniform ($W_j=1/6$)", color="#9e9e9e", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x - 0.5 * w, spw_vals, w, label="WSM-SPW", color="#e66101", edgecolor="black", linewidth=0.5)
    b3 = ax.bar(x + 0.5 * w, ltr_vals, w, label="Hybrid SPW + LTR (Proposed)", color="#1f78b4", edgecolor="black", linewidth=0.5)
    b4 = ax.bar(x + 1.5 * w, rec_vals, w, label="Hybrid SPW + LTR + Recency", color="#33a02c", edgecolor="black", linewidth=0.5)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.7)

    top_bar = max(max(ltr_vals), max(rec_vals))
    ax.axvline(2.5, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.text(1.0, top_bar + 4.8, "Track 1: Strict Event-History (C-1 + C-2)", ha="center", fontsize=8.0, fontweight="bold", color="#1b2a4a")
    ax.text(3.0, top_bar + 4.8, "Track 2: Proxy", ha="center", fontsize=8.0, fontweight="bold", color="#7a2a2a")

    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("Single-Split Chronological Top-1 Accuracy (C-1/C-2 Corrected)", pad=44)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, top_bar + 8.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)
    fig.tight_layout()
    fig.savefig(fig_dir / "perf_grouped_bar.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. figures/dataset_characteristics.pdf
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    bugs = [datasets[d]["dataset_characteristics"]["clean_total_bugs"] for d in DS_ORDER]
    devs = [datasets[d]["dataset_characteristics"]["unique_developers"] for d in DS_ORDER]
    comps = [datasets[d]["dataset_characteristics"]["unique_components"] for d in DS_ORDER]
    sing = [datasets[d]["dataset_characteristics"]["singleton_dev_pct"] for d in DS_ORDER]
    top10 = [datasets[d]["dataset_characteristics"]["top10_concentration_pct"] for d in DS_ORDER]
    top1 = [datasets[d]["dataset_characteristics"]["top1_resolver"]["share_pct"] for d in DS_ORDER]
    in_tr = [datasets[d]["dataset_characteristics"]["single_split"]["in_train_upper_bound_pct"] for d in DS_ORDER]

    # Panel (a)
    ax = axes[0]
    w2 = 0.36
    ba = ax.bar(x - w2/2, bugs, w2, label="Eligible FIXED Bugs", color="#1f78b4", edgecolor="black", linewidth=0.5)
    bb = ax.bar(x + w2/2, devs, w2, label="Developer Identities", color="#33a02c", edgecolor="black", linewidth=0.5)
    ax.axvline(2.5, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_ylim(100, 140000)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Count (Log Scale)")
    ax.set_title("(a) Repository Scale (Corrected Cohorts)")
    for bar in list(ba) + list(bb):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h * 1.12, f"{int(h):,}", ha="center", va="bottom", fontsize=6.9)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.3)

    # Panel (b)
    ax = axes[1]
    w3 = 0.25
    b_s = ax.bar(x - w3, sing, w3, label="Singleton Devs (%)", color="#fdbf6f", edgecolor="black", linewidth=0.5)
    b_t10 = ax.bar(x, top10, w3, label="Top-10 Share (%)", color="#ff7f00", edgecolor="black", linewidth=0.5)
    b_t1 = ax.bar(x + w3, top1, w3, label="Top-1 Share (%)", color="#e31a1c", edgecolor="black", linewidth=0.5)
    ax.axvline(2.5, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 84)
    ax.set_title("(b) Long-Tail Sparsity & Concentration")
    for bars in (b_s, b_t10, b_t1):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.7)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.2)

    # Panel (c)
    ax = axes[2]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bc = ax.bar(x - 0.18, comps, 0.35, label="Components", color="#6a3d9a", edgecolor="black", linewidth=0.5)
    bi = ax2.bar(x + 0.18, in_tr, 0.35, label="In-Train Upper Bound (%)", color="#a6cee3", edgecolor="black", linewidth=0.5)
    ax.axvline(2.5, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Unique Components")
    ax2.set_ylabel("In-Train Upper Bound (%)")
    ax.set_ylim(0, max(comps) * 1.44)
    ax2.set_ylim(0, 136)
    ax.set_title("(c) Components & Train Coverage")
    for bar in bc:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + max(comps) * 0.02, f"{int(h)}", ha="center", va="bottom", fontsize=7.0)
    for bar in bi:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.9)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.1)

    fig.tight_layout()
    fig.savefig(fig_dir / "dataset_characteristics.pdf", bbox_inches="tight")
    plt.close(fig)

    # 3. figures/dev_long_tail.pdf
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.5))
    for ax, ds_name in zip(axes.flatten(), DS_ORDER):
        dc = datasets[ds_name]["dataset_characteristics"]
        counts = dc["dev_fix_counts_sorted"]
        ranks = np.arange(1, len(counts) + 1)
        ax.plot(ranks, counts, color="#1f78b4", linewidth=1.8)
        ax.fill_between(ranks, counts, alpha=0.2, color="#1f78b4")
        ax.set_yscale("log")
        ax.set_title(f"{DS_SHORT_TITLE[ds_name]}\n(N={dc['clean_total_bugs']:,}, Devs={dc['unique_developers']:,})", fontsize=9.5)
        ax.set_xlabel("Developer Rank")
        ax.set_ylabel("Resolved FIXED Bugs (Log)")
        info = (
            f"Top-1: {dc['top1_resolver']['share_pct']:.2f}%\n"
            f"Top-10: {dc['top10_concentration_pct']:.2f}%\n"
            f"Singletons: {dc['singleton_dev_pct']:.1f}%"
        )
        ax.text(0.96, 0.94, info, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc"))
    fig.tight_layout()
    fig.savefig(fig_dir / "dev_long_tail.pdf", bbox_inches="tight")
    plt.close(fig)

    # 4. figures/stage1_recall_curve.pdf (fixed y-axis up to 104% so In-Train UB never clips!)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.5))
    ks = [5, 10, 15, 20, 25, 30]
    styles = [
        ("Dense-only (alpha=1.0)", "Dense-only (SBERT)", "#33a02c", "--", "s"),
        ("Sparse-only (alpha=0.0)", "Sparse-only (TF-IDF)", "#ff7f00", "-.", "^"),
        ("Hybrid (alpha=0.50)", r"Hybrid ($\alpha=0.50$)", "#1f78b4", "-", "o"),
    ]
    for ax, ds_name in zip(axes.flatten(), DS_ORDER):
        s1 = datasets[ds_name]["stage1_recall_by_retriever"]
        in_tr_ub = datasets[ds_name]["dataset_characteristics"]["single_split"]["in_train_upper_bound_pct"]
        for rkey, rlabel, col, ls, mk in styles:
            ys = [s1[rkey]["by_k"][str(k)]["recall_pct"] for k in ks]
            ax.plot(ks, ys, label=rlabel, color=col, linestyle=ls, marker=mk, markersize=5, linewidth=1.8)
        ax.axhline(in_tr_ub, color="#e31a1c", linestyle=":", linewidth=1.4, label=f"In-Train Upper Bound ({in_tr_ub:.1f}%)")
        ax.axvline(20, color="#666666", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.set_title(DS_SHORT_TITLE[ds_name], fontsize=9.6)
        ax.set_xlabel("Candidate Pool Size ($K$)")
        ax.set_ylabel("Stage-1 Recall@K (%)")
        ax.set_xticks(ks)
        ax.set_ylim(15, 104)
        ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "stage1_recall_curve.pdf", bbox_inches="tight")
    plt.close(fig)

    # 5. figures/proto_similarity_heatmap.pdf
    ortho = data["prototype_orthogonality"]["verbatim_code_prototypes"]
    mat = np.array(ortho["matrix"], dtype=float)
    p_labels = [PROTO_LATEX_MAP[n] for n in ortho["prototype_names"]]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity")
    ax.set_xticks(np.arange(6))
    ax.set_yticks(np.arange(6))
    ax.set_xticklabels(p_labels)
    ax.set_yticklabels(p_labels)
    for i in range(6):
        for j in range(6):
            val = mat[i, j]
            txt_col = "white" if val > 0.60 else "black"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=txt_col, fontsize=8.0)
    ax.set_title(f"Prototype Cosine Similarity (Off-diag mean: {ortho['off_diagonal_mean']:.4f})")
    fig.tight_layout()
    fig.savefig(fig_dir / "proto_similarity_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# LaTeX Tables (Two-Track Segregated: Track 1 Mozilla Strict vs Track 2 Eclipse Proxy)
# ---------------------------------------------------------------------------

def _emit_track_banner(lines: list[str], ncols: int, track_num: int) -> None:
    if track_num == 1:
        txt = r"{\bfseries\itshape Track 1: Strictly Reconstructed Event-History Benchmarks (Opening-Time Fields + Completion-Time \& Assignment Isolation)}"
    else:
        txt = r"{\bfseries\itshape Track 2: Conservative CSV-Changed Proxy-Only Benchmark (Static CSV; No Opening-Time Field History)}"
    lines.append(rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{{txt}}} \\")
    lines.append(r"\midrule")


def write_tab_main_results(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    rows = [
        ("WSM-Uniform ($W_j=1/6$)", "WSM-Uniform", False),
        ("WSM-SPW (Dynamic Weights)", "WSM-SPW", False),
        (r"\textbf{Hybrid SPW + LTR (Proposed)}", "Hybrid SPW + LTR (Proposed)", True),
        ("Hybrid SPW + LTR + Recency (22-dim)", "Hybrid SPW + LTR + Recency", False),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Main single-split performance comparison of WSM-Uniform, WSM-SPW, Hybrid SPW + LTR, and Hybrid SPW + LTR + Recency on the 200-bug chronological test split and immediately preceding 200-bug validation split under strict C-1/C-2 isolation. Track~1 (Mozilla) enforces opening-time fields, opening-\texttt{Product} cohorts, and joint completion-time + assignment-history isolation; Track~2 (Eclipse IDE$^{\ddagger}$) enforces only the conservative CSV-\texttt{Changed} proxy.}",
        r"\label{tab:multi_project_results}",
        r"\renewcommand{\arraystretch}{1.14}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}ll cccc cc@{}}",
        r"\toprule",
        r"& & \multicolumn{4}{c}{\textbf{Held-Out Test Split (200 Bugs)}} & \multicolumn{2}{c}{\textbf{Adjacent Val.\ Split (200 Bugs)}} \\",
        r"\cmidrule(lr){3-6} \cmidrule(lr){7-8}",
        r"\textbf{Repository} & \textbf{Model} & \textbf{Top-1 (\%)} & \textbf{Top-3 (\%)} & \textbf{Top-5 (\%)} & \textbf{MRR} & \textbf{Top-1 (\%)} & \textbf{MRR} \\",
        r"\midrule",
    ]
    for track_idx, group in enumerate((TRACK1_ORDER, TRACK2_ORDER), start=1):
        _emit_track_banner(lines, 8, track_idx)
        for ds_name in group:
            ts = ds_map[ds_name]["single_split_test"]
            vs = ds_map[ds_name]["adjacent_validation_split"]
            for idx, (label, key, is_bold) in enumerate(rows):
                t = ts[key]
                v = vs[key]
                ds_col = rf"\multirow{{4}}{{*}}{{{DS_DISPLAY_TEX[ds_name]}}}" if idx == 0 else ""
                if is_bold:
                    lines.append(
                        f"{ds_col} & {label} & \\textbf{{{t['top1']:.2f}}} & \\textbf{{{t['top3']:.2f}}} & "
                        f"\\textbf{{{t['top5']:.2f}}} & \\textbf{{{t['mrr']:.4f}}} & "
                        f"\\textbf{{{v['top1']:.2f}}} & \\textbf{{{v['mrr']:.4f}}} \\\\"
                    )
                else:
                    lines.append(
                        f"{ds_col} & {label} & {t['top1']:.2f} & {t['top3']:.2f} & "
                        f"{t['top5']:.2f} & {t['mrr']:.4f} & {v['top1']:.2f} & {v['mrr']:.4f} \\\\"
                    )
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_baselines(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    models = [
        ("Most-Frequent-Developer (Popularity)", "Most-Frequent-Developer"),
        ("TF-IDF + Cosine (Val-Selected)", "TF-IDF + Cosine"),
        ("BM25 Sparse Retrieval (Val-Selected)", "BM25"),
        ("SBERT + Cosine (Val-Selected)", "SBERT + Cosine"),
        ("kNN Majority Voting", "kNN Majority Voting"),
        ("SVM (Candidate Space)", "SVM (Candidate Space)"),
        ("SVM (Full Pool)", "SVM (Full Pool)"),
        ("Alkhazi et al. (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [TF-IDF Pool]"),
        ("Alkhazi et al. (2020) [Hybrid Pool]", "Alkhazi et al. (2020) [Hybrid Pool]"),
        ("DistilRoBERTa (Dipongkor 2023, Full Pool)", "DistilRoBERTa (Dipongkor 2023, Full Pool)"),
        ("DistilRoBERTa (Dipongkor 2023, Cand. Space)", "DistilRoBERTa (Dipongkor 2023, Cand Space)"),
        ("WSM-Uniform ($W_j=1/6$)", "WSM-Uniform"),
        ("WSM-SPW", "WSM-SPW"),
        (r"\textbf{Hybrid SPW + LTR (Proposed)}", "Hybrid SPW + LTR (Proposed)"),
        ("Hybrid SPW + LTR + Recency (22-dim)", "Hybrid SPW + LTR + Recency"),
    ]

    lines = [
        r"\begin{table*}[tp]",
        r"\centering",
        r"\caption{Comprehensive baseline comparison on identical 200-bug chronological test splits under strict C-1/C-2 isolation (Track~1: Mozilla Firefox, Mozilla Core, Thunderbird; Track~2: Eclipse IDE$^{\ddagger}$ conservative CSV-\texttt{Changed} proxy only). Holm--Bonferroni-adjusted two-tailed paired bootstrap MRR significance markers ($^{*}p_{\mathrm{holm}}<0.05$, $^{\dagger}p_{\mathrm{holm}}<0.01$; full 95\% CIs and exact McNemar's test in Table~\ref{tab:single_split_sig}) compare Hybrid SPW + LTR vs.\ each baseline: $\uparrow$ denotes Hybrid SPW + LTR significantly outperforms the baseline; $\downarrow$ denotes the baseline significantly outperforms Hybrid SPW + LTR. Bottom rows report Stage-2 Conditional Ranking metrics ($d^* \in C_i$).}",
        r"\label{tab:baselines}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l cccc cccc@{}}",
        r"\toprule",
    ]

    panels = [
        ("Mozilla Firefox", "Mozilla Core", r"Mozilla Firefox (Track 1: Strict)", r"Mozilla Core (Track 1: Strict)"),
        ("Thunderbird", "Eclipse IDE", r"Thunderbird (Track 1: Strict)", r"Eclipse IDE$^{\ddagger}$ (Track 2: CSV Proxy)"),
    ]
    for panel_idx, (ds1, ds2, h1, h2) in enumerate(panels):
        if panel_idx > 0:
            lines.append(r"\midrule")
        lines.append(f"& \\multicolumn{{4}}{{c}}{{\\textbf{{{h1}}}}} & \\multicolumn{{4}}{{c}}{{\\textbf{{{h2}}}}} \\\\")
        lines.append(r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}")
        lines.append(r"\textbf{Method} & \textbf{Top-1} & \textbf{Top-3} & \textbf{Top-5} & \textbf{MRR} & \textbf{Top-1} & \textbf{Top-3} & \textbf{Top-5} & \textbf{MRR} \\")
        lines.append(r"\midrule")

        ub1 = ds_map[ds1]["dataset_characteristics"]["single_split"]["in_train_upper_bound_pct"]
        ub2 = ds_map[ds2]["dataset_characteristics"]["single_split"]["in_train_upper_bound_pct"]
        r1 = ds_map[ds1]["single_split_test"]["Stage-1 Recall@20 (Upper Bound)"]["recall_pct"]
        r2 = ds_map[ds2]["single_split_test"]["Stage-1 Recall@20 (Upper Bound)"]["recall_pct"]
        lines.append(f"In-Train Resolver Upper Bound (\\%) & \\multicolumn{{4}}{{c}}{{{ub1:.2f}\\%}} & \\multicolumn{{4}}{{c}}{{{ub2:.2f}\\%}} \\\\")
        lines.append(f"Stage-1 Recall@20 Upper Bound (\\%) & \\multicolumn{{4}}{{c}}{{{r1:.2f}\\%}} & \\multicolumn{{4}}{{c}}{{{r2:.2f}\\%}} \\\\")
        lines.append(r"\midrule")

        for label, mkey in models:
            is_prop = mkey == "Hybrid SPW + LTR (Proposed)"
            is_rec = mkey == "Hybrid SPW + LTR + Recency"
            cells = []
            for ds in (ds1, ds2):
                m = ds_map[ds]["single_split_test"][mkey]
                sig = ds_map[ds]["single_split_significance"].get(mkey, {})
                mark = ""
                if not is_prop and not is_rec and sig:
                    dm = sig["paired_bootstrap"]["delta_mrr"]
                    pv_b = dm.get("p_value_holm_two_tailed", dm["p_value_two_tailed"])
                    dv_b = dm["observed_diff"]
                    arr_b = r"\uparrow" if dv_b > 0 else r"\downarrow"
                    if pv_b < 0.01:
                        mark = rf"$^{{\dagger{arr_b}}}$"
                    elif pv_b < 0.05:
                        mark = rf"$^{{*{arr_b}}}$"
                if is_prop:
                    cells.append(f"\\textbf{{{m['top1']:.2f}}} & \\textbf{{{m['top3']:.2f}}} & \\textbf{{{m['top5']:.2f}}} & \\textbf{{{m['mrr']:.4f}}}")
                else:
                    cells.append(f"{m['top1']:.2f} & {m['top3']:.2f} & {m['top5']:.2f} & {m['mrr']:.4f}{mark}")
            lines.append(f"{label} & {cells[0]} & {cells[1]} \\\\")

        lines.append(r"\midrule")
        for clabel, ckey in [
            (r"Stage-2 Cond.\ (Hybrid SPW + LTR, $d^*\!\in C_i$)", "Hybrid SPW + LTR (Proposed)"),
            (r"Stage-2 Cond.\ (+ Recency, $d^*\!\in C_i$)", "Hybrid SPW + LTR + Recency"),
        ]:
            c1 = ds_map[ds1]["single_split_conditional_stage2"][ckey]
            c2 = ds_map[ds2]["single_split_conditional_stage2"][ckey]
            lines.append(
                f"{clabel} & {c1['cond_top1']:.2f} & {c1['cond_top3']:.2f} & {c1['cond_top5']:.2f} & {c1['cond_mrr']:.4f}"
                f" & {c2['cond_top1']:.2f} & {c2['cond_top3']:.2f} & {c2['cond_top5']:.2f} & {c2['cond_mrr']:.4f} \\\\"
            )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_baselines.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_ablation(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    variants = [
        (r"\textbf{Full LTR (Raw $R_1$--$R_6$, 19-dim)}", "Full LTR (19-dim)", True),
        (r"LTR w/ Weighted SPW ($W_1$--$W_6$, 19-dim)", "LTR w/ Weighted SPW (W_1..W_6)", False),
        (r"w/o SPW / Cat.\ D (13-dim)", "LTR w/o SPW / Cat. D (13-dim)", False),
        (r"LTR + PCA-6 Control (19-dim)", "LTR + PCA-6 Control", False),
        (r"LTR + RandProj-6 Control (19-dim)", "LTR + RandProj-6 Control", False),
        (r"w/o Interaction / Cat.\ B (15-dim)", "LTR w/o Interaction / Cat. B (15-dim)", False),
        (r"w/o Severity / Cat.\ C (16-dim)", "LTR w/o Severity / Cat. C (16-dim)", False),
        (r"WSM-SPW", "WSM-SPW", False),
        (r"WSM-Uniform ($W_j=1/6$)", "WSM-Uniform", False),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{5-fold expanding-window temporal CV ablation study under strict C-1/C-2 isolation (9 variants, all LTR variants retrained from scratch; Track~1 Mozilla strict vs.\ Track~2 Eclipse IDE$^{\ddagger}$ CSV proxy). $\Delta\mathrm{MRR}$ and two-tailed $p_{\mathrm{strat}}\,/\,p_{\mathrm{holm}}$ compare Full LTR minus each ablated variant via fold-stratified paired bootstrap ($n=10{,}000$) with Holm--Bonferroni correction across the 8 comparisons per repository. $\pm$ gives the population standard deviation over the five folds.}",
        r"\label{tab:ablation}",
        r"\renewcommand{\arraystretch}{1.11}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}ll ccc c@{}}",
        r"\toprule",
        r"\textbf{Repository} & \textbf{Variant} & \textbf{Top-1 (Mean $\pm$ Std)} & \textbf{MRR (Mean $\pm$ Std)} & $\mathbf{\Delta\mathrm{MRR}}$ \textbf{[95\% CI]} & $\mathbf{p_{\mathrm{strat}}\,/\,p_{\mathrm{holm}}}$ \\",
        r"\midrule",
    ]
    for track_idx, group in enumerate((TRACK1_ORDER, TRACK2_ORDER), start=1):
        _emit_track_banner(lines, 6, track_idx)
        for ds_name in group:
            abl = ds_map[ds_name]["ablation_study"]["temporal_cv_5fold"]
            summ = abl["summary"]
            sig = abl["fold_stratified_significance_vs_full"]
            for idx, (label, vkey, is_full) in enumerate(variants):
                s = summ[vkey]
                ds_col = rf"\multirow{{9}}{{*}}{{{DS_DISPLAY_TEX[ds_name]}}}" if idx == 0 else ""
                t1_str = f"{s['top1_mean']:.2f}$\\pm${s['top1_std']:.2f}\\%"
                mrr_str = f"{s['mrr_mean']:.4f}$\\pm${s['mrr_std']:.4f}"
                if is_full:
                    lines.append(f"{ds_col} & {label} & \\textbf{{{t1_str}}} & \\textbf{{{mrr_str}}} & --- & --- \\\\")
                else:
                    dm = sig[vkey]["delta_mrr"]
                    d_str = f"{_nz(dm['observed_diff']):+.4f} [{_nz(dm['ci_95_low']):+.4f}, {_nz(dm['ci_95_high']):+.4f}]"
                    p_str = f"{fmt_p(dm['p_value_two_tailed'])} / {fmt_p(dm['p_value_holm_two_tailed'])}"
                    lines.append(f"{ds_col} & {label} & {t1_str} & {mrr_str} & {d_str} & {p_str} \\\\")
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_shap(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Contextualized TreeSHAP interaction analysis under strict C-1/C-2 isolation (Track~1 Mozilla strict vs.\ Track~2 Eclipse IDE$^{\ddagger}$ CSV proxy): (Panel~A) top-5 SPW-to-candidate interaction strengths $\Phi_{j,k}$, and (Panel~B) scale comparison against main effects, candidate--candidate interactions, and a query-group-shuffled $R_1$--$R_6$ null baseline.}",
        r"\label{tab:shap_interactions}",
        r"\renewcommand{\arraystretch}{1.13}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllc cccc@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textbf{Panel A: Top-5 SPW-to-Candidate Interaction Pairs ($\Phi_{j,k}$)}} \\",
        r"\midrule",
        r"\textbf{Repository} & \textbf{SPW Prototype ($j$)} & \textbf{Candidate Feature ($k$)} & $\mathbf{\Phi_{j,k}}$ & \textbf{Null Max} & \textbf{Real/Null} & \textbf{Cand--Cand Max} & \textbf{Cat.\ D / Cat.\ B Main} \\",
        r"\midrule",
    ]
    for ds_name in DS_ORDER:
        ts = ds_map[ds_name]["treeshap_analysis"]
        top5 = ts["spw_to_candidate_interactions"]["top_15"][:5]
        null_max = ts["null_shuffled_spw_baseline"]["max_abs"]
        ratio_max = ts["null_shuffled_spw_baseline"]["real_vs_null_ratio"]["max_ratio"]
        cc_max = ts["candidate_to_candidate_interactions"]["max_abs"]
        cats = ts["feature_main_effects"]["category_totals"]
        cat_str = f"{cats['Cat_D_spw_protos']:.4f} / {cats['Cat_B_interactions']:.4f}"
        for idx, item in enumerate(top5):
            ds_col = rf"\multirow{{5}}{{*}}{{{DS_DISPLAY_TEX[ds_name]}}}" if idx == 0 else ""
            p_tex = PROTO_LATEX_MAP[item["proto"]]
            c_tex = FEATURE_LATEX_MAP[item["candidate_attr"]]
            val_str = f"\\textbf{{{item['interaction']:.5f}}}" if idx == 0 else f"{item['interaction']:.5f}"
            ctx_cols = f"{null_max:.5f} & {ratio_max:.2f}$\\times$ & {cc_max:.5f} & {cat_str}" if idx == 0 else "& & &"
            lines.append(f"{ds_col} & {p_tex} & {c_tex} & {val_str} & {ctx_cols} \\\\")
        lines.append(r"\midrule")

    lines.extend([
        r"\multicolumn{8}{@{}l}{\textbf{Panel B: Null Shuffled-SPW Baseline \& Category Main-Effect Summary}} \\",
        r"\midrule",
        r"\textbf{Repository} & \textbf{Real Top-5 Mean} & \textbf{Null Top-5 Mean} & \textbf{Top-5 Ratio} & \textbf{Null Test MRR} & \textbf{Cat.\ A Main} & \textbf{Cat.\ B Main} & \textbf{Cat.\ C / Cat.\ D Main} \\",
        r"\midrule",
    ])
    for ds_name in DS_ORDER:
        ts = ds_map[ds_name]["treeshap_analysis"]
        r_t5 = ts["spw_to_candidate_interactions"]["top5_mean_abs"]
        n_t5 = ts["null_shuffled_spw_baseline"]["top5_mean_abs"]
        rat_t5 = ts["null_shuffled_spw_baseline"]["real_vs_null_ratio"]["top5_mean_ratio"]
        n_mrr = ts["null_shuffled_spw_baseline"]["test_set_metrics"]["mrr"]
        cats = ts["feature_main_effects"]["category_totals"]
        lines.append(
            f"{DS_DISPLAY_TEX[ds_name]} & {r_t5:.5f} & {n_t5:.5f} & {rat_t5:.2f}$\\times$ & {n_mrr:.4f} & "
            f"{cats['Cat_A_dev_attrs']:.4f} & {cats['Cat_B_interactions']:.4f} & "
            f"{cats['Cat_C_severity']:.4f} / {cats['Cat_D_spw_protos']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_shap.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_sensitivity(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    lines = [
        r"\begin{table*}[tb]",
        r"\centering",
        r"\caption{Temporal validation-split hyperparameter sensitivity analysis under strict C-1/C-2 isolation (zero test-set tuning; Track~1 Mozilla strict vs.\ Track~2 Eclipse IDE$^{\ddagger}$ CSV proxy): (Panel~A) Stage-1 retrieval pool size $K$ showing Recall@$K$, LTR Top-1, and LTR MRR; (Panel~B) hybrid weight $\alpha$ sweep. Default configuration ($K=20$, $\alpha=0.50$) is bolded.}",
        r"\label{tab:hyperparam_k}",
        r"\renewcommand{\arraystretch}{1.14}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}c ccc ccc ccc ccc@{}}",
        r"\toprule",
        r"\multicolumn{13}{@{}l}{\textbf{Panel A: Temporal Validation-Split Stage-1 Candidate Pool Size $K$ Sweep}} \\",
        r"\midrule",
        r"& \multicolumn{3}{c}{\textbf{Mozilla Firefox (T1)}} & \multicolumn{3}{c}{\textbf{Mozilla Core (T1)}} & \multicolumn{3}{c}{\textbf{Thunderbird (T1)}} & \multicolumn{3}{c}{\textbf{Eclipse IDE$^{\ddagger}$ (T2 Proxy)}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13}",
        r"$\mathbf{K}$ & \textbf{R@$K$} & \textbf{Top-1} & \textbf{MRR} & \textbf{R@$K$} & \textbf{Top-1} & \textbf{MRR} & \textbf{R@$K$} & \textbf{Top-1} & \textbf{MRR} & \textbf{R@$K$} & \textbf{Top-1} & \textbf{MRR} \\",
        r"\midrule",
    ]
    for k in [5, 10, 15, 20, 25, 30]:
        cells = []
        for ds in DS_ORDER:
            entry = ds_map[ds]["hyperparameter_sensitivity"]["k_validation_sweep"][str(k)]
            r_pct = entry["val_stage1_recall"]["recall_pct"]
            t1 = entry["val_ltr"]["top1"]
            mrr = entry["val_ltr"]["mrr"]
            if k == 20:
                cells.append(f"\\textbf{{{r_pct:.2f}}} & \\textbf{{{t1:.2f}}} & \\textbf{{{mrr:.4f}}}")
            else:
                cells.append(f"{r_pct:.2f} & {t1:.2f} & {mrr:.4f}")
        k_str = r"\textbf{20}" if k == 20 else str(k)
        lines.append(f"{k_str} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{13}{@{}l}{\textbf{Panel B: Temporal Validation-Split Hybrid Weight $\alpha$ Sweep ($\alpha=1.0$: Dense-Only; $\alpha=0.0$: Sparse-Only)}} \\",
        r"\midrule",
        r"$\alpha$ & \textbf{R@20} & \textbf{Top-1} & \textbf{MRR} & \textbf{R@20} & \textbf{Top-1} & \textbf{MRR} & \textbf{R@20} & \textbf{Top-1} & \textbf{MRR} & \textbf{R@20} & \textbf{Top-1} & \textbf{MRR} \\",
        r"\midrule",
    ])
    for a in ["0.00", "0.25", "0.50", "0.75", "1.00"]:
        cells = []
        for ds in DS_ORDER:
            entry = ds_map[ds]["hyperparameter_sensitivity"]["alpha_validation_sweep"][a]
            r_pct = entry["val_recall_at_20"]["recall_pct"]
            t1 = entry["val_ltr"]["top1"]
            mrr = entry["val_ltr"]["mrr"]
            if a == "0.50":
                cells.append(f"\\textbf{{{r_pct:.2f}}} & \\textbf{{{t1:.2f}}} & \\textbf{{{mrr:.4f}}}")
            else:
                cells.append(f"{r_pct:.2f} & {t1:.2f} & {mrr:.4f}")
        a_str = r"\textbf{0.50}" if a == "0.50" else a
        lines.append(f"{a_str} & " + " & ".join(cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_temporal_cv(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{5-fold expanding-window temporal cross-validation results under strict C-1/C-2 isolation (Track~1 Mozilla strict vs.\ Track~2 Eclipse IDE$^{\ddagger}$ conservative CSV proxy): raw per-fold Top-1 (\%) / MRR, Mean $\pm$ Std, and two-tailed fold-stratified paired bootstrap ($n=10{,}000$) Holm--Bonferroni-adjusted MRR $p_{\mathrm{holm}}$ comparing recency-free Hybrid SPW + LTR with the model in each row. $\uparrow$: Hybrid SPW + LTR has significantly higher MRR than the row's model; $\downarrow$: the row's model has significantly higher MRR than Hybrid SPW + LTR (so $\downarrow$ on the +Recency rows means that adding recency improves MRR). The +Recency rows show the raw fold-stratified $p_{\mathrm{strat}}$. $\pm$ gives the population standard deviation over the five folds.}",
        r"\label{tab:temporal_cv}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}ll ccccc cc@{}}",
        r"\toprule",
        r"\textbf{Repository} & \textbf{Model} & \textbf{Fold 1} & \textbf{Fold 2} & \textbf{Fold 3} & \textbf{Fold 4} & \textbf{Fold 5} & \textbf{Mean $\pm$ Std (Top-1 / MRR)} & $\mathbf{p_{\mathrm{holm}}}$ \textbf{(vs.\ LTR)} \\",
        r"\midrule",
    ]
    cv_models = [
        ("Hybrid SPW + LTR", "Hybrid SPW + LTR (Proposed)", True),
        ("Hybrid SPW + LTR + Recency", "Hybrid SPW + LTR + Recency", False),
        ("WSM-SPW", "WSM-SPW", False),
        ("WSM-Uniform", "WSM-Uniform", False),
        ("Popularity", "Most-Frequent-Developer", False),
        ("kNN Voting", "kNN Majority Voting", False),
        ("SVM (Cand.)", "SVM (Candidate Space)", False),
        ("SVM (Full Pool)", "SVM (Full Pool)", False),
        ("Alkhazi (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [TF-IDF Pool]", False),
        ("Alkhazi (2020) [Hybrid Pool]", "Alkhazi et al. (2020) [Hybrid Pool]", False),
    ]
    for track_idx, group in enumerate((TRACK1_ORDER, TRACK2_ORDER), start=1):
        _emit_track_banner(lines, 9, track_idx)
        for ds_name in group:
            cv = ds_map[ds_name]["temporal_cv_5fold"]
            pf = cv["per_fold"]
            summ = cv["summary"]
            sig = cv["fold_stratified_cv_significance"]["comparisons"]
            pooled_n = cv["fold_stratified_cv_significance"]["total_N"]
            models_here = list(cv_models)
            if "DistilRoBERTa (Cand Space)" in summ:
                models_here.append(("DistilRoBERTa (Full Pool)", "DistilRoBERTa (Full Pool)", False))
                models_here.append(("DistilRoBERTa (Cand. Space)", "DistilRoBERTa (Cand Space)", False))
            n_models = len(models_here)

            for idx, (label, mkey, is_prop) in enumerate(models_here):
                n_fmt = f"{pooled_n:,}".replace(",", "{,}")
                ds_col = rf"\multirow{{{n_models}}}{{*}}{{\shortstack[l]{{{DS_DISPLAY_TEX[ds_name]}\\($N={n_fmt}$)}}}}" if idx == 0 else ""
                fcells = [f"{pf[mkey][fi]['top1']:.2f} / {pf[mkey][fi]['mrr']:.4f}" for fi in range(5)]
                s = summ[mkey]
                ms = f"{s['top1_mean']:.2f}$\\pm${s['top1_std']:.2f} / {s['mrr_mean']:.4f}$\\pm${s['mrr_std']:.4f}"
                if is_prop:
                    p_str = "---"
                else:
                    dm = sig[mkey]["delta_mrr"]
                    pv_c = dm.get("p_value_holm_two_tailed", dm["p_value_two_tailed"])
                    dv_c = dm["observed_diff"]
                    arr_c = r"\uparrow" if dv_c > 0 else r"\downarrow"
                    if pv_c < 0.05:
                        p_str = rf"${pv_c:.4f}\;{arr_c}$"
                    else:
                        p_str = f"{pv_c:.4f}"
                if is_prop:
                    lines.append(f"{ds_col} & \\textbf{{{label}}} & " + " & ".join(f"\\textbf{{{c}}}" for c in fcells) + f" & \\textbf{{{ms}}} & {p_str} \\\\")
                else:
                    lines.append(f"{ds_col} & {label} & " + " & ".join(fcells) + f" & {ms} & {p_str} \\\\")
            lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_temporal_cv.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_temporal_cv_top35(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{5-fold expanding-window temporal cross-validation Top-3 (\%) and Top-5 (\%) results under strict C-1/C-2 isolation (companion to Table~\ref{tab:temporal_cv}; Track~1 Mozilla strict vs.\ Track~2 Eclipse IDE$^{\ddagger}$ CSV proxy). $\pm$ gives the population standard deviation over the five folds.}",
        r"\label{tab:temporal_cv_top35}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\resizebox{\textwidth}{!}{%",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}ll ccccc c@{}}",
        r"\toprule",
        r"\textbf{Repository} & \textbf{Model} & \textbf{Fold 1} & \textbf{Fold 2} & \textbf{Fold 3} & \textbf{Fold 4} & \textbf{Fold 5} & \textbf{Mean $\pm$ Std (Top-3 / Top-5)} \\",
        r"\midrule",
    ]
    cv_models = [
        ("Hybrid SPW + LTR", "Hybrid SPW + LTR (Proposed)", True),
        ("Hybrid SPW + LTR + Recency", "Hybrid SPW + LTR + Recency", False),
        ("WSM-SPW", "WSM-SPW", False),
        ("WSM-Uniform", "WSM-Uniform", False),
        ("Popularity", "Most-Frequent-Developer", False),
        ("kNN Voting", "kNN Majority Voting", False),
        ("SVM (Cand.)", "SVM (Candidate Space)", False),
        ("SVM (Full Pool)", "SVM (Full Pool)", False),
        ("Alkhazi (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [TF-IDF Pool]", False),
        ("Alkhazi (2020) [Hybrid Pool]", "Alkhazi et al. (2020) [Hybrid Pool]", False),
    ]
    for track_idx, group in enumerate((TRACK1_ORDER, TRACK2_ORDER), start=1):
        _emit_track_banner(lines, 8, track_idx)
        for ds_name in group:
            cv = ds_map[ds_name]["temporal_cv_5fold"]
            pf = cv["per_fold"]
            summ = cv["summary"]
            pooled_n = cv["fold_stratified_cv_significance"]["total_N"]
            models_here = list(cv_models)
            if "DistilRoBERTa (Cand Space)" in summ:
                models_here.append(("DistilRoBERTa (Full Pool)", "DistilRoBERTa (Full Pool)", False))
                models_here.append(("DistilRoBERTa (Cand. Space)", "DistilRoBERTa (Cand Space)", False))
            n_models = len(models_here)

            for idx, (label, mkey, is_prop) in enumerate(models_here):
                n_fmt = f"{pooled_n:,}".replace(",", "{,}")
                ds_col = rf"\multirow{{{n_models}}}{{*}}{{\shortstack[l]{{{DS_DISPLAY_TEX[ds_name]}\\($N={n_fmt}$)}}}}" if idx == 0 else ""
                fcells = [f"{pf[mkey][fi]['top3']:.2f} / {pf[mkey][fi]['top5']:.2f}" for fi in range(5)]
                s = summ[mkey]
                ms = f"{s['top3_mean']:.2f}$\\pm${s['top3_std']:.2f}\\,/\\,{s['top5_mean']:.2f}$\\pm${s['top5_std']:.2f}"
                if is_prop:
                    lines.append(f"{ds_col} & \\textbf{{{label}}} & " + " & ".join(f"\\textbf{{{c}}}" for c in fcells) + f" & \\textbf{{{ms}}} \\\\")
                else:
                    lines.append(f"{ds_col} & {label} & " + " & ".join(fcells) + f" & {ms} \\\\")
            lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_temporal_cv_top35.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_latency(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    stages = [
        ("SBERT Bug Encoding", "sbert_encode"),
        ("TF-IDF Vectorization", "tfidf_transform"),
        ("Dense Index Search", "dense_search"),
        ("Sparse Index Search + C-1 Mask + Top-$K$", "sparse_search"),
        ("SPW Prototype Scoring", "spw_prototype_scoring"),
        ("Candidate \\& Feature Construction", "candidate_feature_construction"),
        ("XGBRanker Prediction", "xgb_predict"),
    ]
    lines = [
        r"\begin{table*}[tb]",
        r"\centering",
        r"\caption{Hardware-verified single-query CPU inference latency (\texttt{batch\_size=1}, Intel Core Ultra 5 125U, CPU-only) under strict C-1 isolation, reported as Mean / p95 (ms): (Panel~A) 7-stage breakdown and baseline model comparison at $K=20$; (Panel~B) end-to-end Hybrid SPW + LTR latency across $K \in \{5, 10, 15, 20, 25, 30\}$.}",
        r"\label{tab:latency_breakdown}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l cccc@{}}",
        r"\toprule",
        r"\multicolumn{5}{@{}l}{\textbf{Panel A: Per-Stage Breakdown \& Baseline Comparison at $K=20$ (Mean / p95 ms)}} \\",
        r"\midrule",
        r"\textbf{Pipeline Stage / Model} & \textbf{Mozilla Firefox (T1)} & \textbf{Mozilla Core (T1)} & \textbf{Thunderbird (T1)} & \textbf{Eclipse IDE$^{\ddagger}$ (T2 Proxy)} \\",
        r"\midrule",
    ]
    for label, skey in stages:
        cells = []
        for ds in DS_ORDER:
            st = ds_map[ds]["latency_benchmark"]["ltr_by_k"]["20"]["stage_breakdown"][skey]
            cells.append(f"{st['mean_ms']:.2f} / {st['p95_ms']:.2f}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    sim_cells = [
        f"{ds_map[ds]['latency_benchmark']['ltr_by_k']['20']['similarity_search']['mean_ms']:.2f} / "
        f"{ds_map[ds]['latency_benchmark']['ltr_by_k']['20']['similarity_search']['p95_ms']:.2f}"
        for ds in DS_ORDER
    ]
    lines.append(r"Similarity Search Subtotal (Dense + Sparse + C-1 Mask) & " + " & ".join(sim_cells) + r" \\")
    lines.append(r"\midrule")
    tot_cells = [
        f"\\textbf{{{ds_map[ds]['latency_benchmark']['ltr_by_k']['20']['total_e2e']['mean_ms']:.2f} / "
        f"{ds_map[ds]['latency_benchmark']['ltr_by_k']['20']['total_e2e']['p95_ms']:.2f}}}"
        for ds in DS_ORDER
    ]
    lines.append(r"\textbf{Total End-to-End (Hybrid SPW + LTR)} & " + " & ".join(tot_cells) + r" \\")
    rec_cells = [
        f"{ds_map[ds]['latency_benchmark']['ltr_recency_k20']['mean_ms']:.2f} / "
        f"{ds_map[ds]['latency_benchmark']['ltr_recency_k20']['p95_ms']:.2f}"
        for ds in DS_ORDER
    ]
    lines.append(r"Hybrid SPW + LTR + Recency ($K=20$) & " + " & ".join(rec_cells) + r" \\")
    wsm_cells = [
        f"{ds_map[ds]['latency_benchmark']['wsm_spw_k20']['mean_ms']:.2f} / "
        f"{ds_map[ds]['latency_benchmark']['wsm_spw_k20']['p95_ms']:.2f}"
        for ds in DS_ORDER
    ]
    lines.append(r"WSM-SPW ($K=20$) & " + " & ".join(wsm_cells) + r" \\")
    alk_cells = [
        f"{ds_map[ds]['latency_benchmark']['alkhazi_2020_k20']['mean_ms']:.2f} / "
        f"{ds_map[ds]['latency_benchmark']['alkhazi_2020_k20']['p95_ms']:.2f}"
        for ds in DS_ORDER
    ]
    lines.append(r"Alkhazi et al.\ (2020) ($K=20$) & " + " & ".join(alk_cells) + r" \\")
    dr_cells = [
        f"{ds_map[ds]['latency_benchmark']['distilroberta_cpu']['total_e2e']['mean_ms']:.2f} / "
        f"{ds_map[ds]['latency_benchmark']['distilroberta_cpu']['total_e2e']['p95_ms']:.2f}"
        for ds in DS_ORDER
    ]
    lines.append(r"Fine-Tuned DistilRoBERTa (Single Forward Pass) & " + " & ".join(dr_cells) + r" \\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\textbf{Panel B: End-to-End Hybrid SPW + LTR CPU Latency Across Candidate Pool Size $K$ (Mean / p95 ms)}} \\",
        r"\midrule",
    ])
    for k in [5, 10, 15, 20, 25, 30]:
        k_cells = []
        for ds in DS_ORDER:
            e2e = ds_map[ds]["latency_benchmark"]["ltr_by_k"][str(k)]["total_e2e"]
            if k == 20:
                k_cells.append(f"\\textbf{{{e2e['mean_ms']:.2f} / {e2e['p95_ms']:.2f}}}")
            else:
                k_cells.append(f"{e2e['mean_ms']:.2f} / {e2e['p95_ms']:.2f}")
        k_label = r"$\mathbf{K = 20}$ \textbf{(Default)}" if k == 20 else f"$K = {k}$"
        lines.append(f"{k_label} & " + " & ".join(k_cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_latency.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_cv_significance(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{5-fold expanding-window temporal CV paired significance tests under strict C-1/C-2 isolation (fold-stratified paired bootstrap, $n=10{,}000$ resamples; Track~1 Mozilla strict vs.\ Track~2 Eclipse IDE$^{\ddagger}$ CSV proxy): (Panel~A) Hybrid SPW + LTR (Proposed) minus competitive baselines with Holm--Bonferroni-adjusted two-tailed $p_{\mathrm{holm}}$; (Panel~B) head-to-head Hybrid SPW + LTR + Recency (22-dim) minus recency-free Hybrid SPW + LTR and Alkhazi et al.\ (2020) with raw two-tailed $p_{\mathrm{strat}}$.}",
        r"\label{tab:cv_significance}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}ll cc cc@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\textbf{Panel A: Hybrid SPW + LTR (Proposed) Minus Competitive Baselines (Holm--Bonferroni Adjusted)}} \\",
        r"\midrule",
        r"\textbf{Repository} & \textbf{Baseline} & $\mathbf{\Delta\mathrm{Top\text{-}1}}$ \textbf{(pp) [95\% CI]} & \textbf{Top-1} $\mathbf{p_{\mathrm{strat}}\,/\,p_{\mathrm{holm}}}$ & $\mathbf{\Delta\mathrm{MRR}}$ \textbf{[95\% CI]} & \textbf{MRR} $\mathbf{p_{\mathrm{strat}}\,/\,p_{\mathrm{holm}}}$ \\",
        r"\midrule",
    ]
    panel_a_models = [
        ("WSM-SPW", "WSM-SPW"),
        ("WSM-Uniform", "WSM-Uniform"),
        ("Popularity", "Most-Frequent-Developer"),
        ("kNN Voting", "kNN Majority Voting"),
        ("SVM (Cand.)", "SVM (Candidate Space)"),
        ("SVM (Full Pool)", "SVM (Full Pool)"),
        ("Alkhazi (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [TF-IDF Pool]"),
        ("Alkhazi (2020) [Hybrid Pool]", "Alkhazi et al. (2020) [Hybrid Pool]"),
    ]
    for ds_name in DS_ORDER:
        cv = ds_map[ds_name]["temporal_cv_5fold"]
        fscv = cv["fold_stratified_cv_significance"]
        comps = fscv["comparisons"]
        pooled_n = fscv["total_N"]
        n_fmt = f"{pooled_n:,}".replace(",", "{,}")
        models_here = list(panel_a_models)
        if "DistilRoBERTa (Cand Space)" in comps:
            models_here.append(("DistilRoBERTa (Full Pool)", "DistilRoBERTa (Full Pool)"))
            models_here.append(("DistilRoBERTa (Cand. Space)", "DistilRoBERTa (Cand Space)"))
        n_rows = len(models_here)
        for idx, (label, mkey) in enumerate(models_here):
            ds_col = rf"\multirow{{{n_rows}}}{{*}}{{\shortstack[l]{{{DS_DISPLAY_TEX[ds_name]}\\($N={n_fmt}$)}}}}" if idx == 0 else ""
            dt = comps[mkey]["delta_top1_pp"]
            dm = comps[mkey]["delta_mrr"]
            dt_str = f"{_nz(dt['observed_diff']):+.2f} [{_nz(dt['ci_95_low']):+.2f}, {_nz(dt['ci_95_high']):+.2f}]"
            pt_str = f"{fmt_p(dt['p_value_two_tailed'])} / {fmt_p(dt['p_value_holm_two_tailed'])}"
            dm_str = f"{_nz(dm['observed_diff']):+.4f} [{_nz(dm['ci_95_low']):+.4f}, {_nz(dm['ci_95_high']):+.4f}]"
            pm_str = f"{fmt_p(dm['p_value_two_tailed'])} / {fmt_p(dm['p_value_holm_two_tailed'])}"
            lines.append(f"{ds_col} & {label} & {dt_str} & {pt_str} & {dm_str} & {pm_str} \\\\")
        lines.append(r"\midrule")

    lines.extend([
        r"\multicolumn{6}{@{}l}{\textbf{Panel B: Head-to-Head Hybrid SPW + LTR + Recency (22-dim) Comparisons (Raw Two-Tailed $p_{\mathrm{strat}}$)}} \\",
        r"\midrule",
        r"\textbf{Repository} & \textbf{Comparator (vs.\ +Recency)} & $\mathbf{\Delta\mathrm{Top\text{-}1}}$ \textbf{(pp) [95\% CI]} & \textbf{Top-1} $\mathbf{p_{\mathrm{strat}}}$ & $\mathbf{\Delta\mathrm{MRR}}$ \textbf{[95\% CI]} & \textbf{MRR} $\mathbf{p_{\mathrm{strat}}}$ \\",
        r"\midrule",
    ])
    panel_b_models = [
        ("Hybrid SPW + LTR (Recency-Free)", "Hybrid SPW + LTR (Proposed)"),
        ("Alkhazi et al. (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [TF-IDF Pool]"),
        ("Alkhazi et al. (2020) [Hybrid Pool]", "Alkhazi et al. (2020) [Hybrid Pool]"),
    ]
    for ds_name in DS_ORDER:
        cv = ds_map[ds_name]["temporal_cv_5fold"]
        pooled_n = cv["fold_stratified_cv_significance"]["total_N"]
        n_fmt = f"{pooled_n:,}".replace(",", "{,}")
        rec = cv["recency_head_to_head_significance"]["fold_stratified"]
        for idx, (label, mkey) in enumerate(panel_b_models):
            ds_col = rf"\multirow{{3}}{{*}}{{\shortstack[l]{{{DS_DISPLAY_TEX[ds_name]}\\($N={n_fmt}$)}}}}" if idx == 0 else ""
            dt = rec[mkey]["delta_top1_pp"]
            dm = rec[mkey]["delta_mrr"]
            dt_str = f"{_nz(dt['observed_diff']):+.2f} [{_nz(dt['ci_95_low']):+.2f}, {_nz(dt['ci_95_high']):+.2f}]"
            pt_str = fmt_p(dt["p_value_two_tailed"])
            dm_str = f"{_nz(dm['observed_diff']):+.4f} [{_nz(dm['ci_95_low']):+.4f}, {_nz(dm['ci_95_high']):+.4f}]"
            pm_str = fmt_p(dm["p_value_two_tailed"])
            lines.append(f"{ds_col} & {label} & {dt_str} & {pt_str} & {dm_str} & {pm_str} \\\\")
        lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_cv_significance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_conditional_stage2(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    lines = [
        r"\begin{table*}[tb]",
        r"\centering",
        r"\caption{Stage-2 Conditional Ranking Fidelity restricted strictly to queries whose true resolver is captured in the Stage-1 candidate pool ($d^* \in C_i$, $K=20$) under strict C-1/C-2 isolation (Track~1 Mozilla strict vs.\ Track~2 Eclipse IDE$^{\ddagger}$ CSV proxy).}",
        r"\label{tab:conditional_stage2}",
        r"\renewcommand{\arraystretch}{1.14}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}ll cccccc cccccc@{}}",
        r"\toprule",
        r"& & \multicolumn{6}{c}{\textbf{Held-Out Test Split (200 Bugs, $d^*\!\in C_i$)}} & \multicolumn{6}{c}{\textbf{5-Fold Temporal CV Pooled ($d^*\!\in C_i$)}} \\",
        r"\cmidrule(lr){3-8} \cmidrule(lr){9-14}",
        r"\textbf{Repository} & \textbf{Model} & \textbf{Captured (R@20)} & \textbf{Top-1} & \textbf{Top-3} & \textbf{Top-5} & \textbf{MRR} & \textbf{Miss (\%)} & \textbf{Captured (R@20)} & \textbf{Top-1} & \textbf{Top-3} & \textbf{Top-5} & \textbf{MRR} & \textbf{Miss (\%)} \\",
        r"\midrule",
    ]
    models = [
        (r"\textbf{Hybrid SPW + LTR}", "Hybrid SPW + LTR (Proposed)", True),
        ("Hybrid SPW + LTR + Recency", "Hybrid SPW + LTR + Recency", False),
    ]
    for track_idx, group in enumerate((TRACK1_ORDER, TRACK2_ORDER), start=1):
        _emit_track_banner(lines, 14, track_idx)
        for ds_name in group:
            ss_cond = ds_map[ds_name]["single_split_conditional_stage2"]
            cv_cond = ds_map[ds_name]["temporal_cv_5fold"]["conditional_stage2"]
            for idx, (label, mkey, is_bold) in enumerate(models):
                ds_col = rf"\multirow{{2}}{{*}}{{{DS_DISPLAY_TEX[ds_name]}}}" if idx == 0 else ""
                s = ss_cond[mkey]
                c = cv_cond[mkey]["pooled"]
                s_cap = f"{s['n_captured']}/{s['n_total']} ({s['stage1_recall_pct']:.2f}\\%)"
                c_cap = f"{c['n_captured']:,}/{c['n_total']:,} ({c['stage1_recall_pct']:.2f}\\%)".replace(",", "{,}")
                if is_bold:
                    lines.append(
                        f"{ds_col} & {label} & {s_cap} & \\textbf{{{s['cond_top1']:.2f}}} & \\textbf{{{s['cond_top3']:.2f}}} & "
                        f"\\textbf{{{s['cond_top5']:.2f}}} & \\textbf{{{s['cond_mrr']:.4f}}} & \\textbf{{{s['cond_top1_miss_rate']:.2f}}} & "
                        f"{c_cap} & \\textbf{{{c['cond_top1']:.2f}}} & \\textbf{{{c['cond_top3']:.2f}}} & "
                        f"\\textbf{{{c['cond_top5']:.2f}}} & \\textbf{{{c['cond_mrr']:.4f}}} & \\textbf{{{c['cond_top1_miss_rate']:.2f}}} \\\\"
                    )
                else:
                    lines.append(
                        f"{ds_col} & {label} & {s_cap} & {s['cond_top1']:.2f} & {s['cond_top3']:.2f} & "
                        f"{s['cond_top5']:.2f} & {s['cond_mrr']:.4f} & {s['cond_top1_miss_rate']:.2f} & "
                        f"{c_cap} & {c['cond_top1']:.2f} & {c['cond_top3']:.2f} & "
                        f"{c['cond_top5']:.2f} & {c['cond_mrr']:.4f} & {c['cond_top1_miss_rate']:.2f} \\\\"
                    )
            lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_conditional_stage2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab_single_split_significance(data: dict, tab_dir: Path) -> None:
    ds_map = data["datasets"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{200-bug held-out chronological single-split paired significance tests under strict C-1/C-2 isolation (Track~1 Mozilla strict vs.\ Track~2 Eclipse IDE$^{\ddagger}$ CSV proxy): Hybrid SPW + LTR (Proposed) minus each comparator using paired bootstrap ($n=10{,}000$ resamples) with 95\% CIs, raw two-tailed $p_{\mathrm{boot}}$, Holm--Bonferroni-adjusted two-tailed $p_{\mathrm{holm}}$ across all 13 baseline comparisons per repository (raw $p_{\mathrm{boot}}$ for +Recency), and exact two-tailed McNemar's Top-1 test $p_{\mathrm{McN}}$ ($n_{10}$: LTR only correct; $n_{01}$: comparator only correct).}",
        r"\label{tab:single_split_sig}",
        r"\renewcommand{\arraystretch}{0.94}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}ll ccc cc@{}}",
        r"\toprule",
        r"\textbf{Repository} & \textbf{Comparator (vs.\ LTR)} & $\mathbf{\Delta\mathrm{Top\text{-}1}}$ \textbf{(pp) [95\% CI]} & \textbf{Top-1} $\mathbf{p_{\mathrm{boot}}\,/\,p_{\mathrm{holm}}}$ & \textbf{Exact McNemar} $\mathbf{p_{\mathrm{McN}}}\;(\mathbf{n_{10}/n_{01}})$ & $\mathbf{\Delta\mathrm{MRR}}$ \textbf{[95\% CI]} & \textbf{MRR} $\mathbf{p_{\mathrm{boot}}\,/\,p_{\mathrm{holm}}}$ \\",
        r"\midrule",
    ]
    comparators = [
        ("WSM-SPW", "WSM-SPW"),
        ("WSM-Uniform", "WSM-Uniform"),
        ("Popularity", "Most-Frequent-Developer"),
        ("TF-IDF + Cosine (Val-Selected)", "TF-IDF + Cosine"),
        ("BM25 Sparse Retrieval (Val-Selected)", "BM25"),
        ("SBERT + Cosine (Val-Selected)", "SBERT + Cosine"),
        ("kNN Voting", "kNN Majority Voting"),
        ("SVM (Cand.)", "SVM (Candidate Space)"),
        ("SVM (Full Pool)", "SVM (Full Pool)"),
        ("Alkhazi (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [TF-IDF Pool]"),
        ("Alkhazi (2020) [Hybrid Pool]", "Alkhazi et al. (2020) [Hybrid Pool]"),
        ("DistilRoBERTa (Full Pool)", "DistilRoBERTa (Dipongkor 2023, Full Pool)"),
        ("DistilRoBERTa (Cand. Space)", "DistilRoBERTa (Dipongkor 2023, Cand Space)"),
        ("Hybrid SPW + LTR + Recency", "Hybrid SPW + LTR + Recency"),
    ]
    for ds_name in DS_ORDER:
        ss = ds_map[ds_name]["single_split_significance"]
        n_rows = len(comparators)
        for idx, (label, mkey) in enumerate(comparators):
            ds_col = rf"\multirow{{{n_rows}}}{{*}}{{\shortstack[l]{{{DS_DISPLAY_TEX[ds_name]}\\($N=200$)}}}}" if idx == 0 else ""
            entry = ss[mkey]
            dt = entry["paired_bootstrap"]["delta_top1_pp"]
            dm = entry["paired_bootstrap"]["delta_mrr"]
            mc = entry["mcnemar"]
            dt_str = f"{_nz(dt['observed_diff']):+.2f} [{_nz(dt['ci_95_low']):+.2f}, {_nz(dt['ci_95_high']):+.2f}]"
            pt_holm = dt.get("p_value_holm_two_tailed")
            pt_str = f"{fmt_p(dt['p_value_two_tailed'])} / {fmt_p(pt_holm)}" if pt_holm is not None else f"{fmt_p(dt['p_value_two_tailed'])} / ---"
            mc_str = f"{fmt_p(mc['p_value_exact'])} ({mc['n10_proposed_only']}/{mc['n01_baseline_only']})"
            dm_str = f"{_nz(dm['observed_diff']):+.4f} [{_nz(dm['ci_95_low']):+.4f}, {_nz(dm['ci_95_high']):+.4f}]"
            pm_holm = dm.get("p_value_holm_two_tailed")
            pm_str = f"{fmt_p(dm['p_value_two_tailed'])} / {fmt_p(pm_holm)}" if pm_holm is not None else f"{fmt_p(dm['p_value_two_tailed'])} / ---"
            lines.append(f"{ds_col} & {label} & {dt_str} & {pt_str} & {mc_str} & {dm_str} & {pm_str} \\\\")
        lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}%", r"}", r"\end{table*}"])
    (tab_dir / "tab_single_split_significance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    canon_path = Path("results") / "canonical_results.json"
    with open(canon_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    fig_dir = Path("figures")
    tab_dir = Path("tables")
    tab_dir.mkdir(parents=True, exist_ok=True)

    print("Generating publication-quality PDF figures in figures/ ...", flush=True)
    generate_figures(data, fig_dir)

    print("Generating LaTeX tables in tables/ ...", flush=True)
    write_tab_main_results(data, tab_dir)
    write_tab_baselines(data, tab_dir)
    write_tab_ablation(data, tab_dir)
    write_tab_shap(data, tab_dir)
    write_tab_sensitivity(data, tab_dir)
    write_tab_temporal_cv(data, tab_dir)
    write_tab_temporal_cv_top35(data, tab_dir)
    write_tab_cv_significance(data, tab_dir)
    write_tab_conditional_stage2(data, tab_dir)
    write_tab_single_split_significance(data, tab_dir)
    write_tab_latency(data, tab_dir)

    print("[DONE] All 5 PDF figures and 11 LaTeX tables generated strictly from results/canonical_results.json.", flush=True)


if __name__ == "__main__":
    main()
