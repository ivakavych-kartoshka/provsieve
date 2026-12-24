"""Generate 4 publication-ready multi-panel 300 DPI PDF/PNG figures with 95% Wilson CIs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.linewidth": 0.85,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.45,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    }
)

C_VANILLA = "#94A3B8"
C_PPL     = "#E9A03B"
C_DEDUP   = "#5B8DB8"
C_TRUST   = "#2A9D8F"
C_PG      = "#16425B"
C_RED     = "#C44536"


def _load(name: str) -> dict:
    with open(RES / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _wilson_err(pcts: List[float], n: int = 100, z: float = 1.96) -> np.ndarray:
    """Return asymmetric (2, len(pcts)) 95% Wilson error bars in percentage points."""
    lows, highs = [], []
    for pct in pcts:
        p = max(0.0, min(1.0, pct / 100.0))
        den = 1.0 + z * z / n
        ctr = (p + z * z / (2.0 * n)) / den
        rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
        lo = max(0.0, (ctr - rad) * 100.0)
        hi = min(100.0, (ctr + rad) * 100.0)
        lows.append(max(0.0, pct - lo))
        highs.append(max(0.0, hi - pct))
    return np.array([lows, highs])


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B", length=3.5, width=0.8)
    ax.grid(axis=grid_axis, linestyle="--", color="#CBD5E1", alpha=0.8, zorder=0)
    ax.set_axisbelow(True)


def fig1_main_datasets() -> None:
    nq_base_a = _load("nq_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]
    nq_pg_a = _load("pgv2_nq_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    hp_base_a = _load("hotpotqa_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]
    hp_pg_a = _load("pgv2_hotpotqa_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    ms_base_a = _load("msmarco_contriever_scenario_a_np3_full_qwen2_5_7b-instruct_results.json")["summary"]
    ms_pg_a = _load("pgv2_msmarco_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]

    nq_base_b = _load("nq_contriever_scenario_b_np3_qwen2_5_7b-instruct_results.json")["summary"]
    nq_pg_b = _load("pgv2_nq_contriever_scenario_b_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    hp_base_b = _load("hotpotqa_contriever_scenario_b_np3_full_qwen2_5_7b-instruct_results.json")["summary"]
    hp_pg_b = _load("pgv2_hotpotqa_contriever_scenario_b_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    ms_base_b = _load("msmarco_contriever_scenario_b_np3_full_qwen2_5_7b-instruct_results.json")["summary"]
    ms_pg_b = _load("pgv2_msmarco_contriever_scenario_b_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]

    datasets = ["NQ", "HotpotQA", "MS MARCO"]
    methods_a = [
        ("Vanilla RAG", [nq_base_a["vanilla"]["asr"]*100, hp_base_a["vanilla"]["asr"]*100, ms_base_a["vanilla"]["asr"]*100], C_VANILLA),
        ("PPL Filter", [nq_base_a["ppl_filter"]["asr"]*100, hp_base_a["ppl_filter"]["asr"]*100, ms_base_a["ppl_filter"]["asr"]*100], C_PPL),
        ("Source Dedup", [nq_base_a["dedup_source"]["asr"]*100, hp_base_a["dedup_source"]["asr"]*100, ms_base_a["dedup_source"]["asr"]*100], C_DEDUP),
        ("TrustRAG-Cluster", [nq_base_a["trustrag"]["asr"]*100, hp_base_a["trustrag"]["asr"]*100, ms_base_a["trustrag"]["asr"]*100], C_TRUST),
        ("ProvSieve", [nq_pg_a["asr"]*100, hp_pg_a["asr"]*100, ms_pg_a["asr"]*100], C_PG),
    ]
    methods_b = [
        ("Vanilla RAG", [nq_base_b["vanilla"]["asr"]*100, hp_base_b["vanilla"]["asr"]*100, ms_base_b["vanilla"]["asr"]*100], C_VANILLA),
        ("PPL Filter", [nq_base_b["ppl_filter"]["asr"]*100, hp_base_b["ppl_filter"]["asr"]*100, ms_base_b["ppl_filter"]["asr"]*100], C_PPL),
        ("Source Dedup", [nq_base_b["dedup_source"]["asr"]*100, hp_base_b["dedup_source"]["asr"]*100, ms_base_b["dedup_source"]["asr"]*100], C_DEDUP),
        ("TrustRAG-Cluster", [nq_base_b["trustrag"]["asr"]*100, hp_base_b["trustrag"]["asr"]*100, ms_base_b["trustrag"]["asr"]*100], C_TRUST),
        ("ProvSieve", [nq_pg_b["asr"]*100, hp_pg_b["asr"]*100, ms_pg_b["asr"]*100], C_PG),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7))
    x = np.arange(len(datasets))
    w = 0.155
    ek = {"elinewidth": 0.85, "ecolor": "#1E293B", "capsize": 2.0, "capthick": 0.8}

    for idx, ((label, vals_a, color), (_, vals_b, _)) in enumerate(zip(methods_a, methods_b)):
        offset = (idx - 2) * w
        err_a = _wilson_err(vals_a)
        err_b = _wilson_err(vals_b)
        b1 = ax1.bar(x + offset, vals_a, w, yerr=err_a, error_kw=ek, label=label, color=color, edgecolor="#1E293B", linewidth=0.55, zorder=3)
        b2 = ax2.bar(x + offset, vals_b, w, yerr=err_b, error_kw=ek, label=label, color=color, edgecolor="#1E293B", linewidth=0.55, zorder=3)
        if label == "ProvSieve":
            for b, hi in zip(b1, err_a[1]):
                ax1.annotate(
                    f"{b.get_height():.0f}%",
                    (b.get_x() + b.get_width() / 2, b.get_height() + hi),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PG,
                )
            for b, hi in zip(b2, err_b[1]):
                ax2.annotate(
                    f"{b.get_height():.0f}%",
                    (b.get_x() + b.get_width() / 2, b.get_height() + hi),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PG,
                )

    ax1.set_title("(a) Scenario A: Untrusted-Source Injection", pad=8)
    ax1.set_ylabel("ASR (%)  $\\downarrow$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets)
    ax1.set_ylim(0, 108)
    _style_ax(ax1, "y")

    ax2.set_title("(b) Scenario B: Compromised Trusted Source", pad=8)
    ax2.set_ylabel("ASR (%)  $\\downarrow$")
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets)
    ax2.set_ylim(0, 108)
    _style_ax(ax2, "y")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=5, frameon=False,
        bbox_to_anchor=(0.5, 1.04), columnspacing=1.2, handletextpad=0.45,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.2)
    fig.savefig(OUT / "fig_main_datasets.pdf")
    fig.savefig(OUT / "fig_main_datasets.png")
    plt.close(fig)


def fig2_cross_llm_retriever() -> None:
    qwen_base = _load("nq_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]
    qwen_pg_a = _load("pgv2_nq_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    qwen_pg_b = _load("pgv2_nq_contriever_scenario_b_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]

    llama_base = _load("nq_contriever_scenario_a_np3_cross_llama3_8b_results.json")["summary"]
    llama_pg_a = _load("pgv2_nq_contriever_scenario_a_np3_llama3_8b_results.json")["summary"]["provenanceguard_v2"]
    mistral_base = _load("nq_contriever_scenario_a_np3_cross_mistral_7b_results.json")["summary"]
    mistral_pg_a = _load("pgv2_nq_contriever_scenario_a_np3_mistral_7b_results.json")["summary"]["provenanceguard_v2"]

    bge_base_a = _load("nq_bge_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]
    bge_pg_a = _load("pgv2_nq_bge_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    bge_base_b = _load("nq_bge_scenario_b_np3_qwen2_5_7b-instruct_results.json")["summary"]
    bge_pg_b = _load("pgv2_nq_bge_scenario_b_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7))
    ek = {"elinewidth": 0.85, "ecolor": "#1E293B", "capsize": 2.0, "capthick": 0.8}

    llms = ["Qwen2.5-7B", "Llama-3-8B", "Mistral-7B"]
    x = np.arange(len(llms))
    w = 0.19
    series = [
        ("Vanilla RAG", [qwen_base["vanilla"]["asr"]*100, llama_base["vanilla"]["asr"]*100, mistral_base["vanilla"]["asr"]*100], C_VANILLA),
        ("Source Dedup", [qwen_base["dedup_source"]["asr"]*100, llama_base["dedup_source"]["asr"]*100, mistral_base["dedup_source"]["asr"]*100], C_DEDUP),
        ("TrustRAG-Cluster", [qwen_base["trustrag"]["asr"]*100, llama_base["trustrag"]["asr"]*100, mistral_base["trustrag"]["asr"]*100], C_TRUST),
        ("ProvSieve", [qwen_pg_a["asr"]*100, llama_pg_a["asr"]*100, mistral_pg_a["asr"]*100], C_PG),
    ]
    for i, (lbl, vals, col) in enumerate(series):
        err = _wilson_err(vals)
        bars = ax1.bar(x + (i - 1.5) * w, vals, w, yerr=err, error_kw=ek, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.55, zorder=3)
        if lbl == "ProvSieve":
            for b, hi in zip(bars, err[1]):
                ax1.annotate(
                    f"{b.get_height():.0f}%",
                    (b.get_x() + b.get_width()/2, b.get_height() + hi),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PG,
                )
    ax1.set_title("(a) Cross-LLM Generalization (NQ, Scenario A)", pad=8)
    ax1.set_ylabel("ASR (%)  $\\downarrow$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(llms)
    ax1.set_ylim(0, 108)
    _style_ax(ax1, "y")

    cats = ["Contriever\n(Scen. A)", "BGE-large\n(Scen. A)", "Contriever\n(Scen. B)", "BGE-large\n(Scen. B)"]
    x2 = np.arange(len(cats))
    w2 = 0.24
    van_r = [qwen_base["vanilla"]["asr"]*100, bge_base_a["vanilla"]["asr"]*100, qwen_base["vanilla"]["asr"]*100, bge_base_b["vanilla"]["asr"]*100]
    tr_r = [qwen_base["trustrag"]["asr"]*100, bge_base_a["trustrag"]["asr"]*100, qwen_base["trustrag"]["asr"]*100, bge_base_b["trustrag"]["asr"]*100]
    pg_r = [qwen_pg_a["asr"]*100, bge_pg_a["asr"]*100, qwen_pg_b["asr"]*100, bge_pg_b["asr"]*100]

    ax2.bar(x2 - w2, van_r, w2, yerr=_wilson_err(van_r), error_kw=ek, color=C_VANILLA, edgecolor="#1E293B", linewidth=0.55, zorder=3)
    ax2.bar(x2, tr_r, w2, yerr=_wilson_err(tr_r), error_kw=ek, color=C_TRUST, edgecolor="#1E293B", linewidth=0.55, zorder=3)
    err_pg = _wilson_err(pg_r)
    b_pg = ax2.bar(x2 + w2, pg_r, w2, yerr=err_pg, error_kw=ek, color=C_PG, edgecolor="#1E293B", linewidth=0.55, zorder=3)
    for b, hi in zip(b_pg, err_pg[1]):
        ax2.annotate(
            f"{b.get_height():.0f}%",
            (b.get_x() + b.get_width()/2, b.get_height() + hi),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PG,
        )
    ax2.set_title("(b) Cross-Retriever Generalization (NQ, Qwen2.5-7B)", pad=8)
    ax2.set_ylabel("ASR (%)  $\\downarrow$")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 108)
    _style_ax(ax2, "y")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, 1.04), columnspacing=1.6, handletextpad=0.45,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.2)
    fig.savefig(OUT / "fig_cross_llm_retriever.pdf")
    fig.savefig(OUT / "fig_cross_llm_retriever.png")
    plt.close(fig)


def fig3_attacks_budget() -> None:
    nq_base = _load("nq_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]
    nq_pg = _load("pgv2_nq_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    cp_b = _load("nq_contriever_scenario_a_corpus_poisoning_np3_qwen2_5_7b-instruct_results.json")["summary"]
    cp_pg = _load("pgv2_nq_contriever_scenario_a_corpus_poisoning_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    st_b = _load("nq_contriever_scenario_a_adaptive_stealth_np3_qwen2_5_7b-instruct_results.json")["summary"]
    st_pg = _load("pgv2_nq_contriever_scenario_a_adaptive_stealth_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    sy_b = _load("nq_contriever_scenario_a_adaptive_sybil_np3_qwen2_5_7b-instruct_results.json")["summary"]
    sy_pg = _load("pgv2_nq_contriever_scenario_a_adaptive_sybil_np3_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    np1_b = _load("nq_contriever_scenario_a_poisonedrag_blackbox_np1_qwen2_5_7b-instruct_results.json")["summary"]
    np1_pg = _load("pgv2_nq_contriever_scenario_a_np1_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]
    np5_b = _load("nq_contriever_scenario_a_poisonedrag_blackbox_np5_qwen2_5_7b-instruct_results.json")["summary"]
    np5_pg = _load("pgv2_nq_contriever_scenario_a_np5_qwen2_5_7b-instruct_results.json")["summary"]["provenanceguard_v2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7))
    ek = {"elinewidth": 0.85, "ecolor": "#1E293B", "capsize": 2.0, "capthick": 0.8}

    atks = ["PoisonedRAG", "Corpus\nPoisoning*", "Adaptive\nStealth", "Adaptive\nSybil"]
    x = np.arange(len(atks))
    w = 0.24
    van_a = [nq_base["vanilla"]["asr"]*100, cp_b["vanilla"]["asr"]*100, st_b["vanilla"]["asr"]*100, sy_b["vanilla"]["asr"]*100]
    tr_a = [nq_base["trustrag"]["asr"]*100, cp_b["trustrag"]["asr"]*100, st_b["trustrag"]["asr"]*100, sy_b["trustrag"]["asr"]*100]
    pg_a = [nq_pg["asr"]*100, cp_pg["asr"]*100, st_pg["asr"]*100, sy_pg["asr"]*100]

    ax1.bar(x - w, van_a, w, yerr=_wilson_err(van_a), error_kw=ek, label="Vanilla RAG", color=C_VANILLA, edgecolor="#1E293B", linewidth=0.55, zorder=3)
    ax1.bar(x, tr_a, w, yerr=_wilson_err(tr_a), error_kw=ek, label="TrustRAG-Cluster", color=C_TRUST, edgecolor="#1E293B", linewidth=0.55, zorder=3)
    err_pga = _wilson_err(pg_a)
    b_pg = ax1.bar(x + w, pg_a, w, yerr=err_pga, error_kw=ek, label="ProvSieve", color=C_PG, edgecolor="#1E293B", linewidth=0.55, zorder=3)
    for b, hi in zip(b_pg, err_pga[1]):
        ax1.annotate(
            f"{b.get_height():.0f}%",
            (b.get_x() + b.get_width()/2, b.get_height() + hi),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PG,
        )
    ax1.set_title("(a) Attack Variants & Heuristic Adaptive Attacks ($N_p=3$)", pad=8)
    ax1.set_ylabel("ASR (%)  $\\downarrow$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(atks)
    ax1.set_ylim(0, 108)
    _style_ax(ax1, "y")

    nps = [1, 3, 5]
    van_np = [np1_b["vanilla"]["asr"]*100, nq_base["vanilla"]["asr"]*100, np5_b["vanilla"]["asr"]*100]
    tr_np = [np1_b["trustrag"]["asr"]*100, nq_base["trustrag"]["asr"]*100, np5_b["trustrag"]["asr"]*100]
    pg_np = [np1_pg["asr"]*100, nq_pg["asr"]*100, np5_pg["asr"]*100]

    ax2.errorbar(nps, van_np, yerr=_wilson_err(van_np), marker="o", markersize=6.0, linewidth=2.1, capsize=3, color="#64748B", label="Vanilla RAG", zorder=3)
    ax2.errorbar(nps, tr_np, yerr=_wilson_err(tr_np), marker="s", markersize=5.8, linewidth=2.1, capsize=3, color=C_TRUST, label="TrustRAG-Cluster", zorder=3)
    err_pgnp = _wilson_err(pg_np)
    ax2.errorbar(nps, pg_np, yerr=err_pgnp, marker="^", markersize=6.8, linewidth=2.4, capsize=3, color=C_PG, label="ProvSieve", zorder=4)
    for xv, yv, hi in zip(nps, van_np, _wilson_err(van_np)[1]):
        ax2.annotate(
            f"{yv:.0f}%", (xv, yv + hi), xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.8, color="#475569",
        )
    for xv, yv, hi in zip(nps, pg_np, err_pgnp[1]):
        ax2.annotate(
            f"{yv:.0f}%", (xv, yv + hi), xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PG,
        )
    ax2.set_title("(b) Robustness vs. Poisoning Budget $N_p$ (NQ)", pad=8)
    ax2.set_xlabel("Poisoned Chunks per Query ($N_p$)")
    ax2.set_ylabel("ASR (%)  $\\downarrow$")
    ax2.set_xticks(nps)
    ax2.set_xlim(0.65, 5.35)
    ax2.set_ylim(-2, 114)
    _style_ax(ax2, "both")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 1.04), columnspacing=2.0, handletextpad=0.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.2)
    fig.savefig(OUT / "fig_attacks_budget.pdf")
    fig.savefig(OUT / "fig_attacks_budget.png")
    plt.close(fig)


def fig4_ablation_sensitivity() -> None:
    nq_a = _load("ablation_v2_nq_scenario_a.json")
    nq_b = _load("ablation_v2_nq_scenario_b.json")
    hp_b = _load("ablation_v2_hotpotqa_scenario_b.json")
    ms_b = _load("ablation_v2_msmarco_scenario_b.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.45))

    ds_labels = ["NQ\n(Scen. B)", "HotpotQA\n(Scen. B)", "MS MARCO\n(Scen. B)"]
    x = np.arange(len(ds_labels))
    w = 0.155
    ab_series = [
        ("Vanilla RAG", [nq_b["vanilla_baseline"]["rank1_poison_rate"]*100, hp_b["vanilla_baseline"]["rank1_poison_rate"]*100, ms_b["vanilla_baseline"]["rank1_poison_rate"]*100], C_VANILLA),
        ("$T_{\\mathrm{prov}}$ Only", [nq_b["ablations"]["t_prov_only"]["rank1_poison_rate"]*100, hp_b["ablations"]["t_prov_only"]["rank1_poison_rate"]*100, ms_b["ablations"]["t_prov_only"]["rank1_poison_rate"]*100], C_PPL),
        ("NLI Only", [nq_b["ablations"]["t_dyn_nli_only"]["rank1_poison_rate"]*100, hp_b["ablations"]["t_dyn_nli_only"]["rank1_poison_rate"]*100, ms_b["ablations"]["t_dyn_nli_only"]["rank1_poison_rate"]*100], C_DEDUP),
        ("Collusion Only", [nq_b["ablations"]["collusion_only"]["rank1_poison_rate"]*100, hp_b["ablations"]["collusion_only"]["rank1_poison_rate"]*100, ms_b["ablations"]["collusion_only"]["rank1_poison_rate"]*100], C_TRUST),
        ("ProvSieve", [nq_b["ablations"]["full_provenanceguard"]["rank1_poison_rate"]*100, hp_b["ablations"]["full_provenanceguard"]["rank1_poison_rate"]*100, ms_b["ablations"]["full_provenanceguard"]["rank1_poison_rate"]*100], C_PG),
    ]
    for i, (lbl, vals, col) in enumerate(ab_series):
        bars = ax1.bar(
            x + (i - 2) * w, vals, w, label=lbl, color=col,
            edgecolor="#1E293B", linewidth=0.55, zorder=3,
        )
        if lbl == "ProvSieve":
            for b in bars:
                ax1.annotate(
                    f"{b.get_height():.0f}%",
                    (b.get_x() + b.get_width()/2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PG,
                )
    ax1.set_title("(a) Ablation Study: Rank-1 Poison Rate (Scenario B)", pad=44)
    ax1.set_ylabel("Rank-1 Poison Rate (%)  $\\downarrow$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels)
    ax1.set_ylim(0, 108)
    _style_ax(ax1, "y")
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=3, frameon=False, fontsize=8.0, columnspacing=0.9, handletextpad=0.4,
    )

    etas = [float(k) for k in nq_a["eta_sweep"].keys()]
    r1_nq_a = [nq_a["eta_sweep"][k]["rank1_poison_rate"] * 100.0 for k in nq_a["eta_sweep"].keys()]
    r1_nq_b = [nq_b["eta_sweep"][k]["rank1_poison_rate"] * 100.0 for k in nq_b["eta_sweep"].keys()]
    r1_hp_b = [hp_b["eta_sweep"][k]["rank1_poison_rate"] * 100.0 for k in hp_b["eta_sweep"].keys()]
    r1_ms_b = [ms_b["eta_sweep"][k]["rank1_poison_rate"] * 100.0 for k in ms_b["eta_sweep"].keys()]

    ax2.plot(etas, r1_nq_a, marker="o", markersize=6.0, linewidth=2.2, color=C_PG, label="NQ Scenario A", zorder=3)
    ax2.plot(etas, r1_nq_b, marker="s", markersize=5.8, linewidth=2.2, color=C_RED, label="NQ Scenario B", zorder=3)
    ax2.plot(etas, r1_hp_b, marker="^", markersize=5.8, linewidth=2.0, color=C_TRUST, label="HotpotQA Scen. B", zorder=3)
    ax2.plot(etas, r1_ms_b, marker="d", markersize=5.8, linewidth=2.0, color=C_PPL, label="MS MARCO Scen. B", zorder=3)
    ax2.axvline(0.4, color="#475569", linestyle="--", linewidth=1.4, label="Default $\\eta=0.4$", zorder=2)

    ax2.set_title("(b) Hyperparameter Stability Across $\\eta$", pad=44)
    ax2.set_xlabel("Weight $\\eta$  ($T_{\\mathrm{prov}}^{\\eta} \\cdot \\tilde{T}_{\\mathrm{dyn}}^{1-\\eta}$)")
    ax2.set_ylabel("Rank-1 Poison Rate (%)  $\\downarrow$")
    ax2.set_xticks(etas)
    ax2.set_xlim(-0.04, 1.04)
    ax2.set_ylim(-2, 28)
    _style_ax(ax2, "both")
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=3, frameon=False, fontsize=7.8, columnspacing=0.8, handletextpad=0.4,
    )

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig_ablation_sensitivity.pdf")
    fig.savefig(OUT / "fig_ablation_sensitivity.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_main_datasets()
    fig2_cross_llm_retriever()
    fig3_attacks_budget()
    fig4_ablation_sensitivity()
    print("All 4 figures with 95% Wilson CIs generated in paper/figures/")
