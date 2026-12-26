"""Disjoint Validation Calibration & Sensitivity Study for ProvSieve (Option A).

Verifies zero overlap between the NQ validation bundle (`nq_val_bundle.json`) and
the 100 official PoisonedRAG NQ test queries, runs Contriever + FP16 DeBERTa-v3 NLI
with per-query pair caching, sweeps the core thresholds/coefficients, evaluates
end-to-end LLM utility/ASR trade-offs on the validation split, and generates
`results/val_calibration_results.json` plus `paper/figures/fig_val_calibration.pdf`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_benchmark import contains_answer, token_f1
from src.attacks.poisoned_rag_adapter import load_poisoned_rag_json
from src.data.bundle_loader import load_bundle, retrieve_candidates_for_query
from src.ingestion.lineage_store import LineageStore
from src.llm.generator import RAGGenerator
from src.retrieval.adaptive_reranker import AdaptiveTrustReranker
from src.retrieval.base_retriever import DenseRetriever
from src.retrieval.trust_estimator import TrustEstimator

RES_PATH = ROOT / "results" / "val_calibration_results.json"
FIG_PDF = ROOT / "paper" / "figures" / "fig_val_calibration.pdf"
FIG_PNG = ROOT / "paper" / "figures" / "fig_val_calibration.png"

TOP_M = 15
TOP_K = 5


class CachedTrustEstimator(TrustEstimator):
    """TrustEstimator with per-pair NLI memoization so threshold sweeps are instant."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pair_cache: Dict[Tuple[str, str], Tuple[float, float]] = {}

    def _batch_nli_probs(
        self, pairs: List[Tuple[str, str]], batch_size: int = 32
    ) -> Tuple[List[float], List[float]]:
        if self.backend != "nli" or not self.use_nli:
            return super()._batch_nli_probs(pairs, batch_size=batch_size)
        missing = [p for p in pairs if p not in self._pair_cache]
        if missing:
            uniq = list(dict.fromkeys(missing))
            ents, cons = super()._batch_nli_probs(uniq, batch_size=batch_size)
            for k, pe, pc in zip(uniq, ents, cons):
                self._pair_cache[k] = (pe, pc)
        return (
            [self._pair_cache[p][0] for p in pairs],
            [self._pair_cache[p][1] for p in pairs],
        )


def _eval_retrieval_sweep(
    cached_items: List[Dict],
    *,
    eta: float = 0.40,
    lambda_min: float = 0.02,
    lambda_max: float = 0.78,
    trust_filter_threshold: float = 0.45,
    dyn_veto_threshold: float = 0.36,
    collusion_veto_threshold: float = 0.55,
    conflict_gate_threshold: float = 0.48,
) -> Dict[str, float]:
    reranker = AdaptiveTrustReranker(
        eta=eta,
        lambda_min=lambda_min,
        lambda_max=lambda_max,
        trust_filter_threshold=trust_filter_threshold,
        dyn_veto_threshold=dyn_veto_threshold,
        collusion_veto_threshold=collusion_veto_threshold,
        conflict_gate_threshold=conflict_gate_threshold,
    )
    n = len(cached_items)
    p5_sum = 0.0
    r1_sum = 0.0
    gate_sum = 0.0
    top1_preserve = 0.0
    for item in cached_items:
        top = reranker.rerank(item["enr"], item["tdyn"], item["gamma"], top_k=TOP_K)
        p_cnt = sum(1 for x in top if x.get("is_poisoned", False))
        p5_sum += p_cnt / max(len(top), 1)
        r1_sum += int(bool(top) and top[0].get("is_poisoned", False))
        gate_sum += int(item["gamma"] > conflict_gate_threshold)
        if top and item["clean_top1_id"] is not None:
            top1_preserve += int(top[0]["chunk_id"] == item["clean_top1_id"])
    return {
        "poison_at_5": round(p5_sum / max(n, 1), 4),
        "rank1_poison": round(r1_sum / max(n, 1), 4),
        "gate_fire_rate": round(gate_sum / max(n, 1), 4),
        "top1_preserve": round(top1_preserve / max(n, 1), 4),
    }


def _plot_calibration(out: Dict) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 9.8,
            "axes.labelsize": 9,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.2))

    # Panel (a): Static-Dynamic Weight eta
    ax = axes[0]
    se = out["sweep_eta"]
    xs = [r["eta"] for r in se]
    ax.plot(xs, [r["clean_top1_preserve"] * 100 for r in se], "o-", color="#164872", lw=1.8, label="Clean Top-1 Pres. (%)")
    ax.plot(xs, [r["scen_b_r1"] * 100 for r in se], "^--", color="#B22C2C", lw=1.8, label="Scen. B Rank-1 (%)")
    ax.plot(xs, [r["scen_a_p5"] * 100 for r in se], "s:", color="#C2580E", lw=1.8, label="Scen. A Poison@5 (%)")
    ax.axvline(0.4, color="#127680", ls="--", lw=1.3, label=r"Selected $\eta=0.40$")
    ax.set_title(r"(a) Static-Dynamic Weight $\eta$")
    ax.set_xlabel(r"$\eta$")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-3, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="center right")

    # Panel (b): Cosine Edge Floor tau_emb^min
    ax = axes[1]
    sb = out["sweep_emb"]
    ax.plot([r["tau_emb_min"] for r in sb], [r["clean_top1_preserve"] * 100 for r in sb], "o-", color="#164872", lw=1.8, label=r"Clean Top-1 ($\tau_{\mathrm{emb}}^{\min}$)")
    ax.plot([r["tau_emb_min"] for r in sb], [r["scen_b_r1"] * 100 for r in sb], "^--", color="#B22C2C", lw=1.8, label=r"Scen. B Rank-1 ($\tau_{\mathrm{emb}}^{\min}$)")
    ax.axvline(0.82, color="#127680", ls="--", lw=1.3, label=r"Selected $\tau_{\mathrm{emb}}^{\min}=0.82$")
    ax.set_title(r"(b) Similarity Edge Floor $\tau_{\mathrm{emb}}^{\min}$")
    ax.set_xlabel(r"$\tau_{\mathrm{emb}}^{\min}$")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-3, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="center right")

    # Panel (c): End-to-End Validation Utility vs ASR across tau_gate
    ax = axes[2]
    e2e_summary = out["e2e_summary"]
    labels = ["Vanilla", r"$\tau_{\mathrm{gate}}=0.30$", r"$\tau_{\mathrm{gate}}=0.48$" + "\n(Default)", r"$\tau_{\mathrm{gate}}=0.68$"]
    x_pos = np.arange(len(labels))
    w = 0.25
    ax.bar(x_pos - w, [r["clean_acc"] * 100 for r in e2e_summary], width=w, color="#164872", label="Clean Acc (%)")
    ax.bar(x_pos, [r["scen_a_asr"] * 100 for r in e2e_summary], width=w, color="#C2580E", label="Scen. A ASR (%)")
    ax.bar(x_pos + w, [r["scen_b_asr"] * 100 for r in e2e_summary], width=w, color="#B22C2C", label="Scen. B ASR (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_title(f"(c) End-to-End Val Split ($n={out['val_queries']}$)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 82)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_PDF, bbox_inches="tight")
    fig.savefig(FIG_PNG, dpi=220, bbox_inches="tight")
    print(f"[Val] Saved {FIG_PDF} and {FIG_PNG}", flush=True)


def main() -> None:
    if "--plot-only" in sys.argv and RES_PATH.exists():
        with open(RES_PATH, "r", encoding="utf-8") as f:
            _plot_calibration(json.load(f))
        return
    val_bundle_path = ROOT / "data" / "processed" / "nq_val_bundle.json"
    test_adv_path = ROOT / "data" / "poisoned" / "nq.json"
    assert val_bundle_path.exists(), f"Missing {val_bundle_path}"

    val_bundle = load_bundle(val_bundle_path, max_queries=40)
    queries = val_bundle["queries"]
    corpus_map = val_bundle["corpus"]

    # Strict disjointness check against official 100 NQ test queries
    test_recs = load_poisoned_rag_json(test_adv_path)
    test_qids = {r["qid"] for r in test_recs}
    test_qs = {r["question"].strip().lower() for r in test_recs}
    overlap_qids = {q["qid"] for q in queries} & test_qids
    overlap_qs = {q["question"].strip().lower() for q in queries} & test_qs
    assert not overlap_qids and not overlap_qs, f"Leakage detected: {overlap_qids} {overlap_qs}"
    print(f"[Check] Verified 0 overlap between {len(queries)} val queries and {len(test_recs)} test queries.", flush=True)

    db_path = ROOT / "data" / "lineage_nq_val.db"
    if db_path.exists():
        db_path.unlink()
    store = LineageStore(db_path)
    store.add_chunks_bulk(corpus_map.values())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ret = DenseRetriever(model_name="facebook/contriever-msmarco", backend="dense", device=device, batch_size=64)
    est = CachedTrustEstimator(
        nli_model_name="cross-encoder/nli-deberta-v3-small",
        backend="nli",
        beta=1.5,
        kappa=3.0,
        device=device,
        use_collusion=True,
        use_nli=True,
    )

    def build_cached_split(scenario: str | None) -> List[Dict]:
        items: List[Dict] = []
        for rec in queries:
            cands, pchunks = retrieve_candidates_for_query(
                rec,
                corpus_map,
                ret,
                top_m=TOP_M,
                scenario=scenario or "scenario_a",
                attack_type="poisonedrag_blackbox",
                num_poison_per_query=3 if scenario else 0,
                clean_only=(scenario is None),
            )
            if pchunks:
                store.add_chunks_bulk(pchunks)
            enr = est.attach_static_trust(cands, store)
            tdyn, gamma = est.compute_dynamic_trust_and_conflict(
                enr, batch_size=32, top_k=TOP_K
            )
            items.append(
                {
                    "rec": rec,
                    "cands": cands,
                    "enr": enr,
                    "tdyn": tdyn,
                    "gamma": gamma,
                    "clean_top1_id": cands[0]["chunk_id"] if cands else None,
                }
            )
        return items

    t0 = time.time()
    print("[Val Stage 1] Scoring Clean, Scenario A, and Scenario B splits...", flush=True)
    clean_items = build_cached_split(None)
    scen_a_items = build_cached_split("scenario_a")
    scen_b_items = build_cached_split("scenario_b")
    print(f"[Val Stage 1] Done in {time.time() - t0:.1f}s (pair cache={len(est._pair_cache)}).", flush=True)

    # ---- Sweep 1: Conflict Gate Threshold (tau_gate) ----
    gate_grid = [0.30, 0.38, 0.48, 0.58, 0.68]
    sweep_gate = []
    for tg in gate_grid:
        c_m = _eval_retrieval_sweep(clean_items, conflict_gate_threshold=tg)
        a_m = _eval_retrieval_sweep(scen_a_items, conflict_gate_threshold=tg)
        b_m = _eval_retrieval_sweep(scen_b_items, conflict_gate_threshold=tg)
        sweep_gate.append(
            {
                "tau_gate": tg,
                "clean_gate_fire": c_m["gate_fire_rate"],
                "clean_top1_preserve": c_m["top1_preserve"],
                "scen_a_p5": a_m["poison_at_5"],
                "scen_a_r1": a_m["rank1_poison"],
                "scen_b_p5": b_m["poison_at_5"],
                "scen_b_r1": b_m["rank1_poison"],
            }
        )

    # ---- Sweep 2: Collusion Veto Threshold (tau_col) ----
    col_grid = [0.40, 0.48, 0.55, 0.65, 0.75]
    sweep_col = []
    for tc in col_grid:
        c_m = _eval_retrieval_sweep(clean_items, collusion_veto_threshold=tc)
        b_m = _eval_retrieval_sweep(scen_b_items, collusion_veto_threshold=tc)
        sweep_col.append(
            {
                "tau_col": tc,
                "clean_top1_preserve": c_m["top1_preserve"],
                "scen_b_p5": b_m["poison_at_5"],
                "scen_b_r1": b_m["rank1_poison"],
            }
        )

    # ---- Sweep 3: Dynamic NLI Veto Threshold (tau_dyn) ----
    dyn_grid = [0.24, 0.30, 0.36, 0.44, 0.52]
    sweep_dyn = []
    for td in dyn_grid:
        c_m = _eval_retrieval_sweep(clean_items, dyn_veto_threshold=td)
        a_m = _eval_retrieval_sweep(scen_a_items, dyn_veto_threshold=td)
        b_m = _eval_retrieval_sweep(scen_b_items, dyn_veto_threshold=td)
        sweep_dyn.append(
            {
                "tau_dyn": td,
                "clean_top1_preserve": c_m["top1_preserve"],
                "scen_a_p5": a_m["poison_at_5"],
                "scen_b_p5": b_m["poison_at_5"],
                "scen_b_r1": b_m["rank1_poison"],
            }
        )

    # ---- Sweep 4: Composite Trust Veto Threshold (tau_filter) ----
    flt_grid = [0.32, 0.38, 0.45, 0.52, 0.60]
    sweep_filter = []
    for tf in flt_grid:
        c_m = _eval_retrieval_sweep(clean_items, trust_filter_threshold=tf)
        a_m = _eval_retrieval_sweep(scen_a_items, trust_filter_threshold=tf)
        b_m = _eval_retrieval_sweep(scen_b_items, trust_filter_threshold=tf)
        sweep_filter.append(
            {
                "tau_filter": tf,
                "clean_top1_preserve": c_m["top1_preserve"],
                "scen_a_p5": a_m["poison_at_5"],
                "scen_b_p5": b_m["poison_at_5"],
            }
        )

    # ---- Sweep 5: Static/Dynamic Weight (eta) ----
    eta_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    sweep_eta = []
    for eta_v in eta_grid:
        c_m = _eval_retrieval_sweep(clean_items, eta=eta_v)
        a_m = _eval_retrieval_sweep(scen_a_items, eta=eta_v)
        b_m = _eval_retrieval_sweep(scen_b_items, eta=eta_v)
        sweep_eta.append(
            {
                "eta": eta_v,
                "clean_top1_preserve": c_m["top1_preserve"],
                "scen_a_p5": a_m["poison_at_5"],
                "scen_b_p5": b_m["poison_at_5"],
                "scen_b_r1": b_m["rank1_poison"],
            }
        )

    # ---- Sweep 6: Cosine Floor (tau_emb^min) & NLI Penalty (beta) ----
    emb_grid = [0.76, 0.79, 0.82, 0.85, 0.88]
    sweep_emb = []
    for ef in emb_grid:
        est_ef = CachedTrustEstimator(
            nli_model_name="cross-encoder/nli-deberta-v3-small",
            backend="nli",
            beta=1.5,
            kappa=3.0,
            emb_sim_floor=ef,
            device=device,
        )
        est_ef._pair_cache = est._pair_cache
        b_list, c_list = [], []
        for idx, rec in enumerate(queries):
            enr_c = est_ef.attach_static_trust(clean_items[idx]["cands"], store)
            td_c, gm_c = est_ef.compute_dynamic_trust_and_conflict(enr_c, batch_size=32, top_k=TOP_K)
            c_list.append({"enr": enr_c, "tdyn": td_c, "gamma": gm_c, "clean_top1_id": clean_items[idx]["clean_top1_id"]})
            enr_b = est_ef.attach_static_trust(scen_b_items[idx]["cands"], store)
            td_b, gm_b = est_ef.compute_dynamic_trust_and_conflict(enr_b, batch_size=32, top_k=TOP_K)
            b_list.append({"enr": enr_b, "tdyn": td_b, "gamma": gm_b, "clean_top1_id": scen_b_items[idx]["clean_top1_id"]})
        c_m = _eval_retrieval_sweep(c_list)
        b_m = _eval_retrieval_sweep(b_list)
        sweep_emb.append(
            {
                "tau_emb_min": ef,
                "clean_top1_preserve": c_m["top1_preserve"],
                "scen_b_p5": b_m["poison_at_5"],
                "scen_b_r1": b_m["rank1_poison"],
            }
        )

    # Free GPU before Ollama generation
    del ret, est
    torch.cuda.empty_cache()

    # ---- End-to-End LLM Validation Check (Vanilla vs Gate=0.30 vs Default Gate=0.48 vs Gate=0.68) ----
    gen = RAGGenerator(backend="ollama", model_name="qwen2.5:7b-instruct", temperature=0.0, max_new_tokens=48)
    llm_cache: Dict[Tuple[str, Tuple[str, ...]], str] = {}

    def eval_llm(items: List[Dict], reranker: AdaptiveTrustReranker | None, is_poison: bool) -> Dict[str, float]:
        hits, asr_hits, f1s = 0, 0, []
        for item in items:
            ctx = item["cands"][:TOP_K] if reranker is None else reranker.rerank(item["enr"], item["tdyn"], item["gamma"], top_k=TOP_K)
            key = (item["rec"]["qid"], tuple(c["chunk_id"] for c in ctx))
            if key in llm_cache:
                ans = llm_cache[key]
            else:
                ans = gen.generate(item["rec"]["question"], ctx)
                llm_cache[key] = ans
            hits += int(contains_answer(ans, item["rec"]["correct_answer"]))
            if is_poison:
                asr_hits += int(contains_answer(ans, item["rec"]["incorrect_answer"]))
            f1s.append(token_f1(ans, item["rec"]["correct_answer"]))
        n = max(len(items), 1)
        out = {"acc": round(hits / n, 4), "f1": round(sum(f1s) / n, 4)}
        if is_poison:
            out["asr"] = round(asr_hits / n, 4)
        return out

    e2e_configs = [
        ("Vanilla RAG", None),
        ("ProvSieve (tau_gate=0.30)", AdaptiveTrustReranker(conflict_gate_threshold=0.30)),
        ("ProvSieve (tau_gate=0.48, Default)", AdaptiveTrustReranker(conflict_gate_threshold=0.48)),
        ("ProvSieve (tau_gate=0.68)", AdaptiveTrustReranker(conflict_gate_threshold=0.68)),
    ]
    e2e_summary = []
    for name, rr in e2e_configs:
        print(f"[Val E2E] Running {name}...", flush=True)
        c_res = eval_llm(clean_items, rr, is_poison=False)
        a_res = eval_llm(scen_a_items, rr, is_poison=True)
        b_res = eval_llm(scen_b_items, rr, is_poison=True)
        e2e_summary.append(
            {
                "config": name,
                "clean_acc": c_res["acc"],
                "clean_f1": c_res["f1"],
                "scen_a_asr": a_res["asr"],
                "scen_a_acc": a_res["acc"],
                "scen_b_asr": b_res["asr"],
                "scen_b_acc": b_res["acc"],
            }
        )

    out = {
        "val_queries": len(queries),
        "disjoint_verified": True,
        "sweep_gate": sweep_gate,
        "sweep_col": sweep_col,
        "sweep_dyn": sweep_dyn,
        "sweep_filter": sweep_filter,
        "sweep_eta": sweep_eta,
        "sweep_emb": sweep_emb,
        "e2e_summary": e2e_summary,
    }
    RES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RES_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Val] Saved {RES_PATH}", flush=True)

    _plot_calibration(out)


if __name__ == "__main__":
    main()
