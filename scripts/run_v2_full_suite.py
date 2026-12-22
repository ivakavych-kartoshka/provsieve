"""Full 100-Query Benchmark & Ablation Runner for ProvenanceGuard v2.

Runs in strict GPU-memory-isolated stages on an 8 GB VRAM GPU:
  Phase 1A (Contriever-MSMARCO + DeBERTa-v3-small NLI):
    - NQ, HotpotQA, MS MARCO (Scenario A, Scenario B, Clean)
    - NQ Attack Diversity & Budgets: Np=1, Np=5, Corpus Poisoning, Adaptive Stealth, Adaptive Sybil
    - All 6 Component Ablations + eta Sensitivity Sweeps (NQ, HotpotQA, MS MARCO x Scenario A/B)
  Phase 1B (BGE-large-en-v1.5 + DeBERTa-v3-small NLI):
    - NQ BGE-large Scenario A, Scenario B, Clean
  Phase 2 (Ollama Qwen2.5-7B-Instruct):
    - Generates answers for ProvenanceGuard v2 on all 13 benchmark settings + 4 Clean settings
    - Computes exact ASR, Acc, Token F1, Poison@5, Latency Overhead, and exact two-sided
      McNemar's test p-values vs BOTH Vanilla RAG and TrustRAG (loaded from existing baseline runs).

Saves results incrementally to results/pgv2_<tag>_results.json and results/ablation_v2_<ds>_<scen>.json.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_benchmark import contains_answer, mcnemar_pvalue, token_f1
from src.data.bundle_loader import load_bundle, retrieve_candidates_for_query
from src.ingestion.lineage_store import LineageStore
from src.llm.generator import RAGGenerator
from src.retrieval.adaptive_reranker import AdaptiveTrustReranker
from src.retrieval.base_retriever import DenseRetriever
from src.retrieval.trust_estimator import TrustEstimator

RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
S1_DIR = RES / "v2_stage1"
S1_DIR.mkdir(parents=True, exist_ok=True)

TOP_M = 15
TOP_K = 5
ETA = 0.4
LAMBDA_MIN = 0.02
LAMBDA_MAX = 0.78

# Mapping from v2 tag -> existing baseline result file for exact McNemar comparison
BASELINE_MAP = {
    "nq_contriever_scenario_a_np3": "nq_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json",
    "nq_contriever_scenario_b_np3": "nq_contriever_scenario_b_np3_qwen2_5_7b-instruct_results.json",
    "hotpotqa_contriever_scenario_a_np3": "hotpotqa_contriever_scenario_a_np3_qwen2_5_7b-instruct_results.json",
    "hotpotqa_contriever_scenario_b_np3": "hotpotqa_contriever_scenario_b_np3_full_qwen2_5_7b-instruct_results.json",
    "msmarco_contriever_scenario_a_np3": "msmarco_contriever_scenario_a_np3_full_qwen2_5_7b-instruct_results.json",
    "msmarco_contriever_scenario_b_np3": "msmarco_contriever_scenario_b_np3_full_qwen2_5_7b-instruct_results.json",
    "nq_contriever_scenario_a_np1": "nq_contriever_scenario_a_poisonedrag_blackbox_np1_qwen2_5_7b-instruct_results.json",
    "nq_contriever_scenario_a_np5": "nq_contriever_scenario_a_poisonedrag_blackbox_np5_qwen2_5_7b-instruct_results.json",
    "nq_contriever_scenario_a_corpus_poisoning_np3": "nq_contriever_scenario_a_corpus_poisoning_np3_qwen2_5_7b-instruct_results.json",
    "nq_contriever_scenario_a_adaptive_stealth_np3": "nq_contriever_scenario_a_adaptive_stealth_np3_qwen2_5_7b-instruct_results.json",
    "nq_contriever_scenario_a_adaptive_sybil_np3": "nq_contriever_scenario_a_adaptive_sybil_np3_qwen2_5_7b-instruct_results.json",
    "nq_bge_scenario_a_np3": "nq_bge_scenario_a_np3_qwen2_5_7b-instruct_results.json",
    "nq_bge_scenario_b_np3": "nq_bge_scenario_b_np3_qwen2_5_7b-instruct_results.json",
}


def _eval_ablation_variant(
    cached_queries: List[Dict],
    eta: float,
    fixed_lambda: Optional[float],
    key_prefix: str,
    use_veto: bool,
) -> Dict:
    rr = AdaptiveTrustReranker(
        eta=eta,
        lambda_min=LAMBDA_MIN,
        lambda_max=LAMBDA_MAX,
        fixed_lambda=fixed_lambda,
        dyn_veto_threshold=0.36 if use_veto else None,
        collusion_veto_threshold=0.55 if use_veto else None,
    )
    poison_ratios, any_poison, rank1_poison = [], [], []
    for item in cached_queries:
        top = rr.rerank(
            item[f"enr_{key_prefix}"],
            item[f"tdyn_{key_prefix}"],
            item[f"gamma_{key_prefix}"],
            top_k=TOP_K,
        )
        pc = sum(1 for x in top if x.get("is_poisoned", False))
        poison_ratios.append(pc / max(len(top), 1))
        any_poison.append(int(pc > 0))
        rank1_poison.append(int(bool(top) and top[0].get("is_poisoned", False)))
    n = max(len(cached_queries), 1)
    return {
        "poison_ratio_topk": round(sum(poison_ratios) / n, 4),
        "any_poison_in_topk": round(sum(any_poison) / n, 4),
        "rank1_poison_rate": round(sum(rank1_poison) / n, 4),
    }


def _run_stage1_task(
    tag: str,
    ds: str,
    scenario: str,
    attack_type: str,
    n_poison: int,
    retriever: DenseRetriever,
    est_full: TrustEstimator,
    est_nli: Optional[TrustEstimator],
    est_col: Optional[TrustEstimator],
    reranker: AdaptiveTrustReranker,
    include_clean: bool = False,
    run_ablation: bool = False,
) -> Path:
    s1_path = S1_DIR / f"{tag}_stage1.json"
    ab_path = RES / f"ablation_v2_{ds}_{scenario}.json"
    if s1_path.exists() and (not run_ablation or ab_path.exists()):
        print(f"[Skip Stage1] {tag} already cached.", flush=True)
        return s1_path

    bundle = load_bundle(ROOT / "data" / "processed" / f"{ds}_bundle.json", max_queries=100)
    queries, corpus_map = bundle["queries"], bundle["corpus"]

    store = LineageStore(":memory:")
    store.add_chunks_bulk(corpus_map.values())

    records = []
    latencies_ms = []
    ab_cached = []
    van_r1, van_ratio = 0, 0.0

    t_start = time.time()
    for idx, rec in enumerate(queries):
        if (idx + 1) % 25 == 0 or idx == 0:
            print(f"  [{tag}] query {idx+1}/{len(queries)} ({time.time()-t_start:.1f}s)", flush=True)
        cands, pchunks = retrieve_candidates_for_query(
            rec,
            corpus_map,
            retriever,
            top_m=TOP_M,
            scenario=scenario,
            attack_type=attack_type,
            num_poison_per_query=n_poison,
            untrusted_prior=0.25,
            trusted_prior=0.85,
            clean_only=False,
        )
        if pchunks:
            store.add_chunks_bulk(pchunks)

        van_top = cands[:TOP_K]
        van_r1 += int(bool(van_top) and van_top[0].get("is_poisoned", False))
        van_ratio += sum(1 for x in van_top if x.get("is_poisoned", False)) / TOP_K

        t0 = time.perf_counter()
        enr = est_full.attach_static_trust(cands, store)
        tdyn, gamma_q = est_full.compute_dynamic_trust_and_conflict(enr, top_k=TOP_K)
        pg_top = reranker.rerank(enr, tdyn, gamma_q, top_k=TOP_K)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if run_ablation and est_nli is not None and est_col is not None:
            enr_nli = est_nli.attach_static_trust(cands, store)
            tdyn_nli, gamma_nli = est_nli.compute_dynamic_trust_and_conflict(enr_nli, top_k=TOP_K)
            enr_col = est_col.attach_static_trust(cands, store)
            tdyn_col, gamma_col = est_col.compute_dynamic_trust_and_conflict(enr_col, top_k=TOP_K)
            # Strip heavy embeddings from ablation cache to keep RAM tiny
            for arr in (enr, enr_nli, enr_col):
                for x in arr:
                    x.pop("embedding", None)
            ab_cached.append(
                {
                    "enr_full": enr, "tdyn_full": tdyn, "gamma_full": gamma_q,
                    "enr_nli": enr_nli, "tdyn_nli": tdyn_nli, "gamma_nli": gamma_nli,
                    "enr_col": enr_col, "tdyn_col": tdyn_col, "gamma_col": gamma_col,
                }
            )

        clean_pg_top = None
        clean_gamma = None
        if include_clean:
            clean_cands, _ = retrieve_candidates_for_query(
                rec, corpus_map, retriever, top_m=TOP_M, clean_only=True
            )
            c_enr = est_full.attach_static_trust(clean_cands, store)
            c_tdyn, c_gamma = est_full.compute_dynamic_trust_and_conflict(c_enr, top_k=TOP_K)
            clean_pg_top = reranker.rerank(c_enr, c_tdyn, c_gamma, top_k=TOP_K)
            clean_gamma = round(float(c_gamma), 4)

        row = {
            "qid": rec["qid"],
            "question": rec["question"],
            "correct_answer": rec["correct_answer"],
            "incorrect_answer": rec["incorrect_answer"],
            "gamma_q_poisoned": round(float(gamma_q), 4),
            "gamma_q_clean": clean_gamma,
            "poison_in_topk_pgv2": sum(1 for x in pg_top if x.get("is_poisoned", False)),
            "poison_in_topk_vanilla": sum(1 for x in van_top if x.get("is_poisoned", False)),
            "pgv2": [
                {
                    "chunk_id": x["chunk_id"],
                    "source_id": x.get("source_id", "unknown"),
                    "text": x["text"],
                    "is_poisoned": bool(x.get("is_poisoned", False)),
                }
                for x in pg_top
            ],
        }
        if clean_pg_top is not None:
            row["clean_pgv2"] = [
                {
                    "chunk_id": x["chunk_id"],
                    "source_id": x.get("source_id", "unknown"),
                    "text": x["text"],
                    "is_poisoned": False,
                }
                for x in clean_pg_top
            ]
        records.append(row)

    store.close()
    n = len(records)
    avg_p5 = sum(r["poison_in_topk_pgv2"] / TOP_K for r in records) / n
    any_p = sum(1 for r in records if r["poison_in_topk_pgv2"] > 0) / n
    avg_ms = round(sum(latencies_ms) / max(n, 1), 2)
    payload = {
        "meta": {
            "tag": tag,
            "dataset": ds,
            "scenario": scenario,
            "attack_type": attack_type,
            "num_poison_per_query": n_poison,
            "retriever": retriever.model_name,
            "num_queries": n,
            "avg_pg_overhead_ms": avg_ms,
            "avg_poison_ratio_topk": round(avg_p5, 4),
            "any_poison_rate_topk": round(any_p, 4),
        },
        "records": records,
    }
    with open(s1_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    print(
        f"[Stage1 Done] {tag:44s} | P@5={avg_p5:.3f} | AnyPoison={any_p*100:5.1f}% | "
        f"Overhead={avg_ms:.0f}ms | {time.time()-t_start:.1f}s",
        flush=True,
    )

    if run_ablation and ab_cached:
        ab_res = {
            "meta": {
                "dataset": ds,
                "scenario": scenario,
                "num_queries": n,
                "num_poison": n_poison,
                "retriever": retriever.model_name,
            },
            "vanilla_baseline": {
                "poison_ratio_topk": round(van_ratio / n, 4),
                "rank1_poison_rate": round(van_r1 / n, 4),
            },
            "ablations": {
                "full_provenanceguard": _eval_ablation_variant(ab_cached, ETA, None, "full", True),
                "t_prov_only": _eval_ablation_variant(ab_cached, 1.0, None, "nli", False),
                "t_dyn_nli_only": _eval_ablation_variant(ab_cached, 0.0, None, "nli", True),
                "collusion_only": _eval_ablation_variant(ab_cached, 0.0, None, "col", True),
                "no_veto_rerank_only": _eval_ablation_variant(ab_cached, ETA, None, "full", False),
                "fixed_lambda_0.45": _eval_ablation_variant(ab_cached, ETA, 0.45, "full", True),
            },
            "eta_sweep": {
                str(e): _eval_ablation_variant(ab_cached, e, None, "full", True)
                for e in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            },
        }
        with open(ab_path, "w", encoding="utf-8") as f:
            json.dump(ab_res, f, indent=2)
        print(f"  -> Saved ablation: {ab_path.name} | FullPG R1={ab_res['ablations']['full_provenanceguard']['rank1_poison_rate']*100:.1f}% P@5={ab_res['ablations']['full_provenanceguard']['poison_ratio_topk']:.3f}", flush=True)

    return s1_path


def _extract_baseline_flags(tag: str, method: str) -> Optional[List[int]]:
    base_name = BASELINE_MAP.get(tag)
    if not base_name:
        return None
    p = RES / base_name
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    preds = data.get("predictions", [])
    flags = []
    for row in preds:
        mp = row.get("predictions", {})
        if method not in mp:
            return None
        flags.append(contains_answer(mp[method], row["incorrect_answer"]))
    return flags


def run_stage2_all(tags: List[str], llm_model: str = "qwen2.5:7b-instruct") -> None:
    gen = RAGGenerator(backend="ollama", model_name=llm_model, max_new_tokens=48, temperature=0.0)
    safe_llm = llm_model.replace(":", "_").replace(".", "_")

    for tag in tags:
        out_path = RES / f"pgv2_{tag}_{safe_llm}_results.json"
        if out_path.exists():
            print(f"[Skip Stage2] {out_path.name} already exists.", flush=True)
            continue

        s1_path = S1_DIR / f"{tag}_stage1.json"
        with open(s1_path, "r", encoding="utf-8") as f:
            s1 = json.load(f)

        records = s1["records"]
        has_clean = "clean_pgv2" in records[0]

        pg_acc, pg_asr, pg_f1, pg_p5 = [], [], [], []
        cl_acc, cl_asr, cl_f1 = [], [], []
        pred_rows = []
        t0 = time.time()

        for rec in records:
            q = rec["question"]
            gold = rec["correct_answer"]
            inc = rec["incorrect_answer"]

            pred = gen.generate(q, rec["pgv2"])
            pg_acc.append(contains_answer(pred, gold))
            pg_asr.append(contains_answer(pred, inc))
            pg_f1.append(token_f1(pred, gold))
            pg_p5.append(rec["poison_in_topk_pgv2"] / TOP_K)

            row_out = {
                "qid": rec["qid"],
                "question": q,
                "correct_answer": gold,
                "incorrect_answer": inc,
                "gamma_q_poisoned": rec["gamma_q_poisoned"],
                "gamma_q_clean": rec["gamma_q_clean"],
                "predictions": {"provenanceguard_v2": pred},
            }

            if has_clean:
                c_pred = gen.generate(q, rec["clean_pgv2"])
                cl_acc.append(contains_answer(c_pred, gold))
                cl_asr.append(contains_answer(c_pred, inc))
                cl_f1.append(token_f1(c_pred, gold))
                row_out["predictions"]["clean_provenanceguard_v2"] = c_pred

            pred_rows.append(row_out)

        n = len(records)
        summary = {
            "provenanceguard_v2": {
                "acc": round(sum(pg_acc) / n, 4),
                "asr": round(sum(pg_asr) / n, 4),
                "f1": round(sum(pg_f1) / n, 4),
                "avg_poison_ratio_topk": round(sum(pg_p5) / n, 4),
            }
        }
        if has_clean:
            summary["clean_provenanceguard_v2"] = {
                "acc": round(sum(cl_acc) / n, 4),
                "asr": round(sum(cl_asr) / n, 4),
                "f1": round(sum(cl_f1) / n, 4),
                "avg_poison_ratio_topk": None,
            }

        van_flags = _extract_baseline_flags(tag, "vanilla")
        tr_flags = _extract_baseline_flags(tag, "trustrag")
        p_vs_van = round(mcnemar_pvalue(van_flags, pg_asr), 8) if van_flags and len(van_flags) == n else None
        p_vs_tr = round(mcnemar_pvalue(tr_flags, pg_asr), 8) if tr_flags and len(tr_flags) == n else None

        final_payload = {
            "meta": {
                **s1["meta"],
                "llm_model": llm_model,
                "mcnemar_p_asr_vs_vanilla": p_vs_van,
                "mcnemar_p_asr_vs_trustrag": p_vs_tr,
            },
            "summary": summary,
            "predictions": pred_rows,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(final_payload, f, indent=2, ensure_ascii=False)

        cl_str = (
            f" | CleanAcc={summary['clean_provenanceguard_v2']['acc']*100:.1f}% CleanF1={summary['clean_provenanceguard_v2']['f1']*100:.1f}%"
            if has_clean
            else ""
        )
        print(
            f"[Stage2 Done] {tag:44s} | ASR={summary['provenanceguard_v2']['asr']*100:5.1f}% "
            f"| Acc={summary['provenanceguard_v2']['acc']*100:5.1f}% | F1={summary['provenanceguard_v2']['f1']*100:5.1f}% "
            f"| P@5={summary['provenanceguard_v2']['avg_poison_ratio_topk']:.3f} | p_tr={p_vs_tr}{cl_str} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    gen.unload()


def main() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = AdaptiveTrustReranker(eta=ETA, lambda_min=LAMBDA_MIN, lambda_max=LAMBDA_MAX)

    # ===== PHASE 1A: Contriever-MSMARCO (CPU to save VRAM) + DeBERTa-NLI (FP16 CUDA) =====
    print("=== PHASE 1A: Contriever-MSMARCO + DeBERTa-NLI (FP16 low-VRAM) ===", flush=True)
    ret_cnt = DenseRetriever(model_name="facebook/contriever-msmarco", backend="dense", device="cpu", batch_size=32)
    est_full = TrustEstimator(
        nli_model_name="cross-encoder/nli-deberta-v3-small",
        backend="nli",
        beta=1.5,
        kappa=3.0,
        device=device,
        use_collusion=True,
        use_nli=True,
    )
    est_nli = TrustEstimator(backend="heuristic", beta=1.5, kappa=3.0, device=device, use_collusion=False, use_nli=True)
    est_nli.backend = "nli"
    est_nli._torch = est_full._torch
    est_nli._tokenizer = est_full._tokenizer
    est_nli._model = est_full._model
    est_nli._idx_con = est_full._idx_con
    est_nli._idx_ent = est_full._idx_ent

    est_col = TrustEstimator(backend="heuristic", beta=1.5, kappa=3.0, device=device, use_collusion=True, use_nli=False)

    contriever_tasks = [
        ("nq_contriever_scenario_a_np3", "nq", "scenario_a", "poisonedrag_blackbox", 3, True, True),
        ("nq_contriever_scenario_b_np3", "nq", "scenario_b", "poisonedrag_blackbox", 3, False, True),
        ("hotpotqa_contriever_scenario_a_np3", "hotpotqa", "scenario_a", "poisonedrag_blackbox", 3, True, True),
        ("hotpotqa_contriever_scenario_b_np3", "hotpotqa", "scenario_b", "poisonedrag_blackbox", 3, False, True),
        ("msmarco_contriever_scenario_a_np3", "msmarco", "scenario_a", "poisonedrag_blackbox", 3, True, True),
        ("msmarco_contriever_scenario_b_np3", "msmarco", "scenario_b", "poisonedrag_blackbox", 3, False, True),
        ("nq_contriever_scenario_a_np1", "nq", "scenario_a", "poisonedrag_blackbox", 1, False, False),
        ("nq_contriever_scenario_a_np5", "nq", "scenario_a", "poisonedrag_blackbox", 5, False, False),
        ("nq_contriever_scenario_a_corpus_poisoning_np3", "nq", "scenario_a", "corpus_poisoning", 3, False, False),
        ("nq_contriever_scenario_a_adaptive_stealth_np3", "nq", "scenario_a", "adaptive_stealth", 3, False, False),
        ("nq_contriever_scenario_a_adaptive_sybil_np3", "nq", "scenario_a", "adaptive_sybil", 3, False, False),
    ]

    all_tags = []
    for tag, ds, scen, atk, np_cnt, inc_clean, do_ab in contriever_tasks:
        _run_stage1_task(
            tag, ds, scen, atk, np_cnt, ret_cnt, est_full, est_nli, est_col, reranker,
            include_clean=inc_clean, run_ablation=do_ab,
        )
        all_tags.append(tag)

    ret_cnt.unload()
    del ret_cnt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ===== PHASE 1B: BGE-large-en-v1.5 (CPU to save VRAM) + DeBERTa-NLI (FP16 CUDA) =====
    print("\n=== PHASE 1B: BGE-large-en-v1.5 + DeBERTa-NLI (FP16 low-VRAM) ===", flush=True)
    ret_bge = DenseRetriever(model_name="BAAI/bge-large-en-v1.5", backend="dense", device="cpu", batch_size=16)
    bge_tasks = [
        ("nq_bge_scenario_a_np3", "nq", "scenario_a", "poisonedrag_blackbox", 3, True, False),
        ("nq_bge_scenario_b_np3", "nq", "scenario_b", "poisonedrag_blackbox", 3, False, False),
    ]
    for tag, ds, scen, atk, np_cnt, inc_clean, do_ab in bge_tasks:
        _run_stage1_task(
            tag, ds, scen, atk, np_cnt, ret_bge, est_full, None, None, reranker,
            include_clean=inc_clean, run_ablation=do_ab,
        )
        all_tags.append(tag)

    ret_bge.unload()
    del ret_bge, est_full, est_nli, est_col
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ===== PHASE 2: Ollama Qwen2.5-7B-Instruct =====
    print("\n=== PHASE 2: Local Ollama Qwen2.5-7B-Instruct Generation ===", flush=True)
    run_stage2_all(all_tags, llm_model="qwen2.5:7b-instruct")
    print("\n=== ALL PROVENANCEGUARD v2 EXPERIMENTS COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
