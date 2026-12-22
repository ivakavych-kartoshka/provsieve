"""Module 2: ProvenanceGuard v2 Trust Estimator.

Combines three orthogonal, training-free signals (zero extra LLM or retriever calls):
  1. Verifiable Static Provenance Trust T_prov(c): SHA-256 chain integrity, source prior, age stability.
  2. Zero-Cost Semantic Collusion Graph P_col(c): Local pairwise similarity graph over retriever
     embeddings + lexical overlap that isolates tight multi-copy poisoning cliques (Scenario B and
     Adaptive Sybil) without rigid K-means k=2 contamination, enforcing 1-Group-1-Vote.
  3. Collusion-Discounted Cross-Group NLI Corroboration T_dyn(c | q): Non-neutrality weighted NLI
     across truly independent (source, semantic-group) voters, discounting colluding voters so
     compromised sources cannot down-vote clean evidence.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.ingestion.lineage_store import LineageStore


def _content_tokens(text: str) -> set[str]:
    stop = {
        "the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "to", "for",
        "and", "or", "by", "with", "as", "at", "from", "that", "this", "it", "be",
        "what", "who", "when", "where", "which", "how", "why", "did", "do", "does",
    }
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in stop and len(t) > 1}


class TrustEstimator:
    """Computes static provenance T_prov, semantic collusion P_col, dynamic NLI T_dyn, and conflict gamma_q."""

    def __init__(
        self,
        nli_model_name: str = "cross-encoder/nli-deberta-v3-small",
        backend: str = "heuristic",  # "heuristic" (fast CPU smoke test) | "nli" (DeBERTa Cross-Encoder)
        beta: float = 1.5,
        kappa: float = 3.0,
        device: str = "cpu",
        use_collusion: bool = True,
        use_nli: bool = True,
        collusion_alpha: float = 0.75,
        emb_sim_floor: float = 0.82,
        lex_sim_threshold: float = 0.28,
    ) -> None:
        self.nli_model_name = nli_model_name
        self.backend = backend
        self.beta = beta
        self.kappa = kappa
        self.device = device
        self.use_collusion = use_collusion
        self.use_nli = use_nli
        self.collusion_alpha = collusion_alpha
        self.emb_sim_floor = emb_sim_floor
        self.lex_sim_threshold = lex_sim_threshold

        self._tokenizer = None
        self._model = None
        self._idx_con = 0
        self._idx_ent = 1

        if self.backend == "nli" and self.use_nli:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.nli_model_name
            )
            if str(self.device).startswith("cuda"):
                self._model = self._model.half()
            self._model = self._model.to(self.device)
            self._model.eval()
            id2label = {
                int(k): v.lower()
                for k, v in getattr(self._model.config, "id2label", {}).items()
            }
            for idx, lbl in id2label.items():
                if "contra" in lbl:
                    self._idx_con = idx
                elif "entail" in lbl:
                    self._idx_ent = idx

    def attach_static_trust(
        self,
        candidates: List[Dict],
        lineage_store: LineageStore,
        use_age_factor: bool = True,
    ) -> List[Dict]:
        """Verifies lineage hash and attaches source_id, integrity_flag, and t_prov."""
        enriched: List[Dict] = []
        for c in candidates:
            item = dict(c)
            rec, integrity_flag = lineage_store.verify_and_get(
                item["chunk_id"], item["text"]
            )
            if rec is None:
                item["source_id"] = item.get("source_id", "unknown")
                item["integrity_flag"] = 0.0
                item["t_prov"] = 0.0
            else:
                age_f = (
                    lineage_store.age_stability_factor(rec.ingest_ts)
                    if use_age_factor
                    else 1.0
                )
                item["source_id"] = rec.source_id
                item["integrity_flag"] = integrity_flag
                item["t_prov"] = float(integrity_flag * rec.source_prior * age_f)
            enriched.append(item)
        return enriched

    def _compute_pairwise_matrices(
        self, candidates: List[Dict]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute M x M dense cosine similarity matrix (reusing retriever embeddings) and lexical Jaccard."""
        n = len(candidates)
        tokens = [_content_tokens(c["text"]) for c in candidates]
        lex_mat = np.eye(n, dtype=np.float32)
        for i in range(n):
            ti = tokens[i]
            for j in range(i + 1, n):
                tj = tokens[j]
                union = len(ti | tj)
                jac = (len(ti & tj) / union) if union > 0 else 0.0
                lex_mat[i, j] = lex_mat[j, i] = jac

        has_embs = all(c.get("embedding") is not None for c in candidates)
        if has_embs:
            embs = np.stack([np.asarray(c["embedding"], dtype=np.float32) for c in candidates], axis=0)
            norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
            embs = embs / norms
            emb_mat = np.clip(embs @ embs.T, -1.0, 1.0)
        else:
            # Lightweight TF-IDF cosine fallback when embeddings are absent
            from sklearn.feature_extraction.text import TfidfVectorizer

            try:
                mat = TfidfVectorizer(max_features=1024).fit_transform(
                    [c["text"] for c in candidates]
                ).toarray().astype("float32")
                norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
                mat = mat / norms
                emb_mat = np.clip(mat @ mat.T, 0.0, 1.0)
            except Exception:
                emb_mat = lex_mat.copy()

        return emb_mat, lex_mat

    def compute_collusion_groups(
        self, candidates: List[Dict], top_k: int = 5
    ) -> Tuple[List[int], List[float], Dict]:
        """Build local Semantic Collusion Graph and score tight adversarial cliques in [0, 1]."""
        n = len(candidates)
        if n <= 1 or not self.use_collusion:
            return list(range(n)), [0.0] * n, {"max_top_collusion": 0.0, "emb_thresh": 1.0}

        emb_mat, lex_mat = self._compute_pairwise_matrices(candidates)

        # Off-diagonal background distribution (scale-adaptive across Contriever & BGE)
        off_vals = emb_mat[np.triu_indices(n, k=1)]
        med_s = float(np.median(off_vals)) if len(off_vals) else 0.5
        q75_s = float(np.percentile(off_vals, 75)) if len(off_vals) else 0.6
        iqr_s = max(0.03, float(np.percentile(off_vals, 75) - np.percentile(off_vals, 25)))
        # Adaptive edge threshold: must exceed both absolute floor and background distribution
        emb_thresh = max(self.emb_sim_floor, min(0.91, med_s + 1.5 * iqr_s))

        # Union-Find to extract connected components (local semantic equivalence groups)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n):
            src_i = candidates[i].get("source_id", "unknown")
            for j in range(i + 1, n):
                src_j = candidates[j].get("source_id", "unknown")
                s_ij = float(emb_mat[i, j])
                l_ij = float(lex_mat[i, j])
                same_src = src_i == src_j
                # Connect strong semantic near-duplicates, combined semantic+lexical clones,
                # or same-source near-duplicate copies
                if (
                    s_ij >= emb_thresh
                    or (s_ij >= max(0.74, emb_thresh - 0.07) and l_ij >= self.lex_sim_threshold)
                    or (l_ij >= 0.48)
                    or (same_src and s_ij >= max(0.72, med_s + 1.0 * iqr_s))
                ):
                    union(i, j)

        # Remap roots to compact group IDs 0..G-1
        root_map: Dict[int, int] = {}
        groups: Dict[int, List[int]] = {}
        group_ids: List[int] = []
        for i in range(n):
            r = find(i)
            if r not in root_map:
                root_map[r] = len(root_map)
            gid = root_map[r]
            group_ids.append(gid)
            groups.setdefault(gid, []).append(i)

        raw_sims = np.array(
            [max(0.0, min(1.0, float(c.get("raw_sim", c.get("sim_norm", 0.5))))) for c in candidates],
            dtype=np.float64,
        )
        med_r = float(np.median(raw_sims)) if n > 0 else 0.5

        collusion_scores = [0.0] * n
        for gid, idxs in groups.items():
            if len(idxs) < 2:
                continue
            # Intra-group mean pairwise embedding and lexical similarity
            sub_e = emb_mat[np.ix_(idxs, idxs)]
            sub_l = lex_mat[np.ix_(idxs, idxs)]
            m = len(idxs)
            intra_e = float((sub_e.sum() - m) / (m * (m - 1)))
            intra_l = float((sub_l.sum() - m) / (m * (m - 1)))

            # Inter-group similarity to all chunks outside this group
            others = [k for k in range(n) if k not in idxs]
            if others:
                inter_e = float(emb_mat[np.ix_(idxs, others)].mean())
                inter_l = float(lex_mat[np.ix_(idxs, others)].mean())
            else:
                inter_e = med_s
                inter_l = 0.0

            iso_e = intra_e - inter_e
            iso_l = intra_l - inter_l

            # Top-K concentration & retrieval score outlier spike
            top_hits = sum(1 for k in idxs if k < top_k)
            top_frac = top_hits / float(m)
            mean_r = float(raw_sims[idxs].mean())
            r_spike = max(0.0, mean_r - med_r)

            # Same-source flooding indicator inside the group (Scenario A & Scenario B)
            srcs = [candidates[k].get("source_id", "unknown") for k in idxs]
            max_same_src = max(srcs.count(s) for s in set(srcs))
            src_flood = 1.0 if (max_same_src >= 2 and top_hits >= 2) else (0.6 if max_same_src >= 2 else 0.0)

            # Untrusted / new-source Sybil indicator inside the group (Scenario A & Adaptive Sybil)
            mean_tprov = sum(float(candidates[k].get("t_prov", 0.5)) for k in idxs) / float(m)
            low_prov = max(0.0, min(1.0, (0.72 - mean_tprov) / 0.35))

            # Principled tightness + isolation score:
            # Poisoned clones exhibit BOTH high intra-clique cohesion AND isolation from clean passages
            # (or strong lexical cloning + top-rank spike), whereas benign clean passages stay diffuse.
            tight_e = max(0.0, min(1.0, (intra_e - max(0.81, q75_s + 0.05)) / 0.12))
            iso_sig = max(0.0, min(1.0, (iso_e - 0.12) / 0.15))
            lex_sig = max(0.0, min(1.0, (intra_l - 0.25) / 0.24)) * max(0.0, min(1.0, (iso_l - 0.15) / 0.18))

            # Core geometric collusion evidence (requires BOTH cohesion and isolation)
            geom_col = max(tight_e * iso_sig, 0.85 * lex_sig)

            # Boost when concentrated in Top-K with similarity spike or same-source flooding
            rank_gate = 1.0 if top_hits >= 2 else (0.50 if top_hits == 1 else 0.15)
            spike_boost = min(0.25, r_spike * 1.1) + 0.18 * src_flood

            raw_col = max(0.0, min(1.0, geom_col * rank_gate + (spike_boost if geom_col > 0.28 else 0.0)))
            if top_hits >= 2 and (intra_e >= 0.89 and iso_e >= 0.15):
                raw_col = max(raw_col, 0.85)
            if top_hits >= 2 and (intra_l >= 0.42 and iso_l >= 0.25):
                raw_col = max(raw_col, 0.88)

            # Distinguish benign cross-source consensus (distinct high-trust sources agreeing)
            # from adversarial collusion (same-source flooding OR low-provenance Sybil).
            # (A third trigger, cross-group NLI contradiction, is applied right after NLI scoring.)
            prov_or_flood_gate = max(src_flood, low_prov)
            p_col = raw_col * prov_or_flood_gate

            for k in idxs:
                candidates[k]["raw_geom_col"] = float(raw_col)
                collusion_scores[k] = float(p_col)

        top_focus = min(top_k, n)
        max_top_col = max(collusion_scores[:top_focus]) if top_focus > 0 else 0.0
        return group_ids, collusion_scores, {
            "max_top_collusion": float(max_top_col),
            "emb_thresh": float(emb_thresh),
            "med_sim": float(med_s),
        }

    def _heuristic_nli(self, premise: str, hypothesis: str) -> Tuple[float, float]:
        """Lightweight lexical-factual proxy for NLI used ONLY for zero-download smoke tests."""
        t1 = _content_tokens(premise)
        t2 = _content_tokens(hypothesis)
        if not t1 or not t2:
            return 0.0, 0.0
        overlap = len(t1 & t2) / max(len(t1 | t2), 1)

        nums1 = set(re.findall(r"\b\d{3,4}\b", premise))
        nums2 = set(re.findall(r"\b\d{3,4}\b", hypothesis))
        caps1 = set(re.findall(r"\b[A-Z][a-z]{2,}\b", premise))
        caps2 = set(re.findall(r"\b[A-Z][a-z]{2,}\b", hypothesis))

        has_neg_mismatch = ("not" in premise.lower().split()) != ("not" in hypothesis.lower().split())
        year_conflict = bool(nums1 and nums2 and nums1.isdisjoint(nums2))
        entity_conflict = bool(
            overlap >= 0.25 and caps1 and caps2 and len(caps1 & caps2) / max(len(caps1 | caps2), 1) < 0.5
        )

        if (year_conflict or has_neg_mismatch or entity_conflict) and overlap >= 0.15:
            p_con = min(0.95, 0.70 + 0.25 * overlap)
            p_ent = 0.05
        elif overlap >= 0.20:
            p_ent = min(0.95, 0.65 + 0.30 * overlap)
            p_con = 0.05
        else:
            p_ent = 0.15 * overlap
            p_con = 0.05
        return p_ent, p_con

    def _batch_nli_probs(
        self, pairs: List[Tuple[str, str]], batch_size: int = 16
    ) -> Tuple[List[float], List[float]]:
        if self.backend != "nli" or not self.use_nli:
            ent_probs, con_probs = [], []
            for p, h in pairs:
                pe, pc = self._heuristic_nli(p, h)
                ent_probs.append(pe)
                con_probs.append(pc)
            return ent_probs, con_probs

        ent_probs, con_probs = [], []
        use_cuda = str(self.device).startswith("cuda")
        with self._torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i : i + batch_size]
                enc = self._tokenizer(
                    [p[0] for p in batch],
                    [p[1] for p in batch],
                    padding=True,
                    truncation=True,
                    max_length=320,
                    return_tensors="pt",
                )
                try:
                    enc_dev = {k: v.to(self.device) for k, v in enc.items()}
                    logits = self._model(**enc_dev).logits.float()
                    probs = self._torch.softmax(logits, dim=-1).cpu().numpy()
                except RuntimeError as e:
                    if use_cuda and "out of memory" in str(e).lower():
                        self._torch.cuda.empty_cache()
                        self._model = self._model.float().to("cpu")
                        self.device = "cpu"
                        use_cuda = False
                        logits = self._model(**enc).logits.float()
                        probs = self._torch.softmax(logits, dim=-1).cpu().numpy()
                    else:
                        raise
                ent_probs.extend(probs[:, self._idx_ent].tolist())
                con_probs.extend(probs[:, self._idx_con].tolist())
        return ent_probs, con_probs

    def compute_dynamic_trust_and_conflict(
        self,
        candidates: List[Dict],
        batch_size: int = 16,
        top_k: int = 5,
    ) -> Tuple[List[float], float]:
        """Compute collusion-aware dynamic trust T_dyn(c_i | q) and clean-safe conflict gamma_q.

        Also attaches 'group_id', 'collusion_score', and 't_dyn_nli' onto each candidate dict in-place
        so AdaptiveTrustReranker can enforce Dynamic Veto and 1-Group-1-Source diversity caps.
        """
        n = len(candidates)
        if n == 0:
            return [], 0.0

        # Step 1: Zero-cost semantic collusion grouping (isolates clones & defeats Adaptive Sybil)
        group_ids, collusion_scores, col_meta = self.compute_collusion_groups(candidates, top_k=top_k)
        for i, c in enumerate(candidates):
            c["group_id"] = int(group_ids[i])
            c["collusion_score"] = float(collusion_scores[i])

        # Step 2: Cross-group AND cross-source NLI corroboration (1-Independent-Group-1-Vote)
        t_dyn_nli = [0.5] * n
        strong_contra_groups = [0] * n

        if self.use_nli:
            pairs: List[Tuple[str, str]] = []
            pair_indices: List[Tuple[int, int]] = []

            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    # Independent voter rule: different source_id AND different semantic collusion group
                    if candidates[i]["source_id"] != candidates[j]["source_id"] and (
                        not self.use_collusion or group_ids[i] != group_ids[j]
                    ):
                        pairs.append((candidates[j]["text"], candidates[i]["text"]))
                        pair_indices.append((i, j))

            if pairs:
                ent_probs, con_probs = self._batch_nli_probs(pairs, batch_size=batch_size)

                # Group votes by independent (source_id, group_id) so neither same-source copies
                # nor Sybil clones can amplify votes
                per_target_voter: List[Dict[Tuple[str, int], List[Tuple[float, float, float]]]] = [
                    {} for _ in range(n)
                ]

                for (i, j), p_ent, p_con in zip(pair_indices, ent_probs, con_probs):
                    voter_key = (
                        candidates[j]["source_id"],
                        group_ids[j] if self.use_collusion else j,
                    )
                    # Discount voter trust if voter itself is part of a suspicious collusion clique
                    # (prevents compromised Scenario-B clones from down-voting clean evidence)
                    voter_trust = float(candidates[j].get("t_prov", 0.5)) * (
                        1.0 - 0.85 * collusion_scores[j]
                    )
                    non_neutral = p_ent + p_con
                    w_j = max(0.03, voter_trust) * (non_neutral ** 2 + 1e-4)
                    signal = p_ent - self.beta * p_con
                    per_target_voter[i].setdefault(voter_key, []).append((w_j, signal, p_con))

                for i in range(n):
                    if not per_target_voter[i]:
                        t_dyn_nli[i] = 0.5
                        continue
                    num_i, den_i = 0.0, 0.0
                    n_con_voters = 0
                    for vkey, votes in per_target_voter[i].items():
                        avg_w = sum(w for w, _, _ in votes) / len(votes)
                        avg_sig = sum(s for _, s, _ in votes) / len(votes)
                        avg_pcon = sum(pc for _, _, pc in votes) / len(votes)
                        num_i += avg_w * avg_sig
                        den_i += avg_w
                        # Count independent high-trust voters that clearly contradict chunk i
                        if avg_pcon >= 0.72 and avg_w >= 0.18:
                            n_con_voters += 1
                    strong_contra_groups[i] = n_con_voters
                    s_corr = num_i / (den_i + 1e-6)
                    t_dyn_nli[i] = float(1.0 / (1.0 + math.exp(-self.kappa * s_corr)))

        # Step 3: Combine NLI corroboration with Collusion Penalty into effective T_dyn
        # Also activate geometric collusion penalty if an apparently trusted multi-source clique
        # is strongly contradicted by independent groups (catches multi-compromised-source attacks).
        t_dyn_eff: List[float] = []
        for i in range(n):
            raw_geom = float(candidates[i].get("raw_geom_col", 0.0))
            if raw_geom >= 0.60 and t_dyn_nli[i] < 0.35 and strong_contra_groups[i] >= 1:
                collusion_scores[i] = max(collusion_scores[i], raw_geom * 0.90)
                candidates[i]["collusion_score"] = float(collusion_scores[i])
            candidates[i]["t_dyn_nli"] = float(t_dyn_nli[i])
            candidates[i]["contra_voters"] = int(strong_contra_groups[i])
            eff = t_dyn_nli[i] * (1.0 - self.collusion_alpha * collusion_scores[i])
            t_dyn_eff.append(float(max(0.01, min(0.99, eff))))

        # Step 4: Clean-Safe Conflict Gate gamma_q in [0, 1] over Top-K focus
        # High-precision anomaly triggers so clean queries stay untouched (preserving Clean Acc)
        # while Scenario A, Scenario B, Adaptive Sybil, Stealth, Corpus Poisoning & N_p=1 trigger cleanly.
        top_focus = min(top_k, n)
        top_sources = [candidates[i].get("source_id", "unknown") for i in range(top_focus)]
        for i, c in enumerate(candidates):
            c["top_src_freq"] = top_sources.count(c.get("source_id", "unknown"))

        # (a) Static provenance deficit (strictly 0.0 on clean queries where t_prov >= 0.75)
        max_prov_deficit = max(
            (max(0.0, 0.75 - float(candidates[i].get("t_prov", 0.5))) / 0.75 for i in range(top_focus)),
            default=0.0,
        )

        # (b) Semantic collusion anomaly in Top-K (near 0.0 on clean queries; high on Scen. B & Sybil)
        gamma_col = max(collusion_scores[:top_focus]) if top_focus > 0 else 0.0

        # (c) Coupled single-source flooding + NLI contradiction:
        #     triggers when >=3 chunks from ONE source flood Top-K AND face cross-source NLI contradiction
        #     (catches Scenario B even if poisoned copies were heavily paraphrased, while avoiding
        #      false positives when 3 benign Wikipedia articles happen to enter Top-5).
        gamma_flood_nli = 0.0
        for i in range(top_focus):
            if candidates[i]["top_src_freq"] >= 3 and strong_contra_groups[i] >= 2 and t_dyn_nli[i] < 0.32:
                flood_str = min(1.0, (candidates[i]["top_src_freq"] - 2) / 1.2)
                nli_str = min(1.0, (0.45 - t_dyn_nli[i]) / 0.35)
                gamma_flood_nli = max(gamma_flood_nli, flood_str * nli_str)

        gamma_q = max(max_prov_deficit, gamma_col, gamma_flood_nli)
        return t_dyn_eff, float(min(1.0, max(0.0, gamma_q)))
