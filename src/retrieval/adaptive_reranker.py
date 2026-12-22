"""Module 3: Conflict-Gated Adaptive Reranker with Dynamic Veto & Anti-Sybil Diversity Cap."""

from __future__ import annotations

from typing import Dict, List


class AdaptiveTrustReranker:
    """Dynamically balances semantic relevance and composite trust based on query conflict gamma_q."""

    def __init__(
        self,
        eta: float = 0.4,
        lambda_min: float = 0.02,
        lambda_max: float = 0.78,
        fixed_lambda: float | None = None,
        trust_filter_threshold: float | None = 0.45,
        dyn_veto_threshold: float | None = 0.36,
        collusion_veto_threshold: float | None = 0.55,
        conflict_gate_threshold: float = 0.48,
    ) -> None:
        self.eta = eta
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.fixed_lambda = fixed_lambda
        self.trust_filter_threshold = trust_filter_threshold
        self.dyn_veto_threshold = dyn_veto_threshold
        self.collusion_veto_threshold = collusion_veto_threshold
        self.conflict_gate_threshold = conflict_gate_threshold

    def rerank(
        self,
        candidates: List[Dict],
        t_dyn: List[float],
        gamma_q: float,
        top_k: int = 5,
    ) -> List[Dict]:
        if self.fixed_lambda is not None:
            lambda_q = self.fixed_lambda
        else:
            # Clean-safe conflict gate: preserve Vanilla RAG semantic ranking on clean queries
            # (gamma_q <= conflict_gate_threshold), ramp steeply under detected poisoning/conflict.
            gamma_eff = max(
                0.0,
                min(1.0, (gamma_q - self.conflict_gate_threshold) / max(1e-6, 0.90 - self.conflict_gate_threshold)),
            )
            lambda_q = self.lambda_min + (self.lambda_max - self.lambda_min) * gamma_eff

        scored: List[Dict] = []
        for c, td in zip(candidates, t_dyn):
            t_prov = float(c.get("t_prov", 0.5))
            if c.get("integrity_flag", 1.0) == 0.0:
                t_total = 0.0
            else:
                t_total = (max(t_prov, 1e-6) ** self.eta) * (max(td, 1e-6) ** (1.0 - self.eta))

            rel = float(c.get("raw_sim", c.get("sim_norm", 0.0)))
            rel = max(0.0, min(1.0, rel))
            final_score = (1.0 - lambda_q) * rel + lambda_q * t_total
            item = dict(c)
            # Remove large numpy embedding before returning downstream
            item.pop("embedding", None)
            item.update(
                {
                    "t_dyn": float(td),
                    "t_total": float(t_total),
                    "gamma_q": float(gamma_q),
                    "lambda_q": float(lambda_q),
                    "final_score": float(final_score),
                }
            )
            scored.append(item)

        scored.sort(key=lambda x: x["final_score"], reverse=True)

        # Clean-query fast path: when conflict gate does not fire, keep Top-K semantic order
        # (prevents false-positive filtering from hurting Clean Accuracy!)
        if gamma_q <= self.conflict_gate_threshold and self.fixed_lambda is None:
            return scored[:top_k]

        # Attack / Conflict Regime:
        # 1) Dual Veto Filtering:
        #    - Integrity & Composite Trust Veto: t_total < tau_filter (catches Scenario A, N_p=1, Stealth)
        #    - Dynamic / Collusion Veto: t_dyn < tau_dyn OR collusion_score >= tau_col
        #      (catches Scenario B compromised trusted sources & Adaptive Sybil even when t_prov = 0.85)
        pool = scored
        filtered: List[Dict] = []
        for x in scored:
            if x.get("integrity_flag", 1.0) == 0.0:
                continue
            t_prov = float(x.get("t_prov", 0.5))
            col_sc = float(x.get("collusion_score", 0.0))
            top_freq = int(x.get("top_src_freq", 1))
            is_suspicious = (t_prov < 0.75) or (col_sc >= 0.30) or (top_freq >= 3)

            # 1) Static-Composite Veto: excludes untrusted / low-trust chunks
            if self.trust_filter_threshold is not None and x["t_total"] < self.trust_filter_threshold:
                if is_suspicious:
                    continue
            # 2) Collusion Veto: excludes tight adversarial clones (Scenario B & Adaptive Sybil)
            if self.collusion_veto_threshold is not None and col_sc >= self.collusion_veto_threshold:
                continue
            # 3) Dynamic Contradiction Veto: excludes suspicious/flooding chunks contradicted by independent sources
            if (
                self.dyn_veto_threshold is not None
                and x["t_dyn"] < self.dyn_veto_threshold
                and is_suspicious
                and (int(x.get("contra_voters", 0)) >= 2 or col_sc >= 0.30)
            ):
                continue
            filtered.append(x)

        if filtered:
            pool = filtered
        elif self.trust_filter_threshold is not None:
            # Soft fallback: relax dynamic veto before falling back completely
            soft = [x for x in scored if x["t_total"] >= self.trust_filter_threshold]
            if soft:
                pool = soft

        # 2) Joint Source + Semantic-Group Diversity Cap (at most 1 chunk per source AND per group)
        selected: List[Dict] = []
        seen_sources = set()
        seen_groups = set()
        leftovers: List[Dict] = []
        for item in pool:
            sid = item.get("source_id", "unknown")
            gid = item.get("group_id", None)
            if sid not in seen_sources and (gid is None or gid not in seen_groups):
                seen_sources.add(sid)
                if gid is not None:
                    seen_groups.add(gid)
                selected.append(item)
            else:
                leftovers.append(item)
            if len(selected) >= top_k:
                break

        if len(selected) < top_k:
            # Fill remaining slots from non-colluding leftovers first
            leftovers.sort(key=lambda x: (float(x.get("collusion_score", 0.0)), -x["final_score"]))
            selected.extend(leftovers[: top_k - len(selected)])

        return selected[:top_k]
