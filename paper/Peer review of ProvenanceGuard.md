# Peer review of ProvenanceGuard

Dec 22, 2026

**Recommendation: Reject (42/100).** The headline results depend on an experimental setup that tells attack and clean passages apart by construction. Several claims also contradict the manuscript’s own tables and figures.

**Inspected:** all 15 pages (Abstract to References), Tables 1–4, Equations 1–9, Algorithm 1, and Figures 1–5 (figure pages viewed as images). No code, data, logs or supplement were provided, and no target venue was named. No experiment was re-run. Literature checks were targeted web searches, not a systematic review.

## Part A. Executive review

| Item | Assessment |
| --- | --- |
| Title | ProvenanceGuard: Trust-Aware Data Lineage and Conflict-Gated Retrieval for Poisoning-Resilient RAG |
| Domain | NLP and AI security: defense against RAG corpus poisoning |
| Objective | Filter poisoned passages at retrieval time without fine-tuning or extra LLM calls |
| Main contribution | A heuristic pipeline: source priors and hashes, a similarity graph over candidates, NLI corroboration, gated veto |
| Overall impression | A plausible engineering combination, evaluated too favorably to support its claims |
| Most convincing aspect | Scenario B, clean-query and ablation results are reported, including some unfavorable ones |
| Most serious weakness | Source trust and ingestion age are assigned by the experimenters and separate poison from clean text |
| Preliminary decision | Reject; resubmit after new experiments |

**Central claim.** Combining lineage, local collusion detection and NLI corroboration cuts attack success rate (ASR) from 84% to 5% (untrusted source) and 12.3% (compromised source). The evidence is 100 targeted queries on each of three small candidate pools.

Labels used below: **\[Error\]** confirmed from the manuscript or a checked source; **\[Concern\]** methodological weakness; **\[Missing\]** insufficient information.

## Part B. Section-by-section review

### B1–B3. Title, abstract, introduction

| Location | Problem | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| Title: “Data Lineage” | \[Concern\] The method stores one hash and metadata row per chunk. No lineage graph or transformation chain is used or tested. | Moderate | Title promises more than is evaluated | Say “chunk integrity and source priors”, or evaluate multi-step lineage |
| Abstract: “p ≤ 1.2 × 10⁻⁴ across all settings” | \[Error\] §6.2 reports p = 9.1 × 10⁻⁴ (Llama-3) and 4.7 × 10⁻⁴ (Mistral) against TrustRAG | Major | A headline statistic is false | State the true maximum over all reported tests |
| Abstract; §1: “73–98%” | \[Concern\] Own Table 3 shows 55% at Np = 1. The [PoisonedRAG abstract](https://www.usenix.org/conference/usenixsecurity25/presentation/zou-poisonedrag) reports 90% with five texts; 73% is \[UNVERIFIED\]. | Moderate | Motivation looks inflated or misattributed | Cite the exact table and conditions |
| Abstract: “verifiable”, “source traceability” | \[Missing\] No tampering or traceability experiment | Major | Claims have no evidence | Test them or remove them |
| Abstract: length and density | \[Concern\] About 300 words, mostly numbers. LNCS templates usually ask for 150–250. | Minor | Main message is hard to find | Keep problem, method, two results, one limitation |
| §1, limitation 1: TrustRAG “cannot detect” Np = 1 | \[Error\] [TrustRAG](https://arxiv.org/pdf/2501.00879v3) has a second, LLM self-assessment stage and reports single-injection results | Critical | The research gap is built on half of the baseline | Describe both stages accurately |
| §1, contributions, last bullet | \[Error\] “Beats TrustRAG and all other baselines across both” scenarios: several baselines are missing from Scenario B and MS MARCO | Major | Claim exceeds the runs | Run them or narrow the claim |
| §1: no research questions | \[Concern\] Objectives are a list of components | Moderate | Experiments are not tied to hypotheses | State 2–3 testable questions |

### B4. Related work

| Location | Problem | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| §2, defenses | \[Error\] Omits [RA-RAG](https://aclanthology.org/2025.emnlp-main.1738/) (source reliability, EMNLP 2025) | Major | Novelty of source trust is overstated | Cite, contrast and ideally compare |
| §2, defenses | \[Error\] Omits [ReliabilityRAG](https://arxiv.org/abs/2509.23519) (NLI contradiction graph plus reliability priors, NeurIPS 2025) | Critical | Closest competitor is absent | Add as a baseline |
| §2, defenses | \[Error\] Omits retrieval or post-retrieval filters such as [RAGDefender](https://arxiv.org/abs/2511.01268v1) and [RAGPart/RAGMask](https://arxiv.org/abs/2512.24268) | Major | Comparison set is dated | Cite and compare at least one |
| §2, TrustRAG paragraph | \[Concern\] “Frequently merges clean passages” has no citation and no cluster analysis | Major | Failure mechanism is asserted | Report cluster composition per dataset |
| §2, overall | \[Concern\] About one page; lists methods without positioning | Moderate | Gap is not established | Add a comparison of signals used by each defense |

### B5. Methodology

| Location | Problem | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| §3, threat model | \[Missing\] Attacker knowledge and access to the lineage store, hashes and timestamps are undefined | Critical | Security claim cannot be assessed | State trust assumptions and attacker capabilities |
| §4.1, τ₀(s) | \[Missing\] No method for assigning source priors in practice | Critical | The strongest signal is hand-set | Give an estimation procedure and test wrong priors |
| §4.1, ι(c) | \[Concern\] A hash detects later edits, not poison ingested through the pipeline | Major | Integrity does nothing against the stated attack | Limit the claim; test post-ingestion tampering |
| §4.1, φ\_age | \[Error\] h is called a half-life, but 1 − e^(−Δt/h) makes it a time constant | Moderate | Formula and text disagree | Use 2^(−Δt/h) or rename h |
| §4.2, Eq. 3 | \[Missing\] P\_geom, ψ\_flood and T̄\_prov are never defined | Critical | Core score cannot be reimplemented | Give full formulas |
| §4.2–4.4, constants | \[Missing\] Dozens of thresholds (0.82, 0.91, 0.28, 0.48, 0.72, 0.35, 0.42, 0.45, 0.55, 0.36, 0.32…) with no selection procedure | Critical | Likely tuned on test queries | Tune on a disjoint set, freeze, report sensitivity |
| §4.4, γ\_q | \[Missing\] The value of γ\_flood-nli and the “Top-K focus set” before reranking are undefined | Major | Gate is not reproducible | Define both |
| §4.4 and Algorithm 1 | \[Concern\] “Dynamic veto”, suspicious-chunk rules and collusion override stack several ad hoc conditions | Major | Effects cannot be attributed | Simplify and ablate each rule |

### B6. Dataset

| Location | Problem | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| §5: “Top-30 BEIR Contriever candidate documents” | \[Concern\] About 3,000 documents per dataset, not the full corpora of millions | Critical | Retrieval difficulty and similarity statistics are unrealistic | Index the full corpora |
| §5: cross-retriever pool | \[Concern\] BGE is tested on candidates pre-selected by Contriever | Major | Cross-retriever result is not independent | Re-retrieve from the full corpus with BGE |
| §5: 6-source pool | \[Concern\] Synthetic sources: trust 0.80–0.94, age 30–120 days; assignment rule unstated | Critical | Poison is separable by metadata | Use real provenance or overlapping distributions |
| §5: queries | \[Concern\] Only the 100 targeted queries per dataset; no development split | Critical | No held-out test | Add a development set and more queries |

### B7. Experimental setup

| Location | Problem | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| §5, TrustRAG baseline | \[Error\] Described and analyzed as K-means filtering only; the published method has two stages | Critical | Main comparison is invalid unless the full method was run | Run the official code, both stages |
| §5, RobustRAG | \[Concern\] ASR above Vanilla on NQ (88 vs 85); aggregation variant and settings unstated | Major | Possible weak implementation | Report variant and reproduce a published setting |
| §5, ASR and Accuracy | \[Concern\] Substring matching; clean ASR reaches 8% on HotpotQA | Major | Noise floor is near the reported 9% | Audit a sample by hand; report judge agreement |
| §5, Corpus Poisoning \[14\] | \[Missing\] [That attack](https://aclanthology.org/2023.emnlp-main.849/) optimizes token-level passages for retrieval. How it gets a target answer a\_adv is not explained. | Major | The 91% ASR cannot be interpreted | Describe the adaptation and show passages |
| §5, perplexity threshold 80; model tags | \[Missing\] No calibration; exact model builds and quantization format unstated | Moderate | Not reproducible | List checkpoints and calibration |

### B8. Results

| Location | Problem | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| Table 1 | \[Missing\] RobustRAG, Astute and Rerank-Only are blank for MS MARCO; RobustRAG and Astute are absent from Scenario B | Major | “All baselines” is unsupported | Complete the grid |
| §6.1: “highest accuracy” | \[Concern\] Astute scores higher on NQ and HotpotQA (57% vs 50%, 51%) and is excluded by a footnote | Moderate | Exclusion favors the proposed method | Apply one scoring rule to all methods |
| Table 2 caption: p < 10⁻¹⁸ | \[Concern\] For Llama-3 Scenario B (72 vs 10), this needs zero queries where only ProvenanceGuard fails | Moderate | Possibly wrong | Publish the discordant counts |
| §6.5 latency | \[Missing\] No baseline latency, table, memory or batch settings, despite §5 listing latency as a metric | Major | Efficiency claim is only partly shown | Measure all methods on the same hardware |
| §6.5, clean utility | \[Concern\] Accuracy falls 7 points on NQ and 9 on MS MARCO | Major | Contradicts “improves answer quality” for benign use | Report gate trigger rate and test the loss |

### B9. Ablation study

| Location | Problem | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| Table 4 metric | \[Concern\] Rank-1 poisoning and Poison@5 only; no ASR | Critical | No component is shown to change answers | Report ASR, accuracy and F1 per variant |
| Table 4, dynamic veto | \[Error\] Removing it gives identical or nearly identical values (at most 1 point apart) | Critical | Contradicts the claimed role of veto filtering | Drop it or show where it matters |
| Table 4 vs Table 1, “Rerank Only” | \[Error\] NQ Scenario A Poison@5 is 0.002 in Table 4 and 0.138 in Table 1 | Critical | Two different variants share a name | Define and rename both |
| §6.4 item 4 | \[Error\] Full does not beat every component in Scenario B on all datasets: HotpotQA ties Collusion Only at 4% | Major | Text contradicts table | Correct the sentence |
| Table 4, Scenario A | \[Error\] T\_prov Only (0 / 0.000 everywhere) beats or ties the full system | Critical | Other components add nothing when priors are right | State this and explain the added value |
| Figure 5(b) | \[Error\] At η = 1, which removes NLI from composite trust, Scenario B Rank-1 is lower than at η = 0.4 on all three datasets | Critical | NLI term appears unhelpful or harmful | Re-ablate NLI in every place it acts |
| Table 4 | \[Missing\] No leave-one-out without collusion graph, without NLI or without gate | Major | Interactions are unknown | Add leave-one-out runs |

### B10–B11. Discussion and conclusion

| Location | Problem | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| §7: compromised source with Np = 1 “remains a difficult case” | \[Missing\] This condition is never reported | Critical | The hardest case is untested | Run it and report the number |
| §7: recovers utility “compared to ungated NLI filtering” | \[Missing\] No ungated experiment exists in the paper | Major | Unsupported comparison | Add the run or delete |
| §7: clean loss caused by same-source similarity | \[Concern\] No error analysis | Major | Causal claim is speculative | Categorize the failed clean queries |
| §7 limitations | \[Concern\] Omits synthetic provenance, small corpora, test-set tuning and dispersed attacks | Major | Scope is overstated | Add a threats-to-validity paragraph |
| §8: “adds value... in answer accuracy” | \[Concern\] True only under attack; clean accuracy drops | Major | Overgeneralization | Qualify it |
| §8: “chunk-level traceability” | \[Missing\] Never evaluated | Moderate | New unsupported benefit | Remove |

### B12. References

Spot-checked, not all 16. Titles not listed here are **\[UNVERIFIED\]** in this review.

| Reference | Status | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| \[14\] Zhong et al. | Verified against [ACL Anthology](https://aclanthology.org/2023.emnlp-main.849/) | None | None | None |
| \[16\] Zou et al. | Verified against [USENIX](https://www.usenix.org/conference/usenixsecurity25/presentation/zou-poisonedrag) | None | None | Add pages 3827–3844 |
| \[11\] Xiang et al. | \[Error\] Listed as ICML proceedings; the record found is an [ICML 2024 workshop](https://mlanthology.org/icmlw/2024/xiang2024icmlw-certifiably/) | Moderate | Wrong venue | Cite the workshop or arXiv version |
| \[15\] Zhou et al. | \[Error\] [arXiv v3](https://arxiv.org/pdf/2501.00879v3) has eight authors; the entry lists five, without “et al.”, with the last two swapped | Moderate | Inaccurate record | Correct the author list |
| Missing | No citation for the NLI model, FAISS or McNemar’s test | Minor | Attribution gap | Add them |

### B13. Figures, tables, equations

| Location | Problem | Severity | Consequence | Correction |
| --- | --- | --- | --- | --- |
| Figures 2–4 vs Tables 1–3 | \[Error\] NQ Vanilla ASR for Np = 3 is 85.0 in tables; Figure 4(b) prints 84% and the bars match 84 | Major | Figures and tables may come from different runs | Regenerate all figures from one result file |
| Table 1 | \[Concern\] Unreadably small; MS MARCO columns are stretched; blanks unexplained | Moderate | Hard to verify | Split by scenario |
| Figure 1 | \[Concern\] Labels are illegible at print size; “Lineage Graph” is not defined in the text | Minor | Architecture is unclear | Enlarge and simplify |
| Figures 2–5 | \[Concern\] Small legends; no uncertainty bars | Moderate | Differences look exact | Add 95% intervals |
| Eqs. 2–9 | \[Missing\] ε and several symbols used by Eq. 3 are undefined | Moderate | Incomplete notation | Add a notation table |

## Part C. Issues that can cause rejection

Ordered by severity. All but C5 need new experiments.

### C1. Attack labels leak through provenance metadata

- **Why serious:** Attack sources get τ₀ = 0.25 and recent timestamps. Clean sources get 0.80–0.94 and 30–120 days. In Scenario A, T\_prov alone reaches 0% Rank-1 poison.
- **Scenario B:** A new chunk from a 0.85 source has T\_prov ≈ 0.72 (0.85 × 0.85). That is below the 0.75 “suspicious” threshold, while clean chunks sit at about 0.80 or higher. The paper does not state Scenario B timestamps.
- **Supporting sign:** “Bypassed” T\_prov Only still lowers Rank-1 poison from 96% to 60% on NQ.
- **Reviewer challenge:** “The defense detects the experimenter’s metadata, not poisoning.”
- **Needed:** Poisoned and clean chunks drawn from the same trust and age distributions, plus noisy and inverted priors. **New experiments.**

### C2. The main baseline is misrepresented

- **Why serious:** [TrustRAG](https://arxiv.org/pdf/2501.00879v3) combines clustering and ROUGE-L filtering with LLM-based conflict resolution. The manuscript describes only the clustering.
- **Context:** Its authors report single-digit to 18% ASR on these datasets with other LLMs. The manuscript reports 34–60%. The settings differ, so this is a warning sign and not a like-for-like contradiction.
- **Reviewer challenge:** “The 51% vs 12.3% headline compares against an ablated baseline.”
- **Needed:** Full official TrustRAG, with its extra LLM calls counted as a cost. **New experiments.**

### C3. No held-out data for a heavily thresholded method

- **Why serious:** Dozens of constants have no stated origin, and the only queries are the evaluation queries. The η sweep is also run on them.
- **Reviewer challenge:** “The rules were fitted to the 300 test queries.”
- **Needed:** Disjoint tuning queries, or tune on one dataset and freeze for the others. **New experiments.**

### C4. The ablation does not support the design

- **Why serious:** The dynamic veto changes almost nothing. Figure 5(b) shows the NLI trust term does not help Scenario B. ASR is never ablated.
- **Reviewer challenge:** “Which component does the work, apart from the source prior?”
- **Needed:** Leave-one-out ablation on ASR, accuracy and F1, with paired tests. **New experiments.**

### C5. Claims contradict the reported evidence

- **Instances:** the p-value bound, two meanings of “Rerank Only”, figure values of 84 vs table values of 85, and “beats every component”.
- **Reviewer challenge:** “I cannot trust numbers I can see disagreeing.”
- **Needed:** Regenerate every table, figure and sentence from logged outputs. **Writing and re-analysis;** re-run if logs disagree.

### C6. Adaptive attacks are weak

- **Why serious:** Adaptive Sybil uses only untrusted IDs and near-duplicate text. Adaptive Stealth only adds hedging phrases. Neither optimizes against the graph, gate or veto, so “white-box” is unjustified.
- **Reviewer challenge:** “Paraphrase the poison so it does not cluster, and use a trusted source.” Recent preprints on dispersed poisoning ([Divide and Poison](https://arxiv.org/html/2612.19745), [Divide and Doubt](https://arxiv.org/pdf/2609.27090)) target this weakness. They are very recent, so treat them as concurrent work.
- **Needed:** A defense-aware attack with semantically diverse passages. **New experiments.**

### C7. The closest prior work is missing

- **Why serious:** Source reliability and NLI contradiction filtering already exist in RA-RAG and ReliabilityRAG.
- **Reviewer challenge:** “This is an incremental combination of known signals.”
- **Needed:** Positioning and at least one direct comparison. **Writing plus experiments.**

## Part D. Experimental and statistical audit

| Area | Concern | Claim status |
| --- | --- | --- |
| Dataset integrity | Small pre-selected pools; synthetic source metadata; duplicates and split rules not reported | Partially supported |
| Data leakage | Metadata leaks attack status; thresholds have no held-out set. LLM and retriever pretraining exposure to these public benchmarks is not discussed. | Unsupported: “general defense” |
| Baseline fairness | TrustRAG possibly half-implemented; blanks for three baselines; settings unreported | Unsupported: “beats all baselines” |
| Metrics | ASR, Accuracy and F1 are reasonable; substring matching is unaudited; ablation switches metric | Partially supported |
| Statistical reliability | McNemar is appropriate for paired outcomes, but no intervals, discordant counts or multiple-comparison correction | Partially supported |
| Repeated runs | One source mapping and one injection per setting. Temperature 0 does not remove variation from assignment or poison text. | Unsupported: stability |
| Ablation validity | No ASR, no leave-one-out, duplicate variant names | Unsupported: each component helps |
| Reproducibility | No code, mapping file, poisoned texts, versions or full formulas | Unsupported |
| Generalization | Three English QA sets, 100 queries each, 7–8B 4-bit models | Unsupported beyond this setting |
| Computational efficiency | No added LLM calls; NLI adds 0.63–0.79 s per query; no baseline timing | Supported: no extra LLM calls. Partially: low overhead |

**Uncertainty at n = 100.** Approximate 95% Wilson intervals computed for this review:

| Reported ASR | 95% interval |
| --- | --- |
| 2% | 0.6–7.0% |
| 5% | 2.2–11.2% |
| 9% | 4.8–16.2% |
| 11% | 6.3–18.6% |
| 15% | 9.3–23.3% |

Differences among 1%, 2%, 3% and 4% across attacks or budgets are therefore not interpretable. The large gaps to Vanilla RAG are unlikely to be sampling noise. Sampling error is not the main threat; setup validity is.

## Part E. Claim–evidence audit

| Manuscript claim | Evidence provided | Strength | Assessment |
| --- | --- | --- | --- |
| Scenario A ASR falls from 84.0% to 5.0% | Table 1; averages recompute correctly | Weak | Arithmetic correct; setup confounded (C1) |
| Scenario B ASR is 12.3% vs 51.0% for TrustRAG | Table 1; averages recompute correctly | Weak | Trust bypass unclear; baseline incomplete |
| p ≤ 1.2 × 10⁻⁴ on all settings | §6.1–6.3 | Contradicted | §6.2 reports larger values |
| Beats all baselines | Tables 1–3 | Weak | Missing cells |
| Improves answer quality | F1 and accuracy under attack | Partial | Clean accuracy drops |
| Clean-query behavior stays close to Vanilla | Table 1, clean rows | Weak | Gaps of 7, 2 and 9 accuracy points |
| Verifiable lineage checks integrity | Design description only | None | Never tested |
| Catches single-passage injections | Table 3, untrusted source | Partial | Explained by the source prior |
| Each component contributes | Table 4, Figure 5 | Contradicted in part | Veto and NLI term show little or no gain |
| Resists adaptive white-box attacks | Two heuristic variants | Weak | Not defense-aware |
| Stable across η in 0.2–0.8 | Figure 5(b) | Partial | Equally flat at 0 and 1, so η matters little |
| Zero extra LLM calls | Architecture | Strong | Supported; an NLI model is still added |
| Generalizes across LLMs and retrievers | Table 2, NQ only | Weak | One dataset; retriever test not independent |

**Novelty of claimed contributions** (provisional, from targeted searches):

| Claimed contribution | Supporting evidence | Novelty assessment | Weakness |
| --- | --- | --- | --- |
| Chunk-level lineage with SHA-256 | Table 4, T\_prov Only | Low: standard hashing plus a fixed prior | Gain comes from the prior |
| Local collusion graph | Table 4, Collusion Only | Low to moderate: thresholded connected components instead of 2-means | Weak on MS MARCO and single passages |
| NLI corroboration and dual veto | Table 4, Figure 5 | Low to moderate: NLI filtering has precedent | Little measured benefit |
| Broad empirical study | Tables 1–3 | Limited empirical value | 100 queries, synthetic provenance |

The most defensible novelty is the specific combination: provenance-weighted, one-group-one-vote corroboration that discounts colluding voters. The paper does not isolate its benefit.

## Part F. Scorecard

| Criterion | Score | Justification |
| --- | --- | --- |
| Novelty and originality | 6 / 15 | Sensible combination of known signals |
| Problem and motivation | 8 / 10 | Important, clearly motivated problem |
| Related work | 4 / 10 | Closest defenses missing; TrustRAG incomplete |
| Methodological rigor | 7 / 20 | Leakage risk, undefined terms, unexplained constants |
| Experimental design and baselines | 4 / 10 | Broad grid, but small pools and unfair comparison |
| Results and statistical reliability | 5 / 15 | Paired tests used; contradictions and no intervals |
| Discussion and interpretation | 3 / 10 | Unreported experiments invoked; limits understated |
| Reproducibility and transparency | 2 / 5 | Hardware and models named; code and formulas absent |
| Writing and presentation | 3 / 5 | Readable but dense; weak figures and tables |
| **Total** | **42 / 100** |  |

- **Decision:** Reject. This is an internal diagnostic score, not a venue’s criterion.
- **Confidence:** High for the internal inconsistencies and the metadata confound. Medium for novelty, because the search was targeted. Implementation faults cannot be ruled in or out without code.
- **Reason 1:** Provenance settings separate attack from clean passages by design.
- **Reason 2:** The main competitor is not shown to be run as published.
- **Reason 3:** The ablation and statistics contradict claims made in the text.

## Part G. Revision plan

Keep all original results in your records. Report new runs beside them and explain any change.

### P0: must fix before submission

| Location | Action | Expected improvement | New experiment |
| --- | --- | --- | --- |
| §3, §5 | Match trust and age of poisoned and clean chunks; test noisy priors; state Scenario B timestamps | Removes the main confound | Yes |
| §5, Table 1 | Run full TrustRAG with official code | Fair headline comparison | Yes |
| §4, §5 | Separate tuning queries from test queries and freeze thresholds | Credible test results | Yes |
| Table 4 | Leave-one-out ablation on ASR, accuracy, F1 | Shows what each part does | Yes |
| Tables, figures, abstract | Fix p-values, 84 vs 85, variant names, “beats every component” | Internal consistency | No, unless logs disagree |
| §4.2–4.4 | Define P\_geom, ψ\_flood, γ\_flood-nli and all constants | Reimplementable method | No |
| §6, §7 | Report compromised source with Np = 1 | Tests the hardest case | Yes |

### P1: strongly recommended

| Location | Action | Expected improvement | New experiment |
| --- | --- | --- | --- |
| §5 | Retrieve from full BEIR corpora, separately per retriever | Realistic retrieval | Yes |
| §6.3 | Add a defense-aware, semantically diverse attack from a trusted source | Honest robustness bound | Yes |
| §2, Table 1 | Cite RA-RAG, ReliabilityRAG, RAGDefender; compare at least ReliabilityRAG | Clear novelty | Yes |
| §6 | More queries, several source mappings and poison samples, 95% intervals | Reliable estimates | Yes |
| §6.5 | Error analysis of clean failures; gate trigger rate; latency for all methods | Explains the utility cost | Partly |
| §5 | Audit substring ASR by hand on a sample | Validates the metric | No new model runs |
| New section | Release code, mapping file, poisoned passages, versions | Reproducibility | No |

### P2: polish and presentation

| Location | Action | Expected improvement | New experiment |
| --- | --- | --- | --- |
| Title, abstract | Narrow “lineage”; shorten to about 200 words | Accurate framing | No |
| Tables 1–4, Figures 1–5 | Larger type, split Table 1, explain blanks | Readability | No |
| §4.1 | Fix “half-life” | Correct notation | No |
| §6 | Replace dense number lists with interpretation | Stronger analysis | No |
| References | Fix \[11\] and \[15\]; add missing citations | Accuracy | No |
| Page 1 | Fix corresponding-author note grammar (“(\*) are”) | Presentation | No |

## Part H. Reviewer report

**Summary:** The paper proposes ProvenanceGuard, a retrieval-stage filter against targeted corpus poisoning. It combines source priors and chunk hashes, a similarity graph over retrieved candidates, NLI corroboration and a gated veto. It reports large ASR reductions on NQ, HotpotQA and MS MARCO candidate pools.

**Strengths:**

- The problem is important and the defense needs no fine-tuning or extra LLM calls.
- A compromised trusted source is considered, not only an obviously untrusted one.
- Clean-query results and per-component variants are reported, including unfavorable numbers.
- Paired McNemar tests suit the per-query design.

**Weaknesses:** The method relies on many unexplained heuristics. The evaluation uses synthetic provenance on small pre-selected pools. The closest prior defenses are not discussed. Several statements disagree with the paper’s own results.

**Major concerns:**

1. Source trust and ingestion age may reveal which passages are attacks.
2. TrustRAG is presented as clustering only, omitting its conflict-resolution stage.
3. No data is held out from threshold selection.
4. The ablation measures no ASR and shows little value for the dynamic veto or NLI trust term.
5. Adaptive attacks do not target the defense.
6. The abstract’s significance bound is contradicted in §6.2.

**Minor concerns:** Small tables and figures; a figure value that differs from the table; “half-life” misuse; two reference errors; an overlong, number-heavy abstract.

**Questions for the authors:**

1. What timestamps and priors do Scenario B poisoned chunks receive?
2. Which TrustRAG stages and code were run?
3. How was each threshold chosen, and on which queries?
4. Why does the η = 1 setting match or beat the default in Scenario B?
5. What differs between the two “Rerank Only” variants?
6. What is ASR for a single poisoned passage from a compromised source?
7. How was Corpus Poisoning adapted to produce a target answer?
8. How often does the gate fire on clean queries?

**Recommendation:** Reject.

**Justification:** The idea merits further work, but the current evidence cannot separate defense ability from experimental construction. A resubmission needs matched provenance, a complete TrustRAG baseline, held-out tuning and an ASR-based ablation.
