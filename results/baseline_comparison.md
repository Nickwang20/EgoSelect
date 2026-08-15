# EgoVerse Curation -- Baseline Comparison

**Target task:** `fold clothes`  
**Budget:** 500 episodes (fixed, no 20%-of-all-data run here)  
**Eligible pool:** 438874  |  **Relevant candidate pool (relevance>0):** 67838

## Strategies

- **A. GLOBAL_RANDOM** -- uniform random over the full eligible pool (50 seeds)
- **B. RELEVANT_RANDOM** -- uniform random over the relevance>0 candidate pool (50 seeds)
- **C. RELEVANCE_TOP_K** -- top 500 by relevance_score alone, no coverage/redundancy
- **D. EGOSELECT** -- existing greedy relevance+coverage-redundancy algorithm, default weights (0.50/0.25/0.25)

## Metric comparison

| Metric | Direction | GLOBAL_RANDOM | RELEVANT_RANDOM | RELEVANCE_TOP_K | EGOSELECT |
|---|---|---|---|---|---|
| Average relevance | higher better | 0.0432 ± 0.0062 | 0.2783 ± 0.0097 | 1.0000 | 0.9769 |
| Median relevance | higher better | 0.0000 ± 0.0000 | 0.2300 ± 0.0063 | 1.0000 | 1.0000 |
| Relevance p10 (worst-case floor) | higher better | 0.0000 ± 0.0000 | 0.1029 ± 0.0027 | 1.0000 | 0.8368 |
| Average redundancy (metadata-level proxy) | lower better | 0.5128 ± 0.0110 | 0.6080 ± 0.0090 | 0.6822 | 0.6271 |
| Unique (task,lab,embodiment) buckets | higher better | 354.3600 ± 9.9031 | 178.0200 ± 7.2979 | 2 | 6 |
| Lab coverage (count) | higher better | 6.0400 ± 0.7736 | 6.0600 ± 0.9035 | 2 | 5 |
| Embodiment coverage (count, valid only) | higher better | 3.5800 ± 0.6353 | 2.0600 ± 0.2375 | 1 | 2 |
| Lab x Embodiment pair coverage (count) | higher better | 8.0600 ± 1.1386 | 6.8800 ± 0.7111 | 2 | 6 |
| Lab entropy (0-1, balance) | higher better | 0.3999 ± 0.0347 | 0.4117 ± 0.0316 | 0.5119 | 0.5820 |
| Embodiment entropy (0-1, balance) | higher better | 0.1896 ± 0.0335 | 0.3370 ± 0.0467 | 0.0000 | 0.1633 |
| Top metadata-bucket share | lower better | 0.0928 ± 0.0116 | 0.1511 ± 0.0114 | 0.8860 | 0.6740 |

## Question 1: Does task-aware filtering beat global random sampling?

Yes, trivially and as expected -- this is a sanity check, not the interesting result.
- RELEVANT_RANDOM average relevance is 6.4x GLOBAL_RANDOM's.
- RELEVANCE_TOP_K average relevance is 23.1x GLOBAL_RANDOM's.
- EGOSELECT average relevance is 22.6x GLOBAL_RANDOM's.

This confirms global random is not a meaningful baseline for judging EgoSelect's algorithm quality -- any relevance filtering beats it trivially by construction, which is exactly why Question 2 (below) is the real test.

## Question 2 (primary): Does EgoSelect improve diversity/redundancy over task-aware alternatives, while retaining relevance?

**Relevance retention vs. RELEVANCE_TOP_K:** 97.7% (EgoSelect avg relevance 0.9769 vs. TOP_K's 1.0000)
**Redundancy reduction vs. RELEVANCE_TOP_K:** +8.1% (EgoSelect avg redundancy 0.6271 vs. TOP_K's 0.6822)
**Top-bucket concentration reduction vs. RELEVANCE_TOP_K:** +23.9% (EgoSelect 0.6740 vs. TOP_K's 0.8860)
**Lab x Embodiment pair coverage vs. RELEVANCE_TOP_K:** 3.00x (6 vs. 2)

**Redundancy reduction vs. RELEVANT_RANDOM:** -3.1%
**Top-bucket concentration reduction vs. RELEVANT_RANDOM:** -346.0%
**Lab x Embodiment pair coverage vs. RELEVANT_RANDOM:** 0.87x

**Verdict: EgoSelect earns its complexity.** It retains 97.7% of RELEVANCE_TOP_K's relevance while reducing average redundancy by 8.1% and top-bucket concentration by 23.9%, at default weights.

**vs. RELEVANT_RANDOM: the comparison is asymmetric, and that's worth stating plainly.** EgoSelect wins decisively on relevance (0.9769 vs. 0.2783 ± 0.0097, which is the entire point of a *targeted* curation algorithm), but it does **not** beat an unconstrained random draw from the same candidate pool on raw bucket-touching diversity (EgoSelect touches 6 buckets vs. RELEVANT_RANDOM's 178.0 ± 7.3, and 6 vs. 6.9 lab×embodiment pairs). This is expected, not a flaw: at a 500-episode budget out of a 67838-episode relevant pool, a random draw spreads thin across many buckets by chance, while EgoSelect deliberately concentrates on high-utility (relevant, reasonably non-redundant) episodes and only chases *structured* coverage (new labs/embodiments/pairs), not raw bucket-touching. EgoSelect's real value proposition is against RELEVANCE_TOP_K (same relevance-first design, same 500-episode concentration) -- not against an unconstrained random draw of the same size, which is a fundamentally different (much more spread-thin) strategy.

## Weight sensitivity sweep

| Profile | relevance_w | coverage_w | redundancy_w | avg relevance | avg redundancy | top-bucket share | pair coverage | lab entropy | emb entropy | relevance retention vs TOP_K | redundancy reduction vs TOP_K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.7 | 0.15 | 0.15 | 0.9978 | 0.6736 | 0.8140 | 6 | 0.3190 | 0.0208 | 99.8% | +1.3% |
| B | 0.5 | 0.25 | 0.25 | 0.9769 | 0.6271 | 0.6740 | 6 | 0.5820 | 0.1633 | 97.7% | +8.1% |
| C | 0.4 | 0.2 | 0.4 | 0.9189 | 0.5480 | 0.4480 | 7 | 0.8039 | 0.1633 | 91.9% | +19.7% |
| D | 0.35 | 0.15 | 0.5 | 0.6108 | 0.2911 | 0.1780 | 8 | 0.7162 | 0.1161 | 61.1% | +57.3% |

## Recommendation

**Recommended default: Profile C** (relevance=0.4, coverage=0.2, redundancy=0.4)

Rule applied: Among profiles retaining >= 80% of TOP_K relevance, chose the one with the largest redundancy_reduction_vs_topk.

- Retains 91.9% of RELEVANCE_TOP_K's relevance
- Reduces redundancy by +19.7% vs. RELEVANCE_TOP_K

This is a threshold-based rule (relevance retention >= 80%), not an unexplained composite score: among profiles that don't sacrifice too much relevance, pick the one that fights over-representation hardest. Reasonable teams could set the floor differently depending on how much relevance loss is acceptable for their use case.

## Trade-offs (explicit, not hidden)

- EgoSelect's coverage_gain bonus is bounded (max 0.25 x coverage_weight per pick), so for tasks whose most relevant episodes are heavily concentrated in one dominant (task,lab,embodiment) bucket, default weights may not overcome that concentration -- see the sweep for whether higher redundancy_weight helps.
- 'Diversity' here is always a metadata proxy (lab/embodiment/task-string combinations), never trajectory-level diversity -- two selected episodes from the same bucket could still be very different trajectories, or vice versa; this pipeline cannot tell.
- RELEVANCE_TOP_K is itself a reasonable, much simpler alternative to EgoSelect; the entire point of this experiment is to check whether EgoSelect's added complexity (coverage tracking, redundancy penalty, chunked greedy) is actually earning its keep over that simpler baseline.

## Runtime

34.01 seconds end-to-end.
