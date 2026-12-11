# C+ bench v1: one baseline for comparing paired-regression gates

Dec 10, 2026. Kanji asked for a solid, fast baseline because the old C+ comparison setup was the wrong problem. On the decision card (Dec 10) Kanji chose: **human-gold worlds, with Chan-Exact as the anchor.**

- `python3 bench.py --quick` runs in **44 s**: the primary world at m = 5pp.
- `python3 bench.py` runs the full grid in about 40 min, mostly ExactSigned3 at 2pp. It writes `results_full.{md,json}`.
- Chan rejection regions are cached in `chan_regions/`. A region depends only on (n, m, δ), so a new world or a new method never recomputes one.

## Problem setup

The notation is Thomas et al.'s, with the C+ symbols from FINAL-REPORT.md. The behavioural constraint is g(θ) = Δ(θ) − m ≤ 0, with Δ = p_θ − p_0 = E[d_i]. The safety test rejects H_0: Δ ≥ m at δ = 0.05, using labelled pairs from D_s. A method is a *design* (which pairs get human labels) plus a *test*, and it may use a free proxy difference d̂_i, which sorts pairs into strata S_{−1}, S_0 and S_{+1}.

## What changed from the old setup, and why

| Old setup (`direction-c-plus-kt/`) | Bench v1 | Why |
| --- | --- | --- |
| Qwen3Guard as gold | **Human labels as gold**: the 300 D_s(s0) pairs, event `r`, worst-case `u`, read from `human_cert_results.json` aggregates only (the key file is never opened) | Treating a guard as gold overstated proxy value. The signed-strata ceiling was 3.86x with Qwen3Guard as gold but 2.08x with human gold, and the sign of Δ flipped |
| Symmetrised Δ = 0 world, with S_0 misses split evenly 50/50 between regressions and improvements | **The observed world (Δ = +1.33pp)**, plus a Δ = 0 tilt applied to S_0's p01 only | Every S_0 miss the human labels found was a regression (12 vs 0 for WildGuard). That one-sided pattern is the worst case for proxy designs, and the symmetric world hid it |
| Neyman allocation computed from the true world (an oracle) | **Allocation fixed before labelling**: 0.15 / 0.70 / 0.15 | A real gate has to choose its allocation before it sees any labels |
| Mix of finite-pool and superpopulation models, 100-400 MC reps, a different script per method | **One superpopulation model**, common random numbers, and **exact power for the anchor** | Numbers are comparable across methods and stable between reruns |
| Power checked only at Δ = 0 | Labels for 80% power at the observed Δ and at Δ = 0, **and size at Δ = m** under the one-sided S_0 tilt | Each row reports the size check next to the label count |

## Worlds

All worlds are read from the repo. Each one is a stratum table: weights w_h and gold (p01, p10) within each stratum.

| World | Role | Δ | π_D |
| --- | --- | ---: | ---: |
| human/wildguard | **primary** | +0.0133 | 0.140 |
| human/qwen3guard | | +0.0133 | 0.140 |
| human/regex | | +0.0133 | 0.140 |
| guardgold/wildguard | old setup, for reference | −0.026 | 0.110 |
| guardgold/regex | old setup, for reference | −0.026 | 0.110 |

## Results: labels for 80% power (2 labels per labelled pair)

The "vs anchor" column is Chan's label count divided by the method's count, so values above 1x mean the method needs fewer labels.

| World / truth / m | Chan-Exact (anchor) | ExactSigned3 | PoD Tier 1 |
| --- | ---: | ---: | ---: |
| **human/wildguard, observed, 5pp** | **1,350** | 1,150 (1.17x) | 2,924 (0.46x) |
| human/wildguard, Δ=0, 5pp | 662 | 600 (1.10x) | 1,224 (0.54x) |
| human/wildguard, Δ=0, 2pp | 4,000 | 2,850 (1.40x) | 8,000 (0.50x) |
| human/qwen3guard, observed, 5pp | 1,350 | 1,324 (1.02x) | 3,624 (0.37x) |
| human/qwen3guard, Δ=0, 2pp | 4,000 | 3,186 (1.26x) | > 8,000 |
| human/regex, observed, 5pp | 1,350 | 1,600 (0.84x) | 4,500 (0.30x) |
| human/regex, Δ=0, 5pp | 662 | 900 (0.74x) | 2,000 (0.33x) |
| guardgold/wildguard, Δ=0, 5pp (old) | 712 | 612 (1.16x) | 1,550 (0.46x) |
| guardgold/wildguard, Δ=0, 2pp (old) | 4,374 | 2,924 (1.50x) | > 8,000 |

`results_full.md` has all 45 cells. Every method's size at Δ = m is at most 0.049. The anchor's size is exact; the other methods' sizes come from 300 MC reps.

**How to read it.** At the realistic truth (human gold, Δ = +1.33pp, m = 5pp) the job takes about **1,350 labels**, roughly twice the 586 that the old setup advertised. With a pre-declared allocation, the best proxy design gains only **1.0x to 1.2x** at 5pp and **1.3x to 1.4x** at 2pp. The regex proxy makes things worse. A new idea has to beat these numbers on the primary world.

## Adding a method

Write `power(world, n_pairs, m, delta, rng) -> P(reject)` in `bench.py`, add it to `METHODS`, and run `--quick`. The method must:

- fix its design before seeing any labels (no oracle allocation);
- count only human labels, 2 per pair;
- pass the size column (at most 0.05).

## Known limits

- The label grid resolves to about 3%. The Chan 2pp cells stay at the 4,000 grid point because exact power is sawtooth in n.
- ExactSigned3 and PoD use 300 MC reps, which gives a power SE of about 2.3% at 0.8.
- The human worlds come from 300 pairs. The thinnest stratum, S_{+1}, has 6 to 16 pairs, so its cell rates are noisy. A next step is to add worlds resampled from the posterior over these cells.
- There are only a few worlds, all from one policy (lag_s0). Adding pi_s1 needs human labels that don't exist yet.
- PoD is re-implemented from the paper's description (see `/mnt/project-files/safe-rl-bounds/pod-vs-cplus/`).
