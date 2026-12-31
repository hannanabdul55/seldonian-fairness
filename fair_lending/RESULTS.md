# Results on the sealed data

Opened once, on 2026-12-29 at 07:04 UTC, after the code, rules and model fingerprints were committed
(`results/opened.txt`). Nothing was changed afterwards. The headline figures were recomputed with
separate code and agree.

## In short
- **Every registered 25% test failed.** Across all homes the fair model cut the approval gap 7.5% in 2025.
- **On site-built homes, 90% of applications, it cut the gap by a quarter (25.0%, at least 21.4%)** for 0.056 points of
  accuracy, and by 27.1% (at least 22.6%) in ten states it had never seen. The test needed the "at least" figure to
  reach 25%, so this is a miss too.
- **The version that never uses anyone's race got most of the way:** 21.2% and 23.6% on site-built homes.
- **There is a proven ceiling.** Across all homes, no rule in the stated 1,000-group class can cut more than 16.8% in 2025 at 0.1 points lost,
  if applicants are independent. Allowing for related decisions at one lender, the approximate figure is 27.9%.

## The tests
"At least" is the one-sided 95% limit with lenders as the unit. A pass needs a cut of at least 25% and an accuracy loss under
0.1 points, both beyond chance.

| Test set | Applications | Gap, ordinary to fair | Cut | At least | Accuracy change (worst case) | Result |
|---|---|---|---|---|---|---|
| Claim 1, 2025, all homes | 3,799,589 | 11.24 to 10.39 | 7.5% | -0.9% | -0.033 (-0.066) | fail on the cut |
| Claim 1, ten states, all homes | 616,892 | 4.83 to 3.60 | 25.5% | 11.3% | -0.038 (-0.057) | fail on the cut |
| Claim 4, 2025, site-built | 3,414,172 | 7.43 to 5.57 | 25.0% | 21.4% | -0.056 (-0.081) | fail on the cut |
| Claim 4, ten states, site-built | 572,813 | 6.64 to 4.84 | 27.1% | 22.6% | -0.050 (-0.076) | fail on the cut |

Every accuracy test passed, and the lenders each claim depends on were present in every set. Claim 4 was suggested by 2023 data and
registered before the seal was opened; it does not replace claim 1.

## Claim 3, the ceiling (2025, 0.1 points lost, lenders' own approval count)
| Homes | Limit, 1,000-group class | Allowing for lenders (approximate) | Plug-in rule reaches | Limit / plug-in |
|---|---|---|---|---|
| All (registered) | 16.8% | 27.9% | 14.2% | 1.19 |
| Site-built (secondary) | 43.9% | 47.8% | 35.1% | 1.25 |

The registered target, a limit within 1.5 times the cut F reaches, was **missed**: 16.8 / 7.5 = 2.2. F was set to spend at most
0.05 of the 0.1 points allowed, and spent 0.033. For the ten states the limits are too loose to be useful (70% for all homes).

## Who gains and loses (2025, site-built homes, against the ordinary model)
Approvals are held equal, so each gain is someone else's loss.

| Group | Applicants gained or lost |
|---|---|
| Black | +4,354 (95% interval over all secondary rows 2,845 to 5,865) |
| Hispanic | +3,400 |
| Native American | +64 |
| Pacific Islander | +2 |
| White | -5,759 |
| Asian | -952 |
| Joint or multiple | -751 |
| Not given | -358 |

Net new lending to Black applicants: about $840 million a year. The gap narrowed in all 39 states with at least 500 Black
applicants. Those state figures are descriptions without intervals.

## How strong to set it (2025, site-built; a description, not a claim)
| Weight | 0.05 | 0.10 | **0.18, tested** | 0.24 | 0.30 | 0.40 |
|---|---|---|---|---|---|---|
| Gap cut | 7.1% | 14.3% | **25.0%** | 32.6% | 39.2% | 49.0% |
| Accuracy lost, points | 0.007 | 0.021 | **0.056** | 0.086 | 0.119 | 0.181 |

## What this does not show
- "Accuracy" is agreement with the lender's past decision. Public records have no credit score and do not say who repaid.
- Neither model is shown to be lawful to use. Using race in training is a legal question of its own; N avoids it.
- At the same score, lenders approved Black applicants 5.3 points less often than all applicants with F's score (all homes). The score
  does not mean the same thing for each group.
- **Manufactured homes.** With one national cutoff every model approves far fewer people for them: 8% of Black applicants against the lenders' 27.5%.
  Separate counts fix that (29.9% for F) but cost about 1 point of accuracy.
- Both models sometimes score a worse application higher (`MODELS.md`). Forcing the direction costs about 0.15 points of accuracy at the
  training size tried.
- The cut test passed too often by luck when real lenders were redrawn (6% to 11%, not 5%). It did not matter: nothing passed.

## Tested on repayment
`repay/RESULTS.md` repeats the method on survey loans with credit scores and repayment. Both claims there failed on defaults.
That file also checks both tests against the rules of the Seldonian paper. By those rules F and F1 come out as
"No Solution Found" (N had no pass mark of its own), so the $840 million above is an estimate from a model that missed its test, not a
guaranteed gain.

## Files
`results/` has the full reports, the ceilings, the trade-off curves and the models. `S_2024` is the ordinary model;
`recipe.join(S, RF, 0.18)` is the fair one for site-built homes, `join(S, RF, 0.20)` for all homes, and `join(S, RN, 0.55)` the no-race one.
