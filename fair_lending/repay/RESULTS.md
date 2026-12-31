# Repayment test: results

Opened once, 2026-12-29 13:28 UTC, after the rules, code and settings were committed (`opened.txt`,
`REGISTRATION.md`). 43,953 sealed loans, 648 defaults, 2,760 loans to Black borrowers (118 defaults).
The main figures were recomputed with separate code and agree.

## In short
- **Both claims failed.** The gap fell by well over 25% each time, but more than 5% extra defaults could not be ruled out.
- **F as built is not fit to use.** It often ranks a worse application higher, and its cost depends heavily on how strict the lender is.
- A constrained version looks better, but that was found after the loans had been seen and needs new loans to confirm.

| Claim, safest 90% kept | Gap in loans kept | Cut | At least | Defaults | At most | Result |
|---|---|---|---|---|---|---|
| Main: F against S | 15.1 to 8.9 points | 41% | 34% | +4.2% | +10.7% | fail on defaults |
| Second: F2 against credit score alone | 10.7 to 4.6 points | 57% | 44% | +0.1% | +7.7% | fail on defaults |

## What weakens it further
- **Without survey weights** the main default rise is 11.9% (5.7% to 18.6%), not 4.2%.
- **Keeping only 80%** at the same setting raises defaults by 79%. The setting has to be chosen again for each level of strictness.
- **Worse can score better.** Lowering the credit score by 20 points improves F's ranking for 75% of loans; adding 5 points of
  debt ratio does so for 87%. For S the figures are 0.2% and 17%.
- Counting forbearance as default gives +0.9% (at most +2.6%). For home purchases only: cut 33% (at least 23%), defaults -2.3% (at most +4.1%).

## Who is kept (F against S)
| Group | Loans | Kept by S | Kept by F | Brought in | Dropped | Defaults among kept, S to F |
|---|---|---|---|---|---|---|
| White | 33,652 | 91.8% | 90.9% | 454 | 787 | 225 to 215 |
| Black | 2,760 | 76.6% | 82.0% | 183 | 59 | 46 to 57 |
| Hispanic | 3,681 | 83.0% | 84.8% | 118 | 95 | 37 to 39 |
| Asian | 2,693 | 96.9% | 97.1% | 17 | 20 | 10 to 10 |
| Other | 1,167 | 83.6% | 86.0% | 44 | 32 | 15 to 17 |

Shares are weighted; counts are not.

## What the loans show about the standard model
- S has 14% fewer defaults than credit score alone (at least 8% fewer) and a wider gap: 15.1 points against 10.7.
- S expected 3.6% of Black borrowers' loans to default; 5.1% did (standard error 0.5 points). The open loans showed the same.
  So on these loans S did not overstate Black borrowers' risk. The file cannot say why the rates differ.
  White: 1.6% expected, 1.5% seen. Hispanic: 2.8% and 2.9%.

## Checked against the Seldonian paper (added 2026-12-31, after opening)
Thomas et al., *Science* 366, 999 (2019), and its supplement, sections 3 and 4. In the paper's terms the answer for F and F2 is
**No Solution Found**: do not use them, keep the rule already in place. That means there was not enough evidence that they are safe,
not that they are proven harmful.

| The paper's rule | Lender-decision test (`../RESULTS.md`) | This test |
|---|---|---|
| The user defines the harm and the allowed chance of error | yes, 5% per condition | yes, 5% per condition |
| Test on data the model never learned from | yes | **not fully** |
| Pick a model predicted to pass | no, a miss was expected | only F2, with a chance under a half |
| If it fails, do not return it | reported as a fail | reported as a fail |

**The rule this test bent.** No loan was scored by a model that had seen it, but the five folds let sealed loans train the models that
scored other sealed loans. The paper wants one finished model and fully separate test data. `split.py` does that: trained on the 18,406
open loans only, same settings, tested on the 43,953 sealed ones (`split_result.json`). It was run after the seal was opened, so it is a
check on the verdict, not a new test. **Both claims still fail, in the same place.**

| Claim | Cut | At least | Defaults | At most | Result |
|---|---|---|---|---|---|
| Main: F against S | 37% | 29% | +4.5% | +11.9% | fail on defaults |
| Second: F2 against credit score alone | 50% | 36% | +2.4% | +10.3% | fail on defaults |

The limits here are bootstrap limits, which the paper calls "quasi-Seldonian": the 5% error rate is approximate, not guaranteed. The limits cover
borrowers like those in the survey, not people who were turned down.

## Exploration, after opening (`explore.py`, all 62,359 loans, cross-fitted)
Here the signal may not reward a lower credit score or income, or a higher debt, payment or loan-to-value ratio.
| Setting | Cut against S | Defaults against S | Defaults against credit score alone |
|---|---|---|---|
| 0.012 | 14% | +0.1% | -16% |
| 0.020 | 26% | +0.7% | -16% |
| 0.030 | 42% | +10.0% | -8% |

These have no limits and the loans had been seen. They are a reason to test this version, not a result.

## Limits of the data
Only loans that were made: nothing is known about people who were turned down. No state or lender. Loans opened recently have had
little time to default. Limits treat the fitted models as fixed.

## Source
National Survey of Mortgage Originations public use file, version 7.0 (FHFA and CFPB, 27 May 2026). The file is not in this repository;
it is free from FHFA.gov after accepting its terms, which forbid identifying anyone. The opinions and analyses contained herein are
solely of the users/authors of any data analyses or papers, and the FHFA cannot and does not attest to nor vouch for the quality,
accuracy, or timeliness of the data, or analyses derived from these data after the data has been retrieved from FHFA.gov.
