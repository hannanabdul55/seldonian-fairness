# Fair lending: what will be tested, written before any national model was trained

Date: 2026-12-28, evening Pacific. Data: public HMDA records, home-purchase applications for
one-to-four-family homes, consumer loans, no reverse mortgages or credit lines. Outcome: the
lender approved (action 1 or 2) or denied (3). This is the lender's decision, not repayment.

An earlier trial used Georgia and North Carolina, 2022-2024, complete rows only. Its numbers led to
the targets below, so those two states cannot be sealed.

## Sealed data
- All of 2025, every state and DC.
- Ten states drawn by a fixed seed (`states.py`), 2024: IA ID IL MN NM PA TN UT VT WI. Their earlier
  years are not used either.
Neither is downloaded until the models, cutoff rule and test code are committed. Each is scored once.
Builders use the other 41 (40 states and DC): train on 2018-2022, choose on 2023, rehearse on 2024.
For the final fit the recipe is frozen and refitted on 2019-2024.

## Models
- **S**, the strong ordinary model: the most accurate gradient-boosted model found by a tuning search
  on 2023. Race is not an input to S or to any model here.
- **F**, the fair model: same inputs. Race is used in training only.
- **N**, the no-race model: like F, but no individual's race is used at any point.
Every model approves the same number of people in total: the cutoff is the score quantile that
approves as many as the lenders did in the test population. Outcomes and race are not used to set it.

## Main claims (one-sided 95% each)
On 2025, and again on the ten sealed states:
1. F cuts the White-Black approval gap by at least 25% of S's gap, and
2. F's accuracy is not worse than S's by 0.1 points or more.
A test set counts as passed only if both hold, so no correction between the two is needed. "Passed"
overall means both test sets pass. Standard errors are clustered by lender; the finite-sample
limit for independent applicants is reported beside them.

## Ceiling claim
3. For a stated class of rules, a 95% upper limit on the gap cut that ANY rule in the class could
   reach at S's approval count with accuracy at most 0.1 points below S. Target: at most 1.5 times
   the cut F reaches. The limit must be valid without assuming the best rule is known.

## Secondary, reported whatever they show
N against S; approvals at 80%; approvals gained and lost for all eight groups (no other group's gap to
White applicants should widen by more than 0.5 points); every state's gap; calibration by group;
plain retraining, dropping inputs, Fairlearn, a linear model, random-retraining rule; how many more
Black applicants are approved in 2025.
Secondary intervals use a Bonferroni correction over the number of rows shown.

## Changes
Any change after this commit is added here with its date and reason.
- 2026-12-28, after first fits on 2022 -> 2023 (nothing sealed was touched): the earlier trial's 26% to 38%
  cuts came from complete rows only. On the same two states, cutting the gap by 30% cost 0.05 points of
  accuracy on complete rows; with the dropped denials restored, a 13% cut costs 0.04 points. Claim 1 will
  probably fail. The claims are NOT changed.
- 2026-12-28, data fix after the audit, before any final model (nothing sealed was touched): filled home values
  were not rounded like real ones, which marked blanks (58% denied in 2023). They are now $10,000 midpoints.
  Loan terms are rounded to standard lengths, because odd exact terms may be set during the decision. "White, joint
  ethnicity" moved to "Joint or multiple" and free-text race to "Not given". Every model is refitted. The claims are
  NOT changed.
- 2026-12-28, ceiling fixed before unsealing (nothing sealed was touched). The one ceiling reported as claim 3 is:
  class `finer` in `ceiling.py` (1,000 cells of S's score and a race signal, plus S's own decision), 0.1 points,
  the lenders' own approval count, seed 1, pilot 20%, on 2025 (all states). Other classes, 80% approved, and the ten states
  are secondary. The ratio is reported against the cut F reaches on the same data, as registered, and also
  against the plug-in rule. The exact statement treats applicants as independent draws. The approximate version that
  lets decisions of one lender be related is always shown beside it. Known from open data: it is 15.0% in 2023 and 19.6%
  in 2024 (by lender 24.5% and 33.3%), so the 25% cut of claim 1 is ruled out for this class only if applicants are independent.
- 2026-12-28, after the first 2024 rehearsal (nothing sealed was touched). Two entries:
  1. **How the lender-clustered limit is computed.** A few large lenders make most of the error, so the Student
     degrees of freedom are the number of equal lenders the error is worth, minus one (about 2 to 3), not the number
     their row counts are worth (59). Chosen AFTER seeing the 2024 rehearsal; it makes claim 1 harder to pass. Reason: in 1,000
     redraws of real 2023 lenders with the truth at the limit, the row-count version passed 12.5% of the time and
     this one 6.4%, still slightly above 5%. Rehearsal, 2024: cut 9.2%, lower limit -0.5% by lender and 7.9% for independent
     applicants; accuracy -0.026 points, limit -0.050. **Claim 1 is expected to fail.** It is not changed.
  2. **New secondary claim 4: site-built homes.** Exploratory finding on 2023: three lenders of manufactured homes, with
     7% of applications, move the national result most (without them: S's gap 10.5 -> 6.5 points, F's cut 7.6% -> 22.8%). On
     site-built homes only (89% of applications, known when someone applies), F cut the gap 22.9% for 0.04 points.
     Claim 4 repeats claim 1's two conditions (at least 25%, less than 0.1 points, same tests) on site-built homes, approving as many as the
     lenders did there, with a model F1 whose settings are chosen on 2023 site-built homes. It was suggested by the data, so it is
     labelled as such, and it never replaces claim 1. The ceiling is also reported for site-built homes (secondary).
  Also reported: approvals of Black applicants for manufactured homes. With one national cutoff F approved slightly
  fewer of them than S on the 2023 sample (95 fewer in 15,579), a harm the national average hides.
- 2026-12-28, after simulating the claim 4 test on 2023 (claim 4 not yet scored on 2024, nothing sealed touched):
  1. In 1,000 redraws of real 2023 lenders with the truth at the limit, the cut test on site-built homes passed 8.1% of
     the time (11.3% in a second run) instead of 5%, and the accuracy test 4.5%. One large site-built lender makes half or more of the
     error: with it in the sample the test never passed wrongly, without it 30% of the time. **Added condition:** claim 4
     counts as passed on a test set only if that lender (the one making most of the error on 2023 site-built homes) is in it.
     The same holds for claim 1 and its three manufactured-home lenders: at least two must be in the test set.
     This can only turn a pass into a fail. Presence is checked in code when the set is opened.
  2. One national cutoff is harmful for manufactured homes whichever model is used: lenders approved 23.8% of Black applicants there
     (2023 sample), S with one cutoff 7.2%, F 6.8%. With a separate approval count for each kind of home S approves 24.1% and
     F 25.1%. Results with separate counts are therefore reported next to the national ones for every model, and are the recommended way to
     use any of them.
- 2026-12-28, training years for the final fit (nothing sealed was touched). On open data, S trained on 2018-2022 did worse
  on 2023 than S trained on 2022 alone (log-loss .2615 against .2593, accuracy 0.030 points lower), so refitting on
  2019-2024 as first planned would weaken the baseline. New rule, fixed before the two-year comparison is known: the window
  is the latest one year or the latest two, whichever gives S the lower log-loss on 2023; every model uses the same
  window, ending in 2024. Tree shape and blend weights are those chosen on 2023 and are not re-chosen afterwards.
- 2026-12-28, correction to the entry on separate counts: "the recommended way" was too strong. On a 1M-row 2023 sample,
  separate counts for the two kinds of home, against one national cutoff:
  S accuracy 89.54% -> 88.68%, gap 10.48 -> 11.40 points; F 89.50% -> 88.64%, 9.68 -> 9.94. Black applicants approved for manufactured homes
  S 7.7% -> 24.4%, F 7.0% -> 25.4% (lenders 23.9%); for site-built homes S 89.3% -> 85.5%, F 90.2% -> 86.7% (lenders 83.2%).
  Both ways are reported with this trade-off, and neither is called better. Claims 1 to 4 are unaffected.
- 2026-12-28, models chosen (all on 2023; written before the final models were scored on 2024, nothing sealed was touched):
  - Shape: the best of 10 listed settings by 2023 log-loss (127 leaves, at least 50 rows a leaf). Window: one year (.25876
    against .25929 for two), so the final fit is `recipe.py --train 2024`. S1 = S and N1 = N: training on site-built homes only was a tie.
  - Weights: F 0.20, F1 0.18, N 0.55, the largest cut with at most 0.05 points lost on 2023. F1 gave 22.4% there.
    A weight of 0.24 gave 29.2% for 0.074 points, inside both bars of claim 4 as point estimates. It was NOT adopted: the rule was
    set first. The trade-off curve over weights is reported on the sealed data as a description, not as a claim.
  - 2024 looks so far, all homes: two by the audit and one by the model search, with earlier versions of S, F and N. Site-built: none.
- 2026-12-28, 2024 rehearsal of the final models (trained on 2022; nothing sealed was touched; no setting changes after it):
  - Claim 1 fails: cut 10.3%, at least -0.1% by lender; accuracy -0.039 points, at least -0.074.
  - Claim 4 fails narrowly on the cut: 24.4%, at least 20.8% by lender; accuracy -0.037 points, at least -0.065.
  - `run_sealed.sh` is the whole sealed test. For the ceilings, cells come from open 2023 scored by the final S, race models
    from open 2024. The multipliers still come from a random 20% of the test rows, which are then dropped.
- 2026-12-28, final models frozen (trained on open 2024 only; nothing sealed was downloaded). md5:
  - `S_2024.txt` a8b86ec8b7581b82b977033daca11f9a
  - `F_2024.txt` 76c17bba39c46fdb0f481215764be5cb
  - `N_2024.txt` 58c387e515a89790b7dec1b0056290b8
  - `F1_2024.txt` 5a3a303339845b09d85b262b8225cee0
  - `RF_2024.txt` b26c953c37f961739f8bbe560c1b1334
  - `RN_2024.txt` f43acbaaff285431e09675ca239be96d
  S1 is S and N1 is N. The next step is `run_sealed.sh`, once.

## Outcome (2026-12-29, after the seal was opened)
Claims 1 and 4 failed on both sealed sets: accuracy passed each time, the 25% cut did not. Claim 3's target was missed.
Nothing above was changed after opening. Figures are in `RESULTS.md`.
