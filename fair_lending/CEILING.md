# How far could any similar rule cut the gap? The limit and its proof

Code: `ceiling.py`. Checks: `test_ceiling.py`.

## What is claimed
Applicants (inputs X, outcome Y, group G) are independent draws from one population. Everything
below is fixed without looking at the rows the limit is read from: S's scores and the map from X to a
cell come from earlier years; the numbers λ, c, m, s come from a random 20% of the test rows (the
pilot), which are then dropped. (Taken from the earlier year instead, λ and c are out of date
because approval rates drift, and the limit is valid but much looser.)

- **S\*** approves the top scores of S, with the cutoff at which it approves as many people on
  average as the lenders do (or a stated share). Ties are broken by an independent random number.
- **The class** is every rule a = a(cell, S\*'s decision) with values in [0, 1]; a value between 0
  and 1 is a chance of approval. It has 2^(2K) yes/no rules for K cells, S\* itself, every rule that
  overrides S\* in some cells, and every random mixture. (`split=False` drops S\*'s decision.)
- **Allowed rules** approve the same share as S\* and have accuracy at least S\*'s minus ε.
- **The cut** of a rule is 1 − gap(a)/gap(S\*), where gap = P(approve | White) − P(approve | Black).

**Claim.** With probability at least 95% over the test sample, the number `limit` returns is at least
the cut of every allowed rule at once. No large-sample approximation is used, and nothing is assumed
about which rule is best.

## Proof
**1. One rule is enough.** The best cut is attained by some rule a\* in the class. It is set by the
population, not by the sample. If the limit covers a\*'s cut κ\*, it covers every rule's.

**2. Two constraints become one number per person.** With equal shares, accuracy(a) − accuracy(S\*) =
2E[(a − S\*)Y], and E[a − S\*] = 0. So for every λ ≥ 0 and every c an allowed rule has
λE[(a − S\*)(Y − c)] + λε/2 ≥ 0. Write w = 1{White}/pW − 1{Black}/pB, so gap(a) = E[a·w], and
gap(S\*) = E[(S\* − m)w] for any constant m, since E[w] = 0. By definition of κ\*,
E[(S\* − a\*)w] − κ\* E[(S\* − m)w] = 0. Adding the two, for

    D = (a* − S*)·(λ(Y − c) − w) − κ*·(S* − m)·w      we get      E[D] + λε/2 ≥ 0.

Poor choices of λ and c make the limit larger, never wrong.

**3. One mean, one deviation, exact.** Let D ≤ M, and x = sM < 1. For any z ≥ −1,
exp(xz − ψz²) ≤ 1 + xz with ψ = −ln(1 − x) − x (Fan, Grama and Liu 2015, lemma 4.1). Put z = −D/M,
take expectations, use 1 + t ≤ exp(t), multiply over n independent people, and apply Markov's inequality:
with probability at least 1 − δ,

    E[D] ≤ mean of (D + r·D²) + ln(1/δ)/(n·s),      r = s·ψ/x².

The spread enters through D² itself. It is not guessed, and rules that rarely disagree with S\* pay
little. Because a\* is one fixed rule, this is used once: there is no charge for the size of the class.

**4. The unknown rule.** a\* is in the class, so the sample mean of D + rD² at a\* is at most its largest
value over the class. In each cell (and each decision of S\*) that mean is a convex function of a's
value, so the largest value is at a = 0 or 1, and cells are independent: the maximum is a sum of cell
maxima. It needs only counts by cell, S's decision, outcome and group.

**5. What the sample does not tell exactly.** pW, pB and S\*'s cutoff are unknown.
- pW and pB: exact (Clopper-Pearson) intervals, error 0.0005 each. For fixed M the expression in step 4 is a
  largest value of convex functions of (1/pW, 1/pB), so its largest value over the box is at a
  corner. M is the largest possible D over the corners and over κ in [0, 1].
- The cutoff: at S\*'s cutoff E[S\*] = E[Y], so among people where S\* and the lender differ, each
  direction has chance 1/2. An exact sign test gives a range of cutoffs, error 0.001. The limit takes
  the worst cutoff in the range by moving one applicant at a time.

**6. Read off the limit.** For each κ compute U(κ), the upper limit on E[D] + λε/2. If κ = κ\*, then
U(κ\*) ≥ 0 unless one of the events above fails: total 0.001 + 0.0005 + 0.0005 + 0.048 = 0.05. The answer
is the end of the set {κ in [0, 1]: U(κ) ≥ 0}. U is convex in κ, so if U(1) < 0 there is one
crossing; if U(1) ≥ 0 the answer is 1. (If some allowed rule had a cut above 1, mixing it with S\* would
give an allowed rule with a cut of exactly 1, so 1 is then the right answer: "all of the gap".) ∎

## The classes
All use S's decision as well as the cell, so all contain S itself.
- **round** (explainable): about 200 leaves of a tree that may split all 18 model inputs, only at round
  numbers (`ROUND`, e.g. debt-to-income 36, 43, 45, 50; loan-to-value 80, 95, 97).
- **fine**: 20 bins of S's score × 10 bins of a race signal. **finer**: 40 × 25 = 1,000 cells.
- **both**: fine × 4 round-number leaves.

If the scores were perfect, the best rule possible would depend only on the approval chance and
P(Black | x)/pB − P(White | x)/pW, which is why the fine classes use those two.

**The race signal is only used to sort applicants into bins and to grow the round-number tree.** It
is not used as a probability anywhere in the limit, so an error in it cannot break the 95%
statement; it can only make the class poorer. The one place it acts as a chance is `plug_in`, a rule
reported for comparison. An early version squashed it twice (it passed `predict()`, already a
probability, through a sigmoid). The order within each of the two race models was right, but the
order of their difference, and so the bins, was not. Every number here is from after the fix.
Effect of the fix on 2023 at 0.1 points: round 10.0% to 9.6%, fine 12.5% to 12.9%, finer 14.5% to
15.0%, both 14.8% to 15.7%; the plug-in rule 11.5% to 11.6%. On held-out 2022 rows the mean chances
are now 9.7% Black (true 9.7%) and 50.1% White (true 49.9%).

## What it does and does not cover
- **Only the class.** A rule using details finer than the cells is outside it. More cells widen the
  class but loosen the limit, because the best rule in the sample also fits noise.
- **Each ε is its own 95% statement.** The curve is not a joint statement.
- **Lenders.** Decisions by one lender are related, so applicants are not independent draws and
  the exact statement then does not hold as written. Steps 1, 2, 4 and 6 do not need independence: only the
  deviations in steps 3 and 5 change. `cluster_limit` gives a large-sample version in which the
  spread of D is summed by lender. It is approximate: it measures that spread at the sample's
  best rule, and it ignores step 5. An exact version is hopeless here because the largest lenders each hold
  a large part of the data.
- **Drift.** The limit is about the population the test data came from, not other years.

## Results
S is `S_2022.txt` (clean data, fitted on 2022; md5 7ac3118c...). Test 2023: cells fixed on 2021 (2 million rows),
race models on 2022. Test 2024: cells fixed on 2023. 80% of each test year is used for the limit,
about 2.5 million rows. 2024 was looked at once with these settings. S's own gap is 10.4 points in 2023
and 10.7 in 2024.

"Reached by class" is the best cell rule learned on the earlier year; "reached by plug-in" approves on
S's calibrated chance plus the race signal. Both are applied to the test year, and read off the
test-year trade-off curve at exactly the stated accuracy loss, so they are slightly kind to the rule.
The last column is the approximate limit that lets decisions of one lender be related.

### Accuracy loss at most 0.1 points
| year | approved | class | limit | reached by class | reached by plug-in | limit ÷ class | limit ÷ plug-in | by lender, approx. |
|---|---|---|---|---|---|---|---|---|
| 2023 | as lenders | round | **9.6%** | 4.7% | 11.6% | 2.03 | 0.83 | 16.8% |
| 2023 | as lenders | fine | **12.9%** | 10.2% | 11.6% | 1.27 | 1.11 | 21.0% |
| 2023 | as lenders | finer | **15.0%** | 10.1% | 11.6% | 1.48 | 1.29 | 24.5% |
| 2023 | as lenders | both | **15.7%** | 4.6% | 11.6% | 3.43 | 1.35 | 25.7% |
| 2024 | as lenders | round | **14.0%** | 10.0% | 16.8% | 1.40 | 0.83 | 23.5% |
| 2024 | as lenders | fine | **17.2%** | 11.0% | 16.8% | 1.56 | 1.02 | 28.9% |
| 2024 | as lenders | finer | **19.6%** | 15.0% | 16.8% | 1.31 | 1.17 | 33.3% |
| 2024 | as lenders | both | **21.8%** | 16.6% | 16.8% | 1.32 | 1.30 | 36.4% |
| 2023 | 80% | round | **16.5%** | 3.6% | 26.3% | 4.58 | 0.63 | 24.0% |
| 2023 | 80% | fine | **30.4%** | 18.3% | 26.3% | 1.66 | 1.15 | 44.8% |
| 2023 | 80% | finer | **32.9%** | 16.8% | 26.3% | 1.96 | 1.25 | 48.8% |
| 2023 | 80% | both | **33.0%** | 16.5% | 26.3% | 2.00 | 1.25 | 48.6% |
| 2024 | 80% | round | **19.5%** | 12.5% | 32.2% | 1.56 | 0.61 | 27.6% |
| 2024 | 80% | fine | **36.8%** | 28.0% | 32.2% | 1.32 | 1.14 | 52.3% |
| 2024 | 80% | finer | **40.5%** | 29.4% | 32.2% | 1.38 | 1.26 | 58.1% |
| 2024 | 80% | both | **42.4%** | 32.0% | 32.2% | 1.32 | 1.31 | 60.7% |

**round** cannot be compared with the plug-in (its cells do not see S's score, only S's yes or no), so a
ratio below 1 there is not an error.

### The curve, lenders' approval count: limits, and what the plug-in reaches
| accuracy loss, points | 2023 round | 2023 fine | 2023 finer | 2023 plug-in | 2024 round | 2024 fine | 2024 finer | 2024 plug-in |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.0% | 3.3% | 5.7% | 0.0% | 8.8% | 7.6% | 9.7% | 2.7% |
| 0.05 | 7.1% | 9.5% | 11.1% | 7.6% | 11.7% | 13.3% | 15.8% | 12.0% |
| 0.1 | 9.6% | 12.9% | 15.0% | 11.6% | 14.0% | 17.2% | 19.6% | 16.8% |
| 0.2 | 13.9% | 19.2% | 20.9% | 17.8% | 18.2% | 23.9% | 25.9% | 22.9% |
| 0.3 | 17.5% | 24.6% | 25.9% | 22.8% | 22.2% | 29.4% | 30.4% | 27.4% |
| 0.5 | 23.9% | 31.5% | 32.7% | 30.5% | 29.1% | 36.5% | 37.4% | 35.0% |

### What this says
- At 0.1 points and the lenders' count, no rule in the 1,000-cell class can cut the gap by more than 15.0%
  (2023) or 19.6% (2024). **A 25% cut at that accuracy is ruled out for these classes**, if
  applicants are independent. The lender-level version (24.5% and 33.3%) does not rule it out in 2024, and
  barely does in 2023.
- The target ratio of 1.5 is met against the plug-in rule for fine, finer and both. It is not met for every
  class against its own learned cell rule, nor with the lender-level limits (about 2).
- Near zero loss the limits are loose: at 0.05 points the ratio is up to 1.6, and at 0 it means little.
- **Price of richness** (2023, 0.1 points): 200 cells 12.9%, 1,000 cells 15.0%, fine × 8 round-number
  leaves (1,468 cells) 17.1%, 7,134 cells 23.9%. Most of the last rise is noise fitted by the sample
  optimum, so a much richer class cannot be given a useful limit with this method and sample size.
- **Small test sets**: with 320,000 rows the fine limit was 19.6% where 2.5 million rows gave
  12.9%. Expect a loose limit on the ten sealed states.

## Checks
- Known population: the 2023 table itself was made the truth, 1 million rows were drawn with
  replacement 100 times, and the true best cut was solved exactly. Fine: truth 11.4%, mean limit
  14.9%, covered 100 of 100. Round: truth 8.4%, mean limit 11.1%, covered 100 of 100.
  The limit is conservative there: coverage is well above 95%, because the class maximum also fits noise.
- A wrong version, the cut of a rule learned on half the sample and measured on the other half, covered
  9 and 4 of 100.
- `test_ceiling.py`: the same on a made-up population (with and without S's decision in the rule), the
  single-rule deviation alone (at least 95%; about half without the margin), the cutoff scan against brute
  force, and the race signal's calibration.
