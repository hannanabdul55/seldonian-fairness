# Audit of the data and the claims

All figures are from the 41 open states. Models were trained on 2022 and scored on 2023 unless a line
says otherwise. "Gap" is White approval minus Black approval, in points. No sealed file was touched.

## What the gap does and does not mean
- The outcome is the lender's decision. A more "accurate" model copies lenders better. It says nothing
  about who would have repaid.
- A smaller gap means the model approves more Black and fewer White applicants than S does at the same
  total. It does not show that S or any lender discriminated, nor that F is lawful to use.
- Credit score, savings, job history and lenders' overlays are not in public HMDA. The part of the gap
  the inputs do not explain may come from these, from unequal treatment, or from both. We cannot tell.
- With equal approval counts, every extra approval in one group is a lost approval in another.
- An accuracy limit of 0.1 points allows about 1,600 more wrong approvals and 1,600 more wrong
  denials in 3.2 million files.

## Leaks found
1. **Filled home values (fixed).** HMDA gives home values as the middle of a $10,000 band. The old
   file filled blanks with odd amounts, so the digits marked the blank: 58% of such rows were denied.
2. **Exact loan term (fixed on suspicion, not proven to be set after the decision).** At one large
   manufactured-home lender 276-month files were 93% denied and 300-month files 60%. At another, terms
   such as 261 or 272 months were 4% to 11% denied, against 81% at 300. Terms are now snapped to 60, 120, 180,
   240, 300 or 360. The exact term was worth 0.031 points of accuracy and 0.0017 of AUC.

| 600,000 rows a year, one fit each | Old files | Both fixed |
|---|---|---|
| S: AUC, accuracy | .8563, 89.37% | .8551, 89.35% |
| S: gap | 10.28 | 10.17 |
| F (penalty .04): cut, accuracy change | 7.0%, -0.032 | 5.6%, -0.009 |

Neither leak drove the results. Differences this small are partly fitting noise.

## Leak test on the rebuilt 2023 file
- Exact digits: no filled home value, income, debt ratio or term is recognisable by its value. A few blanks
  remain recognisable by a ratio: 397 of 57,514 through loan-to-value, 1,323 through value-to-income and
  1,819 of 42,254 through loan-to-income.
- Combinations: I blanked 20% of complete rows at random, filled them as `prep.py` does, and trained a
  model to spot them. AUC (0.5 = hidden): home value .59, term .54, debt ratio .67, income .71. So filled
  incomes and debt ratios are partly visible, because each is drawn without looking at the other.
- Does that help predict approval? Adding the spotters' scores changed AUC by -.0004 and accuracy by
  +0.009 points: no sign of it. True blank flags would add .0128 and 0.70 points, so the flags must
  stay out. Blanks are still denied more than S expects (home value 21 points, debt ratio 26).
- **Suggested, not done:** fill income and debt ratio from rows that also match on the other one. In a trial on
  500,000 complete rows this hid them better (income .71 to .63, debt ratio .67 to .57). The gain would be small.

## Leaks and gaps that cannot be fixed with public data
- **Final against requested terms.** For approved loans HMDA generally holds the final amount and the value
  relied on; for denials it holds what was asked for. Loan amount, home value and all ratios built on them can
  therefore carry traces of the decision. All models share this, so it blurs claims about any of them.
- **Withdrawn and incomplete files are left out.** In four states checked (GA, AL, NJ, OH, 2023) 14% to 22% of
  files were withdrawn and 2% to 8% incomplete, and more Black than White files were withdrawn in all
  four. Counting incomplete files as denials moves the gap from 11.5 to 11.1 (GA), 17.6 to 18.0 (AL),
  10.3 to 10.6 (NJ) and 7.3 to 7.0 (OH). The claims hold only for files that got a decision.
- **Preapproval.** Files that asked for preapproval (5%) are never denied here, because those denials have a
  code of their own (7) that is not downloaded. There are few. Without these files the lenders' gap is
  14.6, not 14.3. Preapproval is not an input.
- **Exempt lenders** (2.4% of rows, 9% denied) are dropped: the results say nothing about them. So are
  credit lines (2%) and business loans (6%).
- **Repeats.** 0.5% of rows match another row at the same lender on tract, race, ethnicity, age, income,
  loan and value. 11% match another row on tract, race, ethnicity, age and income, so some people
  probably applied more than once. Clustering by lender does not cover one person at two lenders.
- **Manufactured-home codes and channel** come from the application. They partly name the lender: five
  lenders hold most manufactured homes. Without them and term, S loses about 0.06 points of accuracy.

## Group coding
Checked against the CFPB page on derived fields. "Black" is the derived race: a Black applicant with no White
co-applicant, any ethnicity. A Black-White couple is "Joint" and outside the main gap. "White" is
non-Hispanic White. Two errors are fixed: White with Joint ethnicity (68,000 rows) was "Not given", and
free-text race was "Joint or multiple". Hispanic overrides Native American, so about a third of Native
American files count as Hispanic. None of this touches the White-Black claims.

## Counts and accuracy
Approved means action 1 or 2, so an offer the applicant turned down counts as approved. Every model
approves exactly as many people as the lenders did; ties are random. Accuracy is the share of files where
model and lender agree. Using the test set's own approval count is allowed by the registration, but a
real lender would not know it in advance.

## Why the early cut of 26% to 38% shrank
Complete rows means rows with a reported loan-to-value. That is mostly a filter on lenders: 71 lenders
almost never report it. They make 159,000 of the 302,000 blank rows, 97% manufactured homes, and hold 22%
of all denials. The filter removes 9.5% of rows but 36% of denials. The five largest manufactured-home
lenders alone have 7.5% of files and 35% of denials.

| Files (S and penalty .04, 600,000 rows) | Approved | Lenders' gap | S gap | Cut | Accuracy change |
|---|---|---|---|---|---|
| All | 85.1% | 14.3 | 10.3 | 6.5% | -0.028 |
| No loan term | 85.1% | 14.3 | 9.9 | 5.3% | -0.014 |
| No term, manufactured-home codes or channel | 85.1% | 14.3 | 9.7 | 5.7% | -0.039 |
| Complete rows, rebuilt loan-to-value | 89.5% | 10.5 | 6.3 | 24.5% | -0.046 |
| Complete rows, reported loan-to-value | 89.5% | 10.5 | 7.7 | 22.6% | -0.002 |
| No manufactured homes | 90.5% | 10.0 | 6.6 | 23.3% | -0.050 |
| No manufactured homes, complete rows | 90.8% | 9.9 | 6.5 | 24.6% | -0.062 |

These rows used old files with home values rounded but exact terms kept, except where term is dropped.
Leaving out manufactured homes brings back most of the early cut, so the loss is mostly about them: their
denials are easy to predict, and moving them costs accuracy. A result limited to site-built homes
would be a new claim, not a rescue of claim 1.

## Where the lenders' own gap comes from (2023, White and Black files)
"Explained" means a model trained on White files only and applied to everyone. "Within lender" compares
applicants of the same lender, weighted by where Black applicants apply.

| Files | Gap | Explained by inputs | Not explained | Not explained, within lender | Raw, within lender | Raw, between lenders |
|---|---|---|---|---|---|---|
| All | 14.4 | 8.6 | 5.9 | 5.4 | 10.0 | 4.5 |
| Site-built | 10.0 | 4.3 | 5.7 | 5.3 | 9.5 | 0.5 |
| Manufactured | 24.8 | 18.3 | 6.4 | 5.4 | 12.7 | 12.1 |

About 60% of the gap goes with the inputs. The rest is almost all inside the same lender. That is a
reason to look at those lenders' files, not proof of unequal treatment: credit score is missing here.

## Manufactured homes: the finding and the harm
**Finding.** Three large lenders of manufactured homes, with about 7% of files, decide the national result. On an
800,000-row sample of 2023, with models trained on 2022, F cuts the gap 7.6% over all files (limit -0.3%)
and 22.7% on site-built homes alone (limit 17.3%, accuracy -0.046 points, limit -0.069). So F
does not pass the 25% test there either. This was found by looking at 2023, so it needs new data.

**Harm.** The national averages hide what one shared cutoff does to people buying manufactured homes. Approval, in %:

| Homes, applicants | Lenders | S, one cutoff | F, one cutoff | S, own count | F, own count |
|---|---|---|---|---|---|
| Site-built, White | 93.1 | 94.4 | 94.5 | 92.0 | 91.7 |
| Site-built, Black | 83.2 | 89.3 | 90.1 | 85.3 | 86.5 |
| Manufactured, White | 48.8 | 26.0 | 23.8 | 48.6 | 48.4 |
| Manufactured, Black | 23.8 | 7.2 | 6.8 | 24.1 | 25.1 |

- Lenders approved 23.8% of 12,231 Black applicants for manufactured homes. With one national cutoff S would approve 7.2%
  and F 6.8%. That is about 2,030 fewer people under S and 2,080 under F. Any model with one cutoff
  does this: it moves approvals from manufactured to site-built homes.
- F makes it slightly worse: 51 fewer Black approvals than S for manufactured homes, while it adds 550 for
  site-built ones. The 51 is within its error by lender (-373 to 271).
- With a separate count for each type of home, F approves 125 more Black applicants than S for manufactured
  homes and 823 more for site-built ones, and nobody is moved between types. That is 948 against 499
  with one cutoff.
- **Separate counts are not free.** On the same sample they lower S's agreement with lenders from 89.44% to 88.58%
  and raise the total gap from 10.30 to 11.34 points (F: 89.40% to 88.55%, 9.51 to 9.87). Black approvals over all homes
  go from 76.7% to 75.9% for S and from 77.3% to 77.1% for F. F's cut against S is then 12.9%. So neither policy
  is best on every count, and both are reported.
- The claim about a smaller national gap must not be quoted without this table.

## Is the test itself honest?
Three things were checked: made-up test sets with lender effects, real lenders redrawn, and a rehearsal on
2024. In the first two the truth sits exactly at the limit, so a claim should pass at most 5% of the time.

**Made-up sets** (`simulate.py`, 2,000 sets for each row, lenders of very unequal size):

| Test set | Cut test | Accuracy test | Cut, lenders ignored | Accuracy, lenders ignored |
|---|---|---|---|---|
| 300 lenders, applicants independent | 5.2% | 4.8% | 5.4% | 4.9% |
| 100 lenders | 3.7% | 3.9% | 26.3% | 7.5% |
| 300 lenders | 4.7% | 4.8% | 29.4% | 8.6% |
| 1,000 lenders | 4.3% | 5.6% | 30.0% | 9.0% |

The limit for independent applicants passed 0.9% of the time or less in these rows. Each figure is uncertain by about 0.5
points (2,000 sets). These made-up lenders are less extreme than the real ones below.

**Real lenders redrawn** (2023, 200,000 files, 2,244 lenders, 1,000 draws). The accuracy test passed 0.6%
of the time. The cut test passed 6.4%, slightly too often. All of those passes came from draws holding at
most one of three large manufactured-home lenders; with two or three of them it never passed. So
the cut test is safe on a test set that contains them, and not proven safe on one that does not. Check
that each sealed set has at least two large lenders of manufactured homes that approve under half of their files
(`lenders_that_move_it_most` in the output of `evaluate.py` shows the type, size and approval rate).

**Why those three matter.** They approve 27% to 45% of their files. Leaving one out moves the cutoff shared
by everyone. On an 800,000-row sample of 2023 the cut goes from 7.6% to 11.6%, 9.4% or 10.9% without
each one; refitting the cutoffs without each lender agrees with the formula. They carry about 80% of the
error in the gap change. The standard error of the cut test is about 9% of S's gap, so F would need a cut
of very roughly 55%, not 25%, to pass claim 1 by lender. That is a limit of the test, on top of the small cut.

**Site-built homes alone (claim 4, suggested by 2023 data).** Leaving out the three lenders above does not
settle it. In 1,000 redraws of site-built files (300,000 rows) the cut test passed **8.1%** of the time, and the
accuracy test 4.5%. A second run (250,000 rows, 1,000 draws) gave 11.3% for the cut. One large lender of site-built
homes, which approves about 76% of its files, makes half or more of the error. When it was drawn once or twice the
test never passed; when it was missing it passed 30% of the time. So claim 4's cut test is safe only
if that lender is in the test set. The claimed error of the cut is 2.4 points against a real spread of 2.5.

**Condition added for this reason.** `evaluate.py` turns a pass into a fail unless the lenders that carry the error on
2023 data are in the test set: two of the three for the main claim, the one site-built lender for claim 4. The list
holds identifiers, so it is kept outside the repository. "Present" means at least one file; the number of files
is printed, because a lender with a handful of files would meet the rule without making the test safe.

**Choices made here that the registration does not spell out** (the first is now in its Changes section):
- Student's degrees of freedom for the main claims come from how many lenders the error is worth (about 3),
  not how many the rows are worth (59). The row count passed 12.5% of the redrawn sets. This was
  chosen after the first 2024 look; it makes passing harder. Secondary rows use a milder correction and
  are approximate.
- The error allows for the cutoff being estimated. Without that, the standard error would look five times
  smaller (0.07 points instead of 0.35 on the 2023 sample) and the claim would look far more certain than it is.

The limit for independent applicants also pays for the unknown cutoff. It ignores lenders, so it is not a
substitute for the clustered limit.

## Rehearsal on 2024
Models trained on 2022 only. 2024 was scored twice with the same S and F: once to test the code, once to add N
and a tighter limit for independent applicants. The degrees-of-freedom rule changed after the first look (above).
Claim 4, separate counts and the lender condition have not been scored on 2024.

- **Main claim: FAIL.** Cut 9.2% (10.65 to 9.67 points), at least -0.5% by lender and 7.8% for independent
  applicants. Accuracy -0.026 points, at least -0.050 by lender and -0.062 for independent applicants, so that half passes.
- 2,324 more Black applicants approved, out of 305,219 (interval by lender -2,983 to 7,631). F approves 2,965 whom S
  refuses and refuses 641 whom S approves. White approvals fall by 3,317.
- N: gap 0.99 points smaller than S, accuracy -0.02 points. Neither differs from zero by lender.
- At 80% approved, F cuts 22.6% and N 20.3%, for 0.04 and 0.06 points of accuracy.
- No group's gap to White applicants widened by more than 0.5 points.
- Calibration: at the same score, lenders approved Black applicants 3.5 points less often than all applicants for S,
  and 4.4 points less often for F. So neither score means the same thing for both groups.
