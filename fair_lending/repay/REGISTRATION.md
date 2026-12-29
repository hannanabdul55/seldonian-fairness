# Repayment test: written before the data was downloaded

Date: 2026-12-29. Data: National Survey of Mortgage Originations public use file, version of
27 May 2026 (FHFA and CFPB): 62,359 loans opened 2013 to 2024, paid or missed through September 2025.
Only the published documentation had been read when this was committed. That includes overall counts
of race and of late payments, but no figure that combines the two.

## Question
Every loan in the file was made. Suppose a stricter lender kept only the safest nine in ten. Does a
fairer ranking keep Black and White borrowers more equally, with about as many defaults? The file has
no applicants who were turned down, so it cannot say who among them would have repaid.

## Definitions
- **Default:** ever 90 days late or worse (status 3, 4, 5, 6, 8 or 9) at any quarter end. A loan
  that closed or left the records without that counts as no default.
- **Black, White:** the respondent's own answer, one race only, not Hispanic. Other groups are
  reported: Hispanic of any race, Asian, all others.
- **Kept:** the 90% of loans, by survey weight, that a model ranks safest.
- **Gap:** share of White borrowers' loans kept minus share of Black borrowers' loans kept.
- All figures use the survey weights.

## Models
Inputs are what a lender knows at application (`FEATURES` in `data.py`). Not inputs: race, ethnicity,
sex, age, marital status, neighborhood, the interest rate given, or anything after the loan opened.
- **S**, the standard model: chance of default, the mean of a spline logistic regression and a
  gradient-boosted model that may not score a worse application better.
- **F**, the fair model: ranks by -(chance of default) + m x (race signal). The signal is
  P(Black | inputs)/P(Black) - P(White | inputs)/P(White), learned in training. Nobody's race is read
  when a loan is scored. For known chances this ranking has the smallest gap for its number of defaults.

## Open and sealed loans
A hash of the loan number puts 30% in the open part and 70% in the sealed part (`data.py`), which also
writes sealed race and outcomes to a separate file. The open part chooses the settings of S and the
signal, and m: the smallest value on the grid whose cross-fitted cut on the open part is at least 33%.
Everything is then committed. The sealed part is opened once. Its loans are scored in five folds, each
by models trained on the open part and the other four folds, with the settings and m unchanged.
Sealing here is by procedure: both parts arrive in one download.

## Main claim: both must hold on the sealed loans, one-sided 95% each
1. F's gap is at least 25% smaller than S's.
2. F's kept loans have less than 5% more defaults than S's (weighted count, a ratio below 1.05).
Limits come from 4,000 bootstrap draws of loans, with the cutoffs reset in each draw and the fitted
models held fixed. A miss is reported as a miss, with the figures.

## Also reported, not tested
Keeping 80%; home purchases only; no weights; counting forbearance as default; gains, losses and defaults
for every group; default rates of loans swapped in and out; whether Black and White borrowers with the
same score default equally often; how S compares with ranking by credit score alone; how often a worse
application scores better.

## Added after the open loans were studied, before the sealed ones were opened
The open part has 18,406 loans, 1,172 of them to Black borrowers, and 287 defaults. The rules above gave
m = 0.0224. The open loans suggest the main claim will probably fail: at that setting the gap falls about
a third, with 5% to 10% more defaults. The main claim stays as written.

They also show S has a wider gap than ranking by the lowest credit score on the loan (about 18 points
against 11) with about 18% fewer defaults. So a second claim is added, suggested by the open loans:
**F2, the fair model at m2, against credit score alone:** a gap at least 25% smaller, and less than 5% more
defaults, one-sided 95% each, 90% kept. m2 is the setting with the best estimated chance of passing on
the open loans (`choose2.py`): m2 = 0.030. That chance is well below a half. It does not replace the main claim, and
credit score alone is a simple rule, not what most lenders do.

`final.py` was changed to add this claim, the trade-off curve, and errors for the same-score check.
