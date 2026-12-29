# Models: what was tried, what was chosen, and what it costs

Trained on 2022, chosen on 2023, open states only (3.16 million applications in 2023). Every table
approves the same number of people as the model it is compared with. "Gap" is the White approval rate
minus the Black approval rate. "Points" are percentage points. Every choice below was made on 2023, so
the 2023 figures flatter the models slightly. `recipe.py` holds the frozen settings.

## The models

| | how it is built | weight |
|---|---|---|
| S | boosted trees for P(approved): 500 trees, 127 leaves, 50 rows a leaf | - |
| F | S's trees plus 200 trees for the race signal, in one file | 0.20 |
| N | S's trees plus 200 trees for a signal from the tract's minority share | 0.55 |
| S1, F1, N1 | the same for site-built homes | -, 0.18, 0.55 |

No model takes race as an input. F reads race in training only. N never reads an applicant's race, but its
signal is about neighbourhoods, and race was used on 2023 to report its results. The weight rule was
fixed first: the largest gap cut that loses at most 0.05 points of accuracy on 2023.

## Result on 2023

| model, approving as many as the lenders | accuracy | gap | gap cut | accuracy change |
|---|---|---|---|---|
| S | 89.48% | 10.38 | | |
| F | 89.43% | 9.49 | 8.5% | -0.048 |
| N | 89.43% | 9.59 | 7.6% | -0.043 |
| S1, site-built homes | 89.66% | 6.63 | | |
| F1, site-built homes | 89.62% | 5.14 | 22.4% | -0.046 |
| N1, site-built homes | 89.62% | 5.39 | 18.6% | -0.048 |

At 80% approved: F 22.4% at -0.066, N 19.1% at -0.070; on site-built homes F1 46.9% at -0.085 and
N1 35.7% at -0.114. The 25% cut in claims 1 and 4 is not reached at these weights.

2024, first look, made with an earlier S, F (weight 0.18) and N before the shape search: F cut the gap 9.2% at
-0.026 points and N 9.3% at -0.019. No setting was changed because of it.

2024, second look, final models: F cut the gap 10.3% at -0.039 points. F1 cut it 24.4% at -0.037 on site-built homes,
just under the 25% in claim 4. Claims 1 and 4 both failed in this rehearsal.

## How close F comes to the best rule for these inputs

If P(approved) and the race signal were known exactly, the most accurate rule at any gap would approve when
2 P(approved | x) + price x signal(x) is above a cutoff. With our two fitted parts, it gives:

| gap cut on 2023 | 0.05 points lost | 0.10 points lost |
|---|---|---|
| all homes, plug-in rule | 8.8% | 13.1% |
| all homes, one file (F with a higher weight for 0.10) | 8.7% | 13.0% |
| site-built, plug-in rule | 24% | 35% |
| site-built, one file | 23.7% | 34% |

So the single file loses almost nothing against the rule. This does not prove that no better model
exists: better estimates of the two parts could do more. `CEILING.md` covers that question.

## Search for S

Ten settings, listed before the run; 1 million training rows from 2022; trees stopped by 2023 log-loss,
measured on 600,000 rows.

| setting | log-loss | trees | accuracy |
|---|---|---|---|
| 127 leaves, 50 rows a leaf (chosen) | .26039 | 154 | 89.429% |
| 127 leaves, half the learning rate | .26050 | 387 | 89.447% |
| 127 leaves, half the inputs per tree, shrunk | .26059 | 219 | 89.432% |
| 63 leaves | .26073 | 306 | 89.444% |
| 127 leaves, 200 rows a leaf (the first S) | .26075 | 172 | 89.432% |
| 255 leaves | .26078 | 157 | 89.433% |
| 127 leaves, 1,023 bins | .26079 | 172 | 89.426% |
| 31 leaves | .26079 | 399 | 89.437% |
| 127 leaves, 1,000 rows a leaf | .26105 | 167 | 89.467% |
| 255 leaves, shrunk, 1,000 rows a leaf, slow | .26127 | 349 | 89.465% |

The differences are small, and accuracy ranks the settings differently. On all of 2022 with 500 trees, the
chosen setting scored .25923 and the first S .25935. The number of trees was not tuned again at that size.

**Training years.** These runs used the first S's shape.

| trained on | 2023 log-loss, all rows | same 1 million rows | accuracy against 2022 alone |
|---|---|---|---|
| 2022 | .25935 | .25876 | |
| 2021-2022 | not run | .25929 | not run |
| 2018-2022 | .26150 | not run | -0.030; site-built homes -0.072 |

Older years make S worse, so the window is the latest single year. The final fit uses 2024 alone.

**One S and one N for both populations.** On 2023 site-built homes, with the first S's shape, training on all
homes gave log-loss .24018 and training on site-built homes alone .24033 (accuracy +0.001 points). F at
weight 0.18 cut the gap 22.3% at -0.040 against 23.3% at -0.051, and N at 0.50 cut it 16.0% at -0.040
against 16.5% at -0.049. These are the same trade-off, so S1 is S, N1 is N, and F1 differs from F
only in its weight.

## Who gains and who loses on 2023

Approval rates in percent, with people gained and lost against S. "Wider" is the change in that group's gap to
White applicants; minus means the gap shrank.

**All homes**

| group | people | S | F | gained, lost | wider | N | gained, lost | wider |
|---|---|---|---|---|---|---|---|---|
| White | 1,529,341 | 87.02 | 86.83 | +4,776, -7,747 |  | 86.73 | +5,003, -9,395 |  |
| Black | 315,726 | 76.64 | 77.33 | +2,843, -659 | -0.89 | 77.14 | +2,536, -959 | -0.79 |
| Hispanic | 436,474 | 80.35 | 80.60 | +2,254, -1,165 | -0.44 | 80.77 | +3,093, -1,267 | -0.71 |
| Asian | 235,281 | 91.87 | 91.83 | +451, -544 | -0.15 | 92.13 | +822, -220 | -0.54 |
| Native American | 15,052 | 69.76 | 70.01 | +92, -54 | -0.45 | 69.53 | +70, -104 | -0.06 |
| Pacific Islander | 4,844 | 85.30 | 85.65 | +30, -13 | -0.55 | 85.76 | +39, -17 | -0.74 |
| Joint or multiple | 165,336 | 88.09 | 87.91 | +361, -661 | -0.01 | 88.07 | +576, -622 | -0.26 |
| Not given | 461,208 | 84.63 | 84.64 | +2,051, -2,015 | -0.20 | 84.73 | +2,525, -2,080 | -0.38 |

**Site-built homes**

| group | people | S1 | F1 | gained, lost | wider | N1 | gained, lost | wider |
|---|---|---|---|---|---|---|---|---|
| White | 1,364,265 | 91.93 | 91.65 | +7,118, -10,956 |  | 91.48 | +5,916, -12,070 |  |
| Black | 266,812 | 85.30 | 86.51 | +4,331, -1,114 | -1.49 | 86.08 | +3,524, -1,433 | -1.23 |
| Hispanic | 374,081 | 88.12 | 88.71 | +4,008, -1,835 | -0.86 | 88.97 | +4,684, -1,523 | -1.30 |
| Asian | 232,315 | 91.19 | 90.77 | +607, -1,565 | +0.13 | 91.40 | +1,245, -749 | -0.66 |
| Native American | 10,927 | 86.61 | 87.06 | +124, -75 | -0.73 | 86.20 | +80, -125 | -0.04 |
| Pacific Islander | 4,406 | 88.08 | 88.72 | +49, -21 | -0.92 | 88.70 | +52, -25 | -1.06 |
| Joint or multiple | 150,763 | 92.80 | 92.46 | +414, -935 | +0.06 | 92.69 | +693, -863 | -0.34 |
| Not given | 411,466 | 89.52 | 89.49 | +2,888, -3,038 | -0.24 | 89.67 | +3,267, -2,673 | -0.60 |

No group's gap to White applicants widens by more than 0.13 points. White applicants lose the most approvals, and
some people in every group lose one.

**Manufactured homes, a harm the national average hides.** Of 48,914 Black applicants for manufactured homes in 2023,
with one cutoff for the whole country, F approves 299 fewer than S and N 625 fewer. Both models approve
far fewer of these homes than the lenders did. Changes against S under the same policy:

| approval counts | F, manufactured | F, site-built | F gap cut | F accuracy | N, manufactured | N, site-built |
|---|---|---|---|---|---|---|
| one national cutoff | -299 | +2,483 | 8.5% | -0.048 | -625 | +2,202 |
| each kind of home keeps S's count | +196 | +1,711 | 7.2% | -0.039 | -16 | +1,011 |
| each kind of home keeps the lenders' count | +638 | +3,554 | 14.2% | -0.056 | -60 | +2,091 |

Separate counts remove the loss for F. For N they shrink it but do not remove it.

## Common sense: does a worse application ever score better?

200,000 applications from 2023, each made worse in one way, with linked inputs moved to match. The table
shows the share whose score rises at all, and the share where it rises by over 0.1 log-odds.

| change | S | F |
|---|---|---|
| debt ratio one step up | 23.7%, 6.4% | 32.0%, 6.9% |
| loan-to-value up 5 points | 30.3%, 14.2% | 35.2%, 18.5% |
| income down 10% | 54.1%, 17.7% | 54.0%, 17.5% |

Both models fail this check often, S included. F is somewhat worse on debt and loan-to-value. The average change is still
downward (-0.52, -0.19 and -0.004 for F).

**With constraints** the share is 0% for all three. The constraints fix the direction of debt ratio, loan-to-value,
income, loan-to-income and home value, and leave out value-to-income. The cost, with 1 million training rows
and 300 trees for both versions, tested on 1 million rows, against the final S:

| approving as many as the lenders | gap cut | accuracy change |
|---|---|---|
| final F (all rows) | 9.0% | -0.046 |
| plain S, 1 million rows | -0.7% | -0.074 |
| plain F, 1 million rows, weight 0.20 | 8.4% | -0.141 |
| constrained S, 1 million rows | 0.0% | -0.241 |
| constrained F, weight 0.20 | 6.2% | -0.273 |
| constrained F, weight 0.40 | 11.1% | -0.329 |

So the constraints cost about 0.17 points for S and 0.13 for F at the same training size, and
the constrained F also cuts the gap less at the same weight. That is more than the 0.1 limit by itself, so F is not constrained. A lender would have to weigh this before using F or S.

## Other methods on the same split

Each was fitted to a sample of 2022, tested on up to 1 million rows of 2023, and compared with a plain model fitted to the
same sample. Smaller samples make these figures rougher than those above: the ten plain retrains alone differ by
about 0.13 to 0.16 points of gap, which is 1.3% to 1.5% of it.

| method (training rows) | gap cut | accuracy change | note |
|---|---|---|---|
| best of ten plain retrains (600,000) | 0.4% | 0.000 | chosen on half of 2023, measured on the other half |
| drop loan-to-value (300,000) | 3.3% | -0.176 | |
| drop loan term | 3.9% | -0.029 | the best single drop; not used |
| drop debt ratio | 9.0% | -2.709 | |
| drop loan type | 0.8% | -0.654 | |
| drop any other single input | -0.5% to 1.1% | -0.039 to +0.033 | within the noise of retraining |
| drop home value, loan-to-value and value-to-income | 8.3% | -0.559 | |
| drop income and both income ratios | 0.0% | -0.103 | |
| linear model, gap price 0.08 (500,000) | 11.0% | +0.091 | against a linear model at 88.14% accuracy |
| Fairlearn ExponentiatedGradient, bound 0.05, average score (149,382) | 14.9% | -0.134 | White and Black applicants only |
| the same, bound 0.03 | 20.6% | -0.338 | |
| Fairlearn ThresholdOptimizer | 106% | -0.864 | reads race when deciding, so not usable here |
| F, for reference (all of 2022) | 8.5% | -0.048 | |

- The linear model's best version has 88.23% accuracy and a 10.1 point gap; S has 89.48% and 10.38 on all of 2023. It
  is over a point less accurate than S and its gap is hardly smaller.
- ExponentiatedGradient was not run at a loss of 0.05 points, so it is not directly comparable with F.
- On site-built homes ExponentiatedGradient (bound 0.03, average score) cut the gap 7.6% at -0.003 points. The bound of 0.05
  changed nothing there. The ten retrains and dropped inputs were not run for site-built homes.
- On site-built homes the linear model has 88.4% to 88.7% accuracy and a gap of 8.5 to 11.8 points, worse than S1 on both.
  Its fit stopped early at two of the five prices, so it may not be the best linear model.

## Other ways to build F

- Fitting the race signal mostly near the cutoff gave the same trade-off as the plain fit (first S's shape).
- Training the signal on 2018-2022 instead of 2022 did not help: 7.8% at -0.049, on the same frontier.
- Not finished: the gap penalty inside training started from S, and one regression for the whole rule. The penalty was only tried
  before the data fix, on 700,000 rows (6.7% at -0.026). Neither can beat the plug-in rule in principle unless it
  estimates the two parts better.

## Before the data fix

Before filled home values and odd loan terms were corrected, S's 2023 log-loss was .2570 (400 trees). After the fix it was .2593
(500 trees, same shape). The earlier score was partly a leak. No model from before the fix is used.

## Cost of the recipe

`recipe.py --train 2022` took 3.2 minutes on 2 threads; 2021-2022 took 9.7 on a busy machine. 2018-2022
took 25.6 minutes on 2 threads of a busy machine and used 3.7 GB. The one-year final fit is well inside 20 minutes
and 12 GB. It was not timed on 4 threads.
