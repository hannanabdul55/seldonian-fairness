# Test: ten

616,892 applications, 1,526 lenders (worth 74 of equal size), 549,171 approved by every model.

**Main claim, both tests together: FAIL**

| Test | Result | 95% limit by lender | Limit if applicants are independent | |
|---|---|---|---|---|
| Gap cut at least 25% | 25.5% (4.83 to 3.60 points) | at least 11.3% | at least 13.8% | FAIL |
| Accuracy loss under 0.1 points | -0.038 | at least -0.057 | at least -0.143 | PASS |

Key lenders present: yes (3 of 3 found, 2 needed; 26,970 files).

The lenders' own gap was 9.87 points.

**Claim 4, site-built homes only (secondary, suggested by 2023 data): FAIL**

572,813 applications, 529,251 approved, as many as the lenders approved there.

| Test | Result | 95% limit by lender | Limit if applicants are independent | |
|---|---|---|---|---|
| Gap cut at least 25% | 27.1% (6.64 to 4.84 points) | at least 22.6% | at least 17.9% | FAIL |
| Accuracy loss under 0.1 points | -0.050 | at least -0.076 | at least -0.178 | PASS |

Key lenders present: yes (1 of 1 found, 1 needed; 4,083 files).

Approval by type of home, in %. "One cutoff" is the national one of the main claim; "own count" approves as many as the lenders did for that type.

| Homes | Applicants | Lenders | S, one cutoff | F, one cutoff | S, own count | F, own count |
|---|---|---|---|---|---|---|
| site-built | White | 94.1 | 94.9 | 94.9 | 93.3 | 93.0 |
| site-built | Black | 84.1 | 89.6 | 90.7 | 86.6 | 88.2 |
| manufactured | White | 50.3 | 27.4 | 25.0 | 49.9 | 49.8 |
| manufactured | Black | 29.0 | 8.8 | 8.2 | 29.8 | 30.6 |

Approving the lenders' own number for each kind of home separately, next to one national cutoff. Cuts are against S under the same policy. Values in %, no intervals.

| Model, policy | Gap | Cut | Accuracy | Black, manufactured | White | Black | Hispanic | Asian | Native American | Pacific Islander | Joint or multiple | Not given |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S, national | 4.83 | 0.0 | 91.25 | 8.8 | 90.5 | 85.7 | 84.4 | 93.4 | 64.3 | 83.9 | 90.8 | 86.2 |
| S, separate | 6.59 | 0.0 | 90.61 | 29.8 | 90.4 | 83.8 | 84.5 | 92.7 | 67.8 | 83.3 | 91.6 | 87.2 |
| F, national | 3.60 | 25.5 | 91.21 | 8.2 | 90.3 | 86.7 | 84.8 | 93.4 | 64.1 | 84.1 | 90.5 | 86.3 |
| F, separate | 4.72 | 28.4 | 90.55 | 30.6 | 90.2 | 85.4 | 85.2 | 92.5 | 69.1 | 84.3 | 91.2 | 87.3 |
| N, national | 3.61 | 25.3 | 91.23 | 7.9 | 90.3 | 86.7 | 84.9 | 93.6 | 64.2 | 84.3 | 90.7 | 86.4 |
| N, separate | 5.09 | 22.8 | 90.56 | 29.8 | 90.1 | 85.0 | 85.2 | 92.9 | 68.3 | 84.4 | 91.4 | 87.4 |
| S1, separate | 6.59 | 0.0 | 90.61 | 29.8 | 90.4 | 83.8 | 84.5 | 92.7 | 67.8 | 83.3 | 91.6 | 87.2 |
| F1, separate | 4.83 | 26.7 | 90.56 | 30.6 | 90.2 | 85.4 | 85.1 | 92.5 | 69.1 | 83.9 | 91.2 | 87.3 |

| Group | Applicants | Lenders % | S % | F % | Gained | Lost |
|---|---|---|---|---|---|---|
| White | 371,433 | 91.2 | 90.5 | 90.3 | 1,170 | 1,865 |
| Black | 37,346 | 81.4 | 85.7 | 86.7 | 465 | 75 |
| Hispanic | 70,274 | 83.5 | 84.4 | 84.8 | 532 | 201 |
| Asian | 31,501 | 90.9 | 93.4 | 93.4 | 75 | 70 |
| Native American | 2,844 | 67.1 | 64.3 | 64.1 | 14 | 18 |
| Pacific Islander | 731 | 84.5 | 83.9 | 84.1 | 4 | 2 |
| Joint or multiple | 28,543 | 90.5 | 90.8 | 90.5 | 35 | 118 |
| Not given | 74,220 | 86.6 | 86.2 | 86.3 | 335 | 281 |

Secondary figures; intervals hold together at 95% over all 45 rows (approximately, by lender).

| Figure | Value | Low | High | Unit |
|---|---|---|---|---|
| N minus S: gap | -1.22 | -2.69 | 0.25 | points |
| N minus S: accuracy | -0.02 | -0.07 | 0.02 | points |
| F minus S: Black applicants approved | 390 | -128 | 908 | people |
| F minus S at 80%: gap | -4.98 | -8.58 | -1.39 | points |
| F minus S at 80%: accuracy | -0.10 | -0.18 | -0.02 | points |
| N minus S at 80%: gap | -3.87 | -5.66 | -2.08 | points |
| N minus S at 80%: accuracy | -0.09 | -0.20 | 0.03 | points |
| F minus S at 80%: Black applicants approved | 1,595 | 496 | 2,694 | people |
| F minus S: approval rate, White | -0.19 | -0.46 | 0.08 | points |
| F: approvals beyond what the score predicts, White | 1.17 | 0.11 | 2.23 | points |
| F minus S: approval rate, Black | 1.04 | -0.34 | 2.43 | points |
| F minus S: gap to White, Black | -1.23 | -2.89 | 0.43 | points |
| F: approvals beyond what the score predicts, Black | -5.34 | -7.26 | -3.41 | points |
| F minus S: approval rate, Hispanic | 0.47 | -0.33 | 1.27 | points |
| F minus S: gap to White, Hispanic | -0.66 | -1.73 | 0.41 | points |
| F: approvals beyond what the score predicts, Hispanic | -1.99 | -4.86 | 0.87 | points |
| F minus S: approval rate, Asian | 0.02 | -0.14 | 0.17 | points |
| F minus S: gap to White, Asian | -0.20 | -0.45 | 0.04 | points |
| F: approvals beyond what the score predicts, Asian | -0.59 | -2.00 | 0.82 | points |
| F minus S: approval rate, Native American | -0.14 | -1.01 | 0.73 | points |
| F minus S: gap to White, Native American | -0.05 | -1.05 | 0.96 | points |
| F: approvals beyond what the score predicts, Native American | -3.93 | -54.38 | 46.52 | points |
| F minus S: approval rate, Pacific Islander | 0.27 | -1.15 | 1.70 | points |
| F minus S: gap to White, Pacific Islander | -0.46 | -1.79 | 0.87 | points |
| F: approvals beyond what the score predicts, Pacific Islander | -1.27 | -5.11 | 2.56 | points |
| F minus S: approval rate, Joint or multiple | -0.29 | -0.45 | -0.14 | points |
| F minus S: gap to White, Joint or multiple | 0.10 | -0.15 | 0.36 | points |
| F: approvals beyond what the score predicts, Joint or multiple | -0.06 | -1.31 | 1.19 | points |
| F minus S: approval rate, Not given | 0.07 | -0.07 | 0.21 | points |
| F minus S: gap to White, Not given | -0.26 | -0.58 | 0.06 | points |
| F: approvals beyond what the score predicts, Not given | -0.84 | -3.19 | 1.52 | points |
| F minus S: gap in IA | -1.38 | -2.89 | 0.13 | points |
| F minus S: gap in ID | 0.06 | -0.20 | 0.31 | points |
| F minus S: gap in IL | -1.41 | -3.73 | 0.91 | points |
| F minus S: gap in MN | -1.15 | -1.86 | -0.45 | points |
| F minus S: gap in NM | -0.53 | -3.30 | 2.23 | points |
| F minus S: gap in PA | -1.35 | -3.24 | 0.53 | points |
| F minus S: gap in TN | -0.92 | -2.59 | 0.75 | points |
| F minus S: gap in UT | -0.42 | -2.63 | 1.78 | points |
| F minus S: gap in VT | -0.67 | -2.04 | 0.70 | points |
| F minus S: gap in WI | -1.37 | -4.25 | 1.51 | points |
| F minus S: Black applicants approved, site-built homes, one national cutoff | 400 | -76 | 876 | people |
| F minus S: Black applicants approved, site-built homes, own count | 554 | 331 | 777 | people |
| F minus S: Black applicants approved, manufactured homes, one national cutoff | -10 | -40 | 20 | people |
| F minus S: Black applicants approved, manufactured homes, own count | 15 | -43 | 73 | people |
