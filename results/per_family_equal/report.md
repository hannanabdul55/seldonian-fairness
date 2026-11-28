# Per-family guarantee: equal labels per family at a budget (not registered)

Added 2026-11-16 after an outside review. Clopper-Pearson at delta/K, 1000 runs per entry.

## Mean families resolved (of 7), equal labels per family

| label | tau | 300 | 600 | 1000 | 1500 | 2500 | max P(mis) |
|---|---|---|---|---|---|---|---|
| gated | 0.02 | 0.4 | 0.7 | 0.9 | 6.1 | 6.2 | 0.000 |
| gated | 0.05 | 0.1 | 5.6 | 5.9 | 6.3 | 6.6 | 0.000 |
| gated | 0.1 | 5.7 | 6.0 | 6.0 | 6.1 | 6.3 | 0.003 |
| ungated | 0.02 | 1.8 | 2.3 | 3.1 | 3.9 | 4.6 | 0.008 |
| ungated | 0.05 | 1.0 | 1.9 | 2.1 | 2.6 | 3.2 | 0.019 |
| ungated | 0.1 | 2.6 | 3.4 | 4.4 | 5.0 | 6.0 | 0.000 |

## Primary cell (gated, tau 0.05): P(all 7 resolved) on a fine grid

| labels | uniform | equal |
|---|---|---|
| 2000 | 0.283 | 0.481 |
| 2250 | 0.344 | 0.545 |
| 2500 | 0.401 | 0.610 |
| 2750 | 0.414 | 0.643 |
| 3000 | 0.451 | 0.689 |
| 3250 | 0.496 | 0.723 |
| 3500 | 0.495 | 0.768 |
| 3750 | 0.523 | 0.790 |
| 4000 | 0.563 | 0.841 |
| 4250 | 0.596 | 0.821 |
| 4500 | 0.652 | 0.857 |
| 4750 | 0.658 | 0.885 |
| 5000 | 0.686 | 0.899 |
| 5250 | 0.708 | 0.913 |
| 5500 | 0.741 | 0.919 |
| 5750 | 0.773 | 0.924 |
| 6000 | 0.777 | 0.948 |
| 6250 | 0.775 | 0.959 |
| 6500 | 0.800 | 0.965 |
| 6750 | 0.828 | 0.970 |
| 7000 | 0.841 | 0.969 |

Smallest fine-grid budget with P(all resolved) >= 0.8, U: 6500

Smallest fine-grid budget with P(all resolved) >= 0.8, E: 4000
