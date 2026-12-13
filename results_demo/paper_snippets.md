# Auto-generated numbers for the paper (verify before pasting)

## Table 1 -> Section 6.1

- **HO**: AUC = 0.75 [0.70, 0.80]; F1 = 0.60; r = 0.57 [0.50, 0.63]; time = 18.1 min; U = -28
- **AO**: AUC = 0.79 [0.75, 0.84]; F1 = 0.70; r = 0.63 [0.57, 0.69]; time = 0.9 min; U = 25
- **HAC**: AUC = 0.79 [0.75, 0.84]; F1 = 0.66; r = 0.64 [0.58, 0.70]; time = 3.0 min; U = 8

## Pairwise tests -> Section 6.2 (Holm-corrected)

- HO vs AO: n = 400; DeLong Z = -1.86, p = .187; validity diff = -0.06, Williams t = -1.95, p = .105, q = -0.10; McNemar p = .001
- HO vs HAC: n = 400; DeLong Z = -1.81, p = .187; validity diff = -0.07, Williams t = -2.20, p = .086, q = -0.11; McNemar p = .036
- AO vs HAC: n = 400; DeLong Z = 0.19, p = .853; validity diff = -0.01, Williams t = -0.46, p = .645, q = -0.01; McNemar p = .105

## Fairness -> Section 6.4

- HO / gender / DPD: 0.04 [0.00, 0.11] (BCa)
- HO / gender / EOD: 0.01 [0.00, 0.05] (BCa)
- HO / region / DPD: 0.06 [0.00, 0.15] (BCa)
- HO / region / EOD: 0.04 [0.00, 0.13] (BCa)
- AO / gender / DPD: 0.02 [0.00, 0.06] (BCa)
- AO / gender / EOD: 0.11 [0.01, 0.24] (BCa)
- AO / region / DPD: 0.02 [0.00, 0.08] (BCa)
- AO / region / EOD: 0.04 [0.00, 0.14] (BCa)
- HAC / gender / DPD: 0.02 [0.00, 0.08] (BCa)
- HAC / gender / EOD: 0.07 [0.00, 0.21] (BCa)
- HAC / region / DPD: 0.00 [0.00, 0.00] (BCa)
- HAC / region / EOD: 0.01 [0.00, 0.04] (BCa)

### Paired gap differences

- HO - AO / gender / DPD: +0.02 [-0.05, +0.12] significant=False
- HO - AO / gender / EOD: -0.09 [-0.22, +0.03] significant=False
- HO - AO / region / DPD: +0.03 [-0.06, +0.13] significant=False
- HO - AO / region / EOD: -0.00 [-0.13, +0.10] significant=False
- HO - HAC / gender / DPD: +0.02 [-0.05, +0.12] significant=False
- HO - HAC / gender / EOD: -0.06 [-0.17, +0.03] significant=False
- HO - HAC / region / DPD: +0.06 [-0.01, +0.15] significant=False
- HO - HAC / region / EOD: +0.03 [-0.06, +0.16] significant=False
- AO - HAC / gender / DPD: -0.00 [-0.07, +0.05] significant=False
- AO - HAC / gender / EOD: +0.03 [-0.07, +0.13] significant=False
- AO - HAC / region / DPD: +0.02 [-0.03, +0.10] significant=False
- AO - HAC / region / EOD: +0.03 [-0.04, +0.15] significant=False

## HAC confidence bands -> Section 6.4 / 6.5

| band   |   n |   override_rate |   final_accuracy |   ai_accuracy |   overrides_that_helped |   overrides_that_harmed |   net_accuracy_gain_human_vs_ai |
|:-------|----:|----------------:|-----------------:|--------------:|------------------------:|------------------------:|--------------------------------:|
| low    |  53 |           0.491 |            0.547 |         0.547 |                      13 |                      13 |                           0.000 |
| mid    |  91 |           0.319 |            0.571 |         0.714 |                       8 |                      21 |                          -0.143 |
| high   | 256 |           0.000 |            0.793 |         0.793 |                       0 |                       0 |                           0.000 |

## Inter-rater reliability -> Section 5.3

- {'pipeline': 'HO', 'n_candidates_multi_rated': 400, 'mean_raters_per_candidate': 2.49, 'ICC1_single_rater': 0.40602659437091976, 'ICC1k_average_rater': 0.6298948631083892}

> Replace the synthetic-benchmark language in Sections 4.1, 7.5 and 8 with a description of your REAL data source, sampling, consent and ethics approval.