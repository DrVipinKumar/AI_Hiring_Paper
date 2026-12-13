# Auto-generated numbers for the paper (verify before pasting)

## Table 1 -> Section 6.1

- **HO**: AUC = 0.69 [0.67, 0.72]; F1 = 0.58; r = 0.39 [0.35, 0.43]; reviewer time = 30.7 min/candidate; U = -34
- **AO**: AUC = 0.70 [0.67, 0.72]; F1 = 0.52; r = 0.40 [0.36, 0.43]; reviewer time = 0.0 min/candidate; U = 2
- **HAC**: AUC = 0.71 [0.68, 0.73]; F1 = 0.57; r = 0.41 [0.38, 0.45]; reviewer time = 13.1 min/candidate; U = -8
- **AO_NoText**: AUC = 0.67 [0.65, 0.70]; F1 = 0.48; r = 0.35 [0.31, 0.39]; reviewer time = 0.0 min/candidate; U = -26
- **HAC_AlwaysShow**: AUC = 0.71 [0.68, 0.73]; F1 = 0.55; r = 0.42 [0.38, 0.46]; reviewer time = 2.2 min/candidate; U = -4
- **HAC_NoConsult**: AUC = 0.70 [0.68, 0.73]; F1 = 0.55; r = 0.41 [0.37, 0.44]; reviewer time = 9.4 min/candidate; U = -33
- **HAC_NoIndep**: AUC = 0.71 [0.68, 0.73]; F1 = 0.57; r = 0.42 [0.38, 0.45]; reviewer time = 9.0 min/candidate; U = 20
- **RAND**: AUC = 0.50 [0.48, 0.53]; F1 = 0.45; r = 0.00 [-0.04, 0.05]; reviewer time = 0.0 min/candidate; U = -333

## Pairwise tests -> Section 6.2 (Holm-corrected)

- HO vs AO: n = 2000; DeLong Z = -0.42, p = .671; validity diff = -0.01, Williams t = -0.41, p = .685, q = -0.01; McNemar p = 1.000
- HO vs HAC: n = 2000; DeLong Z = -2.50, p = .037; validity diff = -0.02, Williams t = -2.58, p = .029, q = -0.03; McNemar p = 1.000
- AO vs HAC: n = 2000; DeLong Z = -1.17, p = .487; validity diff = -0.02, Williams t = -1.25, p = .420, q = -0.02; McNemar p = 1.000

## Fairness -> Section 6.4

- HO / gender / DPD: 0.06 [0.02, 0.10] (BCa)
- HO / gender / EOD: 0.04 [0.00, 0.11] (BCa)
- HO / region / DPD: 0.11 [0.07, 0.15] (BCa)
- HO / region / EOD: 0.08 [0.01, 0.14] (BCa)
- AO / gender / DPD: 0.06 [0.02, 0.10] (BCa)
- AO / gender / EOD: 0.04 [0.00, 0.12] (BCa)
- AO / region / DPD: 0.05 [0.01, 0.09] (BCa)
- AO / region / EOD: 0.08 [0.01, 0.15] (BCa)
- HAC / gender / DPD: 0.06 [0.02, 0.11] (BCa)
- HAC / gender / EOD: 0.05 [0.00, 0.12] (BCa)
- HAC / region / DPD: 0.09 [0.05, 0.13] (BCa)
- HAC / region / EOD: 0.07 [0.01, 0.13] (BCa)
- AO_NoText / gender / DPD: 0.03 [0.00, 0.06] (BCa)
- AO_NoText / gender / EOD: 0.00 [0.00, 0.00] (BCa)
- AO_NoText / region / DPD: 0.00 [0.00, 0.00] (BCa)
- AO_NoText / region / EOD: 0.01 [0.00, 0.03] (BCa)
- HAC_AlwaysShow / gender / DPD: 0.06 [0.02, 0.10] (BCa)
- HAC_AlwaysShow / gender / EOD: 0.05 [0.00, 0.12] (BCa)
- HAC_AlwaysShow / region / DPD: 0.09 [0.05, 0.13] (BCa)
- HAC_AlwaysShow / region / EOD: 0.08 [0.01, 0.15] (BCa)
- HAC_NoConsult / gender / DPD: 0.06 [0.02, 0.10] (BCa)
- HAC_NoConsult / gender / EOD: 0.05 [0.00, 0.12] (BCa)
- HAC_NoConsult / region / DPD: 0.09 [0.05, 0.13] (BCa)
- HAC_NoConsult / region / EOD: 0.07 [0.01, 0.14] (BCa)
- HAC_NoIndep / gender / DPD: 0.06 [0.02, 0.11] (BCa)
- HAC_NoIndep / gender / EOD: 0.04 [0.00, 0.11] (BCa)
- HAC_NoIndep / region / DPD: 0.09 [0.05, 0.13] (BCa)
- HAC_NoIndep / region / EOD: 0.07 [0.01, 0.14] (BCa)
- RAND / gender / DPD: 0.00 [0.00, 0.01] (BCa)
- RAND / gender / EOD: 0.01 [0.00, 0.04] (BCa)
- RAND / region / DPD: 0.01 [0.00, 0.04] (BCa)
- RAND / region / EOD: 0.02 [0.00, 0.08] (BCa)

### Paired gap differences

- HO - AO / gender / DPD: -0.00 [-0.05, +0.04] significant=False
- HO - AO / gender / EOD: -0.00 [-0.07, +0.06] significant=False
- HO - AO / region / DPD: +0.05 [+0.01, +0.10] significant=True
- HO - AO / region / EOD: -0.00 [-0.08, +0.07] significant=False
- HO - HAC / gender / DPD: -0.01 [-0.03, +0.02] significant=False
- HO - HAC / gender / EOD: -0.01 [-0.06, +0.03] significant=False
- HO - HAC / region / DPD: +0.02 [-0.01, +0.04] significant=False
- HO - HAC / region / EOD: +0.01 [-0.04, +0.06] significant=False
- AO - HAC / gender / DPD: -0.01 [-0.04, +0.03] significant=False
- AO - HAC / gender / EOD: -0.01 [-0.07, +0.05] significant=False
- AO - HAC / region / DPD: -0.04 [-0.08, +0.00] significant=False
- AO - HAC / region / EOD: +0.01 [-0.05, +0.08] significant=False

## HAC confidence bands -> Section 6.4 / 6.5

| band   |   n |   override_rate |   final_accuracy |   ai_accuracy |   mean_value_added |   overrides_that_helped |   overrides_that_harmed |   net_accuracy_gain_human_vs_ai |
|:-------|----:|----------------:|-----------------:|--------------:|-------------------:|------------------------:|------------------------:|--------------------------------:|
| low    | 539 |           0.440 |            0.583 |         0.525 |              0.058 |                     134 |                     103 |                           0.058 |
| mid    | 763 |           0.218 |            0.637 |         0.658 |             -0.021 |                      75 |                      91 |                          -0.021 |
| high   | 698 |           0.001 |            0.771 |         0.769 |              0.001 |                       1 |                       0 |                           0.001 |

> Replace the synthetic-benchmark language in Sections 4.1, 7.5 and 8 with a description of your REAL data source, sampling, consent and ethics approval.