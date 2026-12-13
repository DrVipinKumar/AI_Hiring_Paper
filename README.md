# Hiring-pipeline simulation and analysis toolkit

Code behind the paper _"Human-AI Collaborative Hiring: A Simulation Study of Human-Only, AI-Only, and Human-AI
Employee Selection on Accuracy, Fairness, Efficiency, and Decision Quality"_.

Every number, table and figure in the paper is produced by this code. Nothing in the manuscript is typed by hand.

## Quick start

    pip install -r requirements.txt
    python test_metrics.py            # checks the statistics against independent implementations
    python run_all.py                 # primary run + 50 replications + 5x5 sensitivity grid (about 2-3 min)
    python make_paper_figures.py      # figures -> results_paper/figs
    python build_paper.py             # manuscript -> results_paper/Human-AI_Hiring_Simulation_Paper.docx
    python check_dois.py              # needs internet: checks every reference DOI against Crossref

## Files

| file                                                                  | purpose                                                                                                                |
| --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| simulate_study.py                                                     | simulation engine. ALL assumptions are in `class Params`. Pipelines: HO, AO, AO_NoText, HAC, three HAC ablations, RAND |
| analyze_hiring.py                                                     | metrics, tests, efficiency model, regressions, hypothesis verdicts. Also works on a REAL data CSV (schema below)       |
| run_all.py                                                            | runs everything and writes results_paper/                                                                              |
| make_paper_figures.py, build_paper.py, paper_lib.py, paper_part1-4.py | figures and manuscript writer                                                                                          |
| check_dois.py, refs_keyed.json                                        | the 42 references (refs_extended_72.json keeps the 30 optional extras, unused) and DOI verifier                        |
| results_paper/                                                        | simulated candidates, SIMULATED reviewer profiles and session log, parameters, all tables (CSV), figures               |

## What the analysis computes

AUC (DeLong CI), F1, validity r (Fisher-z CI), DeLong / Williams / McNemar tests with Holm correction, DPD and EOD with BCa
bootstrap CIs and paired gap differences, efficiency (reviewer minutes **summed over reviewers**, cost per candidate,
cost per hire = total cost / hires, cost per good hire), HAC override analysis by confidence band, two GEE regressions
(coefficient, SE, z, p, CI, odds ratio), threshold sensitivity, ICC, and computed verdicts for H1-H4.

## Using real data instead of the simulation

One CSV, long format, one row per candidate x pipeline x reviewer-or-model (see data_template.csv):
candidate_id, pipeline, decision (0/1), quality_label (0/1, same for a candidate in every row), protected-attribute columns,
and optionally score, quality_score, time_minutes, reviewer_id, ai_decision, ai_confidence.

    python analyze_hiring.py --data real.csv --outdir results_real --pipelines HO AO HAC --group-cols gender region --n-boot 10000

Now re-written the paper using the real data.
