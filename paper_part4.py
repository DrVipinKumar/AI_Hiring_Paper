# -*- coding: utf-8 -*-
exec(open("paper_part3.py", encoding="utf-8").read())
import platform

# ============================================================ 7 Discussion
H1("7. Discussion")
H2("7.1 Main findings")
P(f"Three results stand out. First, the efficiency result is large and follows directly from the assumptions: routing review by model confidence cuts reviewer time by "
  f"{t1.loc[HC,'time_saving_vs_ref_pct']:.0f}% relative to double review by humans. Second, the accuracy result is small. HAC is ahead of both other pipelines in the point estimates, and "
  f"the advantage over HO is significant, but the advantage over AO is not, and the AUC differences are around one percentage point. Third, the fairness result is mixed. "
  f"Adding reviewers to the model did not reduce the gender gap, and on region it produced a gap between those of the two parts. A reader looking for a single winner will not find one: "
  f"AO is fastest and has the smallest regional gap, HAC is narrowly the most accurate, and HO is slowest, least accurate and has the largest regional gap. "
  f"The three pipelines are almost identical on gender gaps and on the share of correct hire decisions.", align="justify")
H2("7.2 Relation to earlier work")
P(f"The finding that adding a human to an automated decision does not reliably improve accuracy agrees with studies in other domains {C('green','sele')}, and the small accuracy gain over AO is consistent with "
  f"the long-standing result that simple statistical rules are hard to beat by clinical judgment {C('dawes')}. The fairness pattern agrees with the view that human decisions are a biased baseline "
  f"{C('bertrand')} and that a model's disparity depends on the features and labels it is given {C('raghavan')}. The drop in the model's gaps when the text feature is removed is a simulated "
  f"instance of the proxy problem described in audits of hiring systems {C('sanchez','kochling20')}.", align="justify")
H2("7.3 Why the protocol steps did not help here")
P(f"In the simulation, a reviewer's final judgment is a weighted average of the model score and the reviewer's own independent signal. Both are noisy readings of the same underlying ability, so any "
  f"sensible averaging helps, whatever the order of events. The independent-first step and the second reviewer would matter only if showing the model first changed how people think, "
  f"for example by anchoring them or by reducing their effort. The simulation represents anchoring only through the fixed weights in Table {TN['params']} and does not model effort, confirmation bias or loss of "
  f"diversity {C('fugener21')}. The ablation result should therefore be read narrowly: if a protocol only changes the weights, its extra steps are not worth their reviewer time. "
  f"It does not show that forcing people to judge first has no value in practice; whether it does so is a question for experiments with real participants.", align="justify")
_sav = {b: tb.loc[b,"size"]/len(hac)*(mins[H]-tb.loc[b,"mean"]) for b in ["high","mid","low"]}
_hi_sav = _sav["high"]/sum(_sav.values())
H2("7.4 Implications")
P(f"Four points follow for people designing a human\u2013AI hiring process, each conditional on the assumptions above. (1) Do not treat human review as a fairness remedy. In this simulation, "
  f"reviewers' bias passes straight into the final decision, so fairness has to be measured for the model, the reviewers and the combination separately. (2) Audit proxy features. "
  f"Removing one biased input removed the model's gaps at a cost of {f(auc[A]-auc['AO_NoText'])} AUC, a trade that real teams can test with their own data. (3) Use confidence to decide where "
  f"human time goes. About {pct(_hi_sav,0)} of the time saving comes from not double-reviewing high-confidence cases ({pct(share['high'],0)} of candidates here), and the low band is where human review showed its largest "
  f"gain. (4) Log independent and final judgments, so that the value added by human review can be measured, as we do in Tables {TN['bands']} to {TN['gee2']}. Applicants also care about how such processes are explained "
  f"and justified {C('lavanchy','mirowska')}, which this study does not address.", align="justify")
H2("7.5 Generalizability")
P("The qualitative pattern (a combined pipeline mixes the biases of its parts; routing by confidence saves reviewer time; small accuracy gains) may carry over to other settings where a model and a human each "
  "see part of the picture. The numbers will not. Effect sizes depend on the assumed correlations, bias sizes, reviewer weights and time costs, and the sensitivity analysis shows that the fairness "
  "conclusions can reverse inside a plausible range. Any organization considering a similar design should estimate these quantities from its own data before relying on the pattern.", align="justify")

# ============================================================ 8 Limitations
H1("8. Limitations and Ethical Considerations")
P("Simulated evidence. All findings follow from assumptions about candidates, bias, reviewers and time. The ranking of pipelines on fairness in particular is largely determined by the assumed sizes of the "
  "model's bias and the reviewers' bias (Section 6.8). We did not validate the assumptions against real hiring data, and we make no claim that any pipeline would select better employees in practice.", align="justify")
P("Simulated reviewers. The reviewers have fixed noise, bias and anchoring weights. Real reviewers tire, learn, copy colleagues and change behavior when they know they are being monitored. "
  "The simulation also does not model any effect of showing feature attributions, so the attribution display in the protocol has no role in the results.", align="justify")
P(f"Different selection rates. Each pipeline applies its own threshold, so the pipelines select different shares of candidates ({pct(t1.loc[A,'selection_rate'],0)} for AO, {pct(t1.loc[H,'selection_rate'],0)} for HO, "
  f"{pct(t1.loc[HC,'selection_rate'],0)} for HAC). Demographic parity gaps depend on the selection rate, so a comparison at equal selection rates would be a useful extension.", align="justify")
P("Scope of measures. Gender and region are treated as binary. Intersectional groups, disability and age are not examined. Only one model family is used, and no language model is involved. "
  "Utility depends on a single assumed false-hire weight. Applicant reactions, legal compliance and appeals processes are outside the study.", align="justify")
P(f"Ethics. The study involves no human participants and no personal data, so no ethics approval was needed. The bias parameters are modeling devices. They do not describe any real group, and "
  f"results should not be quoted as evidence about the actual behavior of women, non-metro applicants or recruiters. Reviews of AI in recruiting discuss transparency and accountability "
  f"{C('mori')}; a simulation can illustrate these risks but cannot clear a system for use.", align="justify")

# ============================================================ 9 Reproducibility
H1("9. Reproducibility and Availability")
P("All code and all outputs used in this paper are in the project repository: https://github.com/DrVipinKumar/AI_Hiring_Paper. "
  "The repository must contain the folder results_paper (simulated data, simulation parameters, every result table, the figures and the reviewer profile and session logs) "
  "so that the numbers can be checked without running anything.", align="justify")
BUL("simulate_study.py: the simulation engine and all assumptions (class Params).")
BUL("analyze_hiring.py: metrics, statistical tests, efficiency model and regressions; the same script can analyze a real data file with the schema in the README.")
BUL("run_all.py: runs the primary analysis, the replications and the sensitivity grid. make_paper_figures.py: draws all figures. build_paper.py: writes the manuscript from the result files.")
BUL("test_metrics.py: checks the statistical code against independent implementations.")
P(f"To reproduce the results, run python run_all.py and then python make_paper_figures.py (about two minutes). The primary seed is {numbers['primary_seed']}. "
  f"Software: Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}, "
  f"statsmodels {statsmodels.__version__}, matplotlib {matplotlib.__version__}. No real applicant, employee or recruiter data are included.", align="justify")

# ============================================================ 10 Conclusion
H1("10. Conclusion")
P(f"We compared Human-Only, AI-Only and confidence-routed Human\u2013AI hiring pipelines in a simulation with known outcomes. Under our assumptions, the Human\u2013AI pipeline was slightly more accurate than both "
  f"alternatives (significantly so only against Human-Only), used {pct(1-mins[HC]/mins[H],0)} less reviewer time than double human review, and did not improve fairness relative to the model alone. Human review added most in "
  f"low-confidence cases, although not significantly more than in high-confidence cases. The protocol's extra steps showed no accuracy benefit over simply showing reviewers the model's recommendation. "
  f"Because bias in the model and in the reviewers mix in the combined decision, fairness depends on which of the two is more biased.", align="justify")
P("The next step is to replace assumptions with measurements. A field study that runs the same candidates through all three pipelines, records independent and final reviewer judgments, and tracks later performance "
  "would show which of the simulated patterns hold. The analysis code released with this paper is written to accept such data.", align="justify")

# ============================================================ Declarations
H1("Declarations")
P("Funding: to be completed by the authors.")
P("Competing interests: to be completed by the authors.")
P("Ethics approval and consent: not applicable. The study is a computer simulation with no human participants and no personal data.")
P("Data and code availability: https://github.com/DrVipinKumar/AI_Hiring_Paper (see Section 9).")
P("Author contributions: to be completed by the authors.")

# ============================================================ References
H1("References")
for i, txt in ref_list():
    q = doc.add_paragraph()
    q.paragraph_format.left_indent = Inches(0.35); q.paragraph_format.first_line_indent = Inches(-0.35)
    q.paragraph_format.space_after = Pt(3)
    rr = q.add_run(f"[{i}] {txt}"); rr.font.size = Pt(9.5)

# ============================================================ Appendix
H1("Appendix A. Supplementary Material")
H2("A.1 Decision rules for the hypotheses")
TABLE(["Hypothesis", "Rule applied by the code"],
      [["H1", "Supported if HAC > AO > HO on both AUC and validity and both HAC-vs-AO and HAC-vs-HO AUC differences are significant after Holm correction. Partially supported if HAC has the highest AUC without meeting that standard. Otherwise not supported."],
       ["H2", "Supported if, in every attribute-by-metric cell, AO has the largest gap and HAC has a smaller gap than AO. Not supported if AO has the largest gap in no cell. Otherwise partially supported."],
       ["H3", "Supported if the share of AO's reviewer-time saving retained by HAC is above 50% and below 100%."],
       ["H4", "Supported if the low-band coefficient for value added (reference: high band) is positive and p < .05."]],
      "Table A1. Hypothesis decision rules (function hypothesis_summary in analyze_hiring.py).", widths=[1.0, 5.6], size=8.5)
H2("A.2 Reviewer time by band in HAC")
rows = [[b, f"{int(tb.loc[b,'size'])}", pct(tb.loc[b,'size']/len(hac),1), f(tb.loc[b,'mean'],1), f(tb.loc[b,'std'],1)] for b in ["high", "mid", "low"]]
rows.append(["All", f"{len(hac)}", "100%", f(mins[HC],1), f(hac.time_minutes.std(),1)])
TABLE(["Band", "Candidates", "Share", "Mean reviewer minutes", "SD"], rows, "Table A2. Simulated reviewer time in HAC by confidence band (primary run).", widths=[1.0, 1.0, 1.0, 1.8, 1.0], size=8.5)
P("The session log has one row per simulated review of the Human-Only pipeline with the columns candidate_id, pipeline, reviewer_id, slot (first or second reviewer), score, decision, duration_min and sim_day. "
  "The candidate file has one row per candidate and pipeline with the final score, decision, reviewer time, model confidence, band and, where relevant, the reviewer's independent decision before the model score was revealed.", align="justify")
H2("A.3 Sensitivity to the decision threshold")
sub = sens_thr[sens_thr.pipeline.isin([H, A, HC]) & sens_thr.threshold.round(2).isin([0.3, 0.4, 0.5, 0.6, 0.7])].copy()
rows = [[r.pipeline, f"{r.threshold:.1f}", f(r.F1, 2), f(r.selection_rate, 2), f(r.DPD_gender, 3), f(r.DPD_region, 3), f(r.EOD_region, 3)] for r in sub.sort_values(["pipeline", "threshold"]).itertuples()]
TABLE(["Pipeline", "Threshold", "F1", "Selection rate", "Gender DPD", "Region DPD", "Region EOD"], rows,
      "Table A3. Effect of changing the score threshold applied to each pipeline's final score (primary run).", widths=[0.9, 0.8, 0.6, 1.0, 0.9, 0.9, 0.9], size=8)

doc.save("results_paper/Human-AI_Hiring_Simulation_Paper.docx")
print("saved; unused references:", unused_refs(), "; total cited:", len(ref_list()))
