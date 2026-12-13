# -*- coding: utf-8 -*-
exec(open("paper_part2.py", encoding="utf-8").read())

# ============================================================ 6 Results
H1("6. Results")
P(f"All results in Sections 6.1 to 6.6 come from the primary run with {ntest:,} test candidates. Sections 6.7 and 6.8 use the replications and the sensitivity grid. "
  f"Every table is written by the analysis code to the repository (results_paper/primary).", align="justify")
H2("6.1 Accuracy and decision quality")
order = [H, A, "AO_NoText", HC, "RAND"]
rows = []
for k in order:
    r = t1.loc[k]
    rows.append([k, f"{f(r.AUC)} [{f(r.AUC_lo)}, {f(r.AUC_hi)}]", f(r.F1), f"{f(r.validity_r)} [{f(r.validity_lo)}, {f(r.validity_hi)}]",
                 f(r.selection_rate, 2), f(r.precision_of_hires, 2), f(r.mean_perf_of_hired, 2), f(r.utility_per_100, 1)])
TABLE(["Pipeline", "AUC [95% CI]", "F1", "Validity r [95% CI]", "Selection rate", "Precision of hires", "Mean performance of hired (SD)", "Utility per 100"],
      rows, f"Table {TN['main']}. Accuracy and decision quality, primary run (N = {ntest:,}).", widths=[0.9, 1.25, 0.5, 1.25, 0.65, 0.7, 0.8, 0.6], size=8)
P(f"HAC has the highest AUC ({f(auc[HC])}) and validity ({f(val[HC])}), followed by AO ({f(auc[A])}, {f(val[A])}) and HO ({f(auc[H])}, {f(val[H])}), so the ordering predicted by H1 holds in the point estimates. "
  f"The gaps are small and the confidence intervals overlap heavily (Figure {FN['accuracy']}). Removing the resume-text feature lowers the model's AUC to {f(auc['AO_NoText'])}. "
  f"AO hires the smallest share of candidates ({pct(t1.loc[A,'selection_rate'],0)}, against {pct(t1.loc[H,'selection_rate'],0)} for HO and {pct(t1.loc[HC,'selection_rate'],0)} for HAC) and the people it hires perform "
  f"best on average ({f(t1.loc[A,'mean_perf_of_hired'],2)} SD, against {f(t1.loc[HC,'mean_perf_of_hired'],2)} for HAC and {f(t1.loc[H,'mean_perf_of_hired'],2)} for HO). "
  f"Utility per 100 candidates is negative for HO and HAC and close to zero for AO, because precision in every pipeline is near or below the break-even level of {f(p['gamma']/(1+p['gamma']),2)} "
  f"implied by \u03b3 = {p['gamma']}. Utility is therefore not a good basis for ranking pipelines here, and we rely on the other measures.", align="justify")
FIG("results_paper/figs/fig3_accuracy.png", f"Figure {FN['accuracy']}. AUC and validity with 95% confidence intervals for the main pipelines and ablations.", 6.2)
H2("6.2 Pairwise tests")
rows = []
for a, b in [(HC, H), (HC, A), (A, H)]:
    rows.append([f"{a} vs {b}", f"{pw_get(a,b,'dAUC'):+.3f}", f"{pw_get(a,b,'DeLong_Z'):.2f}", pfmt(pw_get(a,b,'DeLong_p_holm')),
                 f"{pw_get(a,b,'d_validity'):+.3f}", f"{pw_get(a,b,'Williams_t'):.2f}", pfmt(pw_get(a,b,'Williams_p_holm')), pfmt(pw_get(a,b,'McNemar_p_holm'))])
TABLE(["Comparison", "\u0394AUC", "DeLong Z", "Holm p (AUC)", "\u0394 validity", "Williams t", "Holm p (validity)", "Holm p (McNemar)"],
      rows, f"Table {TN['pairwise']}. Paired tests on the same {ntest:,} candidates, Holm-corrected within the three comparisons.", widths=[0.9, 0.6, 0.7, 0.9, 0.7, 0.7, 0.9, 0.9], size=8)
P(f"HAC beats HO on AUC by {pw_get(HC,H,'dAUC'):.3f} ({pfmt(p_hc_ho)} after Holm correction). HAC's advantage over AO ({pw_get(HC,A,'dAUC'):.3f}) is not significant ({pfmt(p_hc_ao)}), "
  f"and neither is AO's advantage over HO ({pfmt(p_ao_ho)}). On validity, the differences are smaller than the sampling error. With {ntest:,} candidates, the study could detect AUC differences of about 0.02 "
  f"between pipelines, so it cannot rule out smaller true differences. The share of correct hire or no-hire calls is almost the same for every pipeline "
  f"({f(t1.loc[H,'accuracy'],3)} for HO, {f(t1.loc[A,'accuracy'],3)} for AO, {f(t1.loc[HC,'accuracy'],3)} for HAC), and no McNemar comparison is significant.", align="justify")
H2("6.3 Fairness")
rows = []
for k in [H, A, "AO_NoText", HC]:
    row = [k]
    for att in ["gender", "region"]:
        for met in ["DPD", "EOD"]:
            row.append(f"{f(fair_get(k,att,met))} [{f(fair_get(k,att,met,'ci_lo'))}, {f(fair_get(k,att,met,'ci_hi'))}]")
    rows.append(row)
TABLE(["Pipeline", "Gender DPD", "Gender EOD", "Region DPD", "Region EOD"], rows,
      f"Table {TN['fairness']}. Fairness gaps (absolute max\u2013min difference across groups) with 95% BCa bootstrap intervals, primary run.", widths=[1.1, 1.35, 1.35, 1.35, 1.35], size=8)
FIG("results_paper/figs/fig4_fairness.png", f"Figure {FN['fairness']}. Fairness gaps with 95% BCa intervals. Smaller is fairer; gaps cannot be negative.", 6.4)
g_reg_hoao = fd(H, A, "region", "DPD"); g_reg_hohc = fd(H, HC, "region", "DPD"); g_reg_hcao = fd(HC, A, "region", "DPD")
g_gen_hcao = fd(HC, A, "gender", "DPD")
P(f"Gender gaps are similar across HO, AO and HAC, with wide intervals (Table {TN['fairness']}). Region gaps differ more. HO has the largest region DPD ({f(fair_get(H,'region','DPD'))}), "
  f"AO the smallest ({f(fair_get(A,'region','DPD'))}), and HAC lies between them ({f(fair_get(HC,'region','DPD'))}). The paired difference HO minus AO in region DPD is {ci(*g_reg_hoao)}, "
  f"and HAC minus AO is {ci(*g_reg_hcao)}, an interval that {'includes' if g_reg_hcao[1] <= 0 <= g_reg_hcao[2] else 'excludes'} zero. HAC therefore removes part of the regional gap that reviewers create, but the data do not show that it matches the model on this attribute. "
  f"For gender, HAC minus AO in DPD is {ci(*g_gen_hcao)}, so there is no sign that human oversight reduces the gender gap.", align="justify")
P(f"The model without the resume-text feature has gaps near zero on both attributes (largest {f(max(fair_get('AO_NoText',a,m) for a in ['gender','region'] for m in ['DPD','EOD']))}). In this simulation, the model's "
  f"disparity comes from the biased text feature and not from the other inputs.", align="justify")
H2("6.4 Efficiency")
rows = []
for k in [H, A, HC, "HAC_NoConsult", "HAC_NoIndep", "HAC_AlwaysShow"]:
    r = t1.loc[k]
    rows.append([k, f"{f(r.reviewer_min_per_candidate,1)} ({f(r.reviewer_min_sd,1)})", f(r.cost_per_candidate, 2), f(r.cost_per_hire, 2), f(r.cost_per_good_hire, 2),
                 f"{r.time_saving_vs_ref_pct:.1f}%"])
TABLE(["Pipeline", "Reviewer min per candidate (SD)", "Cost per candidate", "Cost per hire", "Cost per good hire", "Reviewer time saved vs HO"],
      rows, f"Table {TN['efficiency']}. Efficiency under the time and cost model of Section 4.5 (currency units; assumptions in Table {TN['params']}). Because AO uses no reviewer time, the saving against HO is also the share of AO's saving that a pipeline retains.", widths=[1.1, 1.3, 0.9, 0.9, 1.0, 1.0], size=8)
P(f"HO needs {f(mins[H],1)} reviewer minutes per candidate (two reviews), HAC needs {f(mins[HC],1)}, and AO needs none. HAC therefore saves {t1.loc[HC,'time_saving_vs_ref_pct']:.1f}% of HO's reviewer time, "
  f"which is {pct(retained,1)} of the saving that full automation achieves. Cost per hire is {f(t1.loc[H,'cost_per_hire'],2)} for HO, {f(t1.loc[HC,'cost_per_hire'],2)} for HAC and {f(t1.loc[A,'cost_per_hire'],3)} for AO. "
  f"Cost per hire is higher than cost per candidate because most candidates are not hired. AO's saving of 100% is true by construction, because AO has no human step at all, "
  f"so it should be read together with the fairness and oversight considerations and not as a recommendation.", align="justify")
FIG("results_paper/figs/fig5_efficiency_quality.png", f"Figure {FN['efficiency']}. Reviewer time per candidate (left) and mean performance of hired candidates (right).", 6.2)
H2("6.5 Where human review helps: confidence bands, overrides and regression")
rows = []
for b in ["high", "mid", "low"]:
    r = bands.loc[b]
    rows.append([b, int(r.n), pct(r.n / bands.n.sum(), 1), pct(r.override_rate, 1), pct(r.ai_accuracy, 1), pct(r.final_accuracy, 1), f"{r.mean_value_added:+.3f}",
                 int(r.overrides_that_helped), int(r.overrides_that_harmed)])
TABLE(["Band", "N", "Share", "Override rate", "Model accuracy", "HAC accuracy", "Mean value added", "Overrides that fixed an error", "Overrides that spoiled a correct call"],
      rows, f"Table {TN['bands']}. HAC by confidence band. Value added = correct(final) \u2212 correct(model alone).", widths=[0.55, 0.5, 0.6, 0.75, 0.8, 0.8, 0.75, 0.9, 0.95], size=8)
def clean(t):
    return t.replace("Intercept", "Intercept").replace("C(band, Treatment('high'))[T.low]", "Low band (vs high)").replace("C(band, Treatment('high'))[T.mid]", "Mid band (vs high)").replace("ai_correct", "Model recommendation correct")
rows = [[clean(r.term), f"{r.coef:.3f}", f"{r.std_err:.3f}", f"{r.z:.2f}", pfmt(r.p), f"{r.odds_ratio:.2f}", f"[{r.or_lo:.2f}, {r.or_hi:.2f}]"] for r in gee1.itertuples()]
TABLE(["Term", "Coefficient", "SE", "z", "p", "Odds ratio", "95% CI (OR)"], rows,
      f"Table {TN['gee1']}. GEE logistic model: probability that the final HAC decision is correct (exchangeable correlation, reviewers as clusters, N = {int(bands.n.sum())}).", widths=[2.2, 0.8, 0.6, 0.6, 0.7, 0.7, 1.0], size=8)
rows = [[clean(r.term), f"{r.coef:.3f}", f"{r.std_err:.3f}", f"{r.z:.2f}", pfmt(r.p), f"[{r.ci_lo:.3f}, {r.ci_hi:.3f}]"] for r in gee2.itertuples()]
TABLE(["Term", "Coefficient", "SE", "z", "p", "95% CI"], rows,
      f"Table {TN['gee2']}. GEE identity-link model: value added by the human (reference band: high).", widths=[2.4, 0.9, 0.7, 0.7, 0.8, 1.2], size=8)
P(f"Overrides are almost absent in the high band ({pct(bands.loc['high','override_rate'],1)}), common in the mid band ({pct(bands.loc['mid','override_rate'],1)}) and most frequent in the low band ({pct(bands.loc['low','override_rate'],1)}). "
  f"In the low band, human involvement raised accuracy from {pct(bands.loc['low','ai_accuracy'],1)} to {pct(bands.loc['low','final_accuracy'],1)} (mean value added {bands.loc['low','mean_value_added']:+.3f}). "
  f"In the mid band it lowered accuracy slightly, from {pct(bands.loc['mid','ai_accuracy'],1)} to {pct(bands.loc['mid','final_accuracy'],1)} ({bands.loc['mid','mean_value_added']:+.3f}). "
  f"Overrides that fixed an error ({int(bands.loc['low','overrides_that_helped'])} in the low band) were only modestly more common than overrides that spoiled a correct recommendation ({int(bands.loc['low','overrides_that_harmed'])}).", align="justify")
P(f"The regression for value added (Table {TN['gee2']}) puts the low-band advantage over the high band at {low_t.coef:+.3f} (SE {low_t.std_err:.3f}, {pfmt(low_t.p)}), and the mid-band difference at "
  f"{mid_t.coef:+.3f} (SE {mid_t.std_err:.3f}, {pfmt(mid_t.p)}). The direction supports H4, but the evidence is not strong enough to call it supported. "
  f"The logistic model (Table {TN['gee1']}) mainly shows that the final decision is far more likely to be correct when the model's own recommendation is correct, and that mid and low-confidence cases are harder, "
  f"which is expected because confidence reflects difficulty.", align="justify")
H2("6.6 Ablation of the protocol")
rows = []
for k in [HC] + abl:
    r = t1.loc[k]
    pv = "reference" if k == HC else pfmt(pw_get(HC, k, "DeLong_p_holm", pwa))
    rows.append([k, f"{f(r.AUC)} [{f(r.AUC_lo)}, {f(r.AUC_hi)}]", f(r.validity_r), f(fair_get(k, 'gender', 'DPD')), f(fair_get(k, 'region', 'DPD')), f(r.reviewer_min_per_candidate, 1), pv])
TABLE(["Variant", "AUC [95% CI]", "Validity r", "Gender DPD", "Region DPD", "Reviewer min", "Holm p vs HAC (AUC)"], rows,
      f"Table {TN['ablation']}. Ablations of Algorithm 1 (same candidates and same reviewer judgments in every row).", widths=[1.3, 1.5, 0.7, 0.7, 0.7, 0.7, 1.0], size=8)
_minp = pwa.DeLong_p_holm.min()
P(f"No simpler variant differs significantly from HAC in AUC (smallest Holm p = {f(_minp,2).lstrip('0')}). HAC_AlwaysShow has AUC {f(auc['HAC_AlwaysShow'])} against {f(auc[HC])} for HAC, and needs "
  f"{f(mins['HAC_AlwaysShow'],1)} reviewer minutes against {f(mins[HC],1)}. HAC_NoConsult is slightly lower ({f(auc['HAC_NoConsult'])}) but the difference is within noise. Fairness gaps are similar across all four variants "
  f"(gender DPD {f(min(fair_get(k,'gender','DPD') for k in [HC]+abl))} to {f(max(fair_get(k,'gender','DPD') for k in [HC]+abl))}, region DPD {f(min(fair_get(k,'region','DPD') for k in [HC]+abl))} to "
  f"{f(max(fair_get(k,'region','DPD') for k in [HC]+abl))}). In this simulation, the independent-judgment-first step and the second reviewer buy no measurable accuracy or fairness, and they cost "
  f"{f(mins[HC]-mins['HAC_AlwaysShow'],1)} extra reviewer minutes per candidate relative to the simplest design.", align="justify")
H2("6.7 Replications")
rows = []
for k in [H, A, HC]:
    row = [k]
    for col, d in [("AUC", 3), ("validity", 3), ("minutes", 1), ("DPD_gender", 3), ("DPD_region", 3), ("perf_hired", 2)]:
        m, s = rep_summary(k, col); row.append(f"{m:.{d}f} ({s:.{d}f})")
    rows.append(row)
TABLE(["Pipeline", "AUC", "Validity r", "Reviewer min", "Gender DPD", "Region DPD", "Mean performance of hired"], rows,
      f"Table {TN['replications']}. Mean (SD) over {numbers['n_rep']} independent simulations of 1,000 test candidates.", widths=[0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2], size=8)
w_auc_ao, w_auc_ho = rep_wins("AUC", HC, A), rep_wins("AUC", HC, H)
w_val_ao, w_val_ho = rep_wins("validity", HC, A), rep_wins("validity", HC, H)
w_reg_ao = rep_wins("DPD_region", HC, A, False); w_reg_ho = rep_wins("DPD_region", HC, H, False)
w_gen_ao = rep_wins("DPD_gender", HC, A, False); w_gen_ho = rep_wins("DPD_gender", HC, H, False)
P(f"HAC has higher AUC than AO in {pct(w_auc_ao,0)} of replications and higher than HO in {pct(w_auc_ho,0)}. For validity the figures are {pct(w_val_ao,0)} and {pct(w_val_ho,0)}. "
  f"HAC has a smaller region DPD than HO in {pct(w_reg_ho,0)} of replications but smaller than AO in only {pct(w_reg_ao,0)}. For gender DPD, HAC is smaller than AO in {pct(w_gen_ao,0)} and smaller than HO in {pct(w_gen_ho,0)}. "
  f"The accuracy ordering of the primary run is therefore usual but not guaranteed, and the fairness pattern (HAC between HO and AO on region, no improvement on gender) repeats.", align="justify")
FIG("results_paper/figs/fig7_replications.png", f"Figure {FN['rep']}. Paired differences between HAC and the other pipelines over {numbers['n_rep']} replications (boxes: quartiles; zero line: no difference).", 6.2)
H2("6.8 Sensitivity to the bias assumptions")
P(f"Figure {FN['sens']} shows how three differences change as the AI-side bias and the reviewer bias change. HAC's AUC advantage over AO is positive in every cell of the grid, ranging from "
  f"{g_auc_ao.min():+.3f} to {g_auc_ao.max():+.3f}, and over HO from {g_auc_ho.min():+.3f} to {g_auc_ho.max():+.3f}. The fairness conclusions depend on the assumptions. HAC's region gap relative to AO ranges from "
  f"{g_reg_ao.min():+.3f} to {g_reg_ao.max():+.3f}: HAC has the larger gap whenever the reviewer bias scale is 1 or more, and the two are about equal when reviewer bias is absent. HAC's region gap relative to HO ranges from "
  f"{g_reg_ho.min():+.3f} to {g_reg_ho.max():+.3f}; HAC's gap is smaller than HO's in every cell where the reviewer bias scale is 0.5 or more, whatever the model's bias. For gender, HAC minus AO ranges from {g_gen_ao.min():+.3f} to "
  f"{g_gen_ao.max():+.3f} and HAC minus HO from {g_gen_ho.min():+.3f} to {g_gen_ho.max():+.3f}.", align="justify")
FIG("results_paper/figs/fig6_sensitivity.png", f"Figure {FN['sens']}. Mean differences over the 5 \u00d7 5 bias grid ({numbers['grid_reps']} replications per cell). Positive values in (a) and (b) mean HAC has the larger region gap.", 6.5)
P("The practical reading is that a combined pipeline mixes the biases of its two parts. It is fairer than whichever part is more biased and less fair than whichever part is less biased. "
  "Whether HAC improves fairness therefore depends on facts about the real model and the real reviewers that this paper cannot supply.", align="justify")
H2("6.9 Hypothesis summary")
def verdict(h): return hyp.loc[h, "verdict"]
import re as _re
_m = _re.search(r"AO largest gap in (\d+)/(\d+) attribute-metric cells; HAC < AO in (\d+)/(\d+)", hyp.loc["H2", "evidence"])
rows = [["H1", verdict("H1"), f"AUC {f(auc[H])} / {f(auc[A])} / {f(auc[HC])} (HO / AO / HAC). HAC vs HO {pfmt(p_hc_ho)}; HAC vs AO {pfmt(p_hc_ao)} (Holm). HAC beat AO on AUC in {pct(w_auc_ao,0)} of replications."],
        ["H2", verdict("H2"), f"AO had the largest gap in {_m.group(1)} of {_m.group(2)} attribute-by-metric cells, and HAC had a smaller gap than AO in {_m.group(3)} of {_m.group(4)}. Over replications, HAC had a smaller region DPD than AO in {pct(w_reg_ao,0)} and a smaller gender DPD in {pct(w_gen_ao,0)}."],
        ["H3", verdict("H3"), f"HAC retained {pct(retained,1)} of the reviewer time that AO saves relative to HO."],
        ["H4", verdict("H4"), f"Low minus high band in value added: {low_t.coef:+.3f} (SE {low_t.std_err:.3f}, {pfmt(low_t.p)}); mid minus high: {mid_t.coef:+.3f} ({pfmt(mid_t.p)})."]]
TABLE(["Hypothesis", "Verdict (from code)", "Evidence"], rows, f"Table {TN['hyp']}. Hypothesis verdicts.", widths=[0.9, 1.3, 4.4], size=8.5)
