import sys
sys.path.insert(0, ".")
import paper_lib as L
from docx import Document
from docx.shared import Pt, Inches
from docx.oxml.ns import qn
d = Document()
s = d.sections[0]; s.left_margin = s.right_margin = Inches(0.8); s.top_margin = s.bottom_margin = Inches(0.8)
d.styles["Normal"].font.name = "Calibri"; d.styles["Normal"].font.size = Pt(10.5)
t1, par, nums = L.t1, L.params, L.numbers
def tbl(headers, rows, widths):
    t = d.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"; t.autofit = False
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9); L.shade(c, "D9E2F3")
    for row in rows:
        cs = t.add_row().cells
        for i, v in enumerate(row):
            cs[i].text = ""; cs[i].paragraphs[0].add_run(str(v)).font.size = Pt(9)
    for i, w in enumerate(widths): t.columns[i].width = Inches(w)
    for row in t.rows:
        for i, w in enumerate(widths): row.cells[i].width = Inches(w)
    d.add_paragraph()
d.add_heading("Revision report: how each reviewer comment was resolved", 1)
d.add_paragraph("Paper: Human-AI Collaborative Hiring (now a simulation study). Files: Human-AI_Hiring_Simulation_Paper.docx and Hiring_Analysis_Toolkit.zip.")
d.add_heading("1. Bottom line", 2)
d.add_paragraph("Most comments were valid, and three of them (1, 2 and 5) cannot be fixed by editing words, because the original paper presented simulated "
                "data, a simulated recruiter panel and ethics and consent statements as if a real study had happened. The paper was therefore rebuilt as an openly "
                "labeled simulation study. The simulation was written as code, run, and every number in the new manuscript is read from the output files. "
                "The conclusions changed, and the new paper reports the results as they came out, including the ones that do not support the original hypotheses.")
d.add_heading("2. Comment by comment", 2)
h2v = L.hyp.loc["H2", "verdict"]
rows = [
 ["1", "Dataset is synthetic, so quality-of-hire cannot show the system picks better employees in real organizations.", "Valid. The ranking of pipelines was partly built into the generating assumptions.",
  "Title, abstract and Section 4.1 now say it is a simulation and what that can and cannot show. Claims about real organizations removed. Limitations rewritten (Section 8). Sensitivity grid added (Fig. 6) to show which conclusions depend on the assumptions."],
 ["2", "GitHub issue: actual results missing; paper says numbers will change once actual results arrive.", "Valid. That sentence admitted that Section 6 was not final.",
  "No placeholder language remains. results_paper/ holds the simulated data, parameters, all tables, figures and logs. Section 9 lists files and commands. A full clean rerun reproduces the manuscript text exactly. YOU must push this folder to the repository."],
 ["3", "Efficiency calculation is mathematically incorrect.", "Valid. Found: HAC retained share was 65% but the table implied 86%; AO saving 58% in highlights vs 95% in the table; band-weighted HAC time did not match 3.4 min; throughput of 1,400 records/hour contradicted 0.9 min per decision; 'cost per hire' was cost per decision. The toolkit also averaged row times instead of summing reviewers.",
  f"New efficiency model with formulas (Section 4.5). Reviewer time summed per candidate. Cost per hire and cost per good hire defined correctly. Worked check: band shares x band times = {L.f(t1.loc['HAC','reviewer_min_per_candidate'],1)} min, asserted in code. Unit test added (test_metrics.py)."],
 ["4", "H4 mixed-effects regression has no coefficients, ORs, SEs, p-values; H2 cannot be called fully supported.", "Valid on both. The 'mixed-effects' label was also wrong for the method I had in mind.",
  f"Tables 8 and 9 give full GEE results (coefficient, SE, z, p, CI, OR). Models renamed GEE. H4 verdict: {L.hyp.loc['H4','verdict']} (p = {L.gee2[L.gee2.term.str.contains('low')].p.iloc[0]:.3f}). H2 verdict from code: {h2v}, with the cell counts shown in Table 11. Holm families stated. 50 replications and a sensitivity grid added."],
 ["5", "Need data on the 45 recruiters: profiles, HO/HAC locations, exam dates and durations, logs, time records.", "Valid, and it cannot be supplied: the 45 recruiters, their 7.2 years of experience, ICC, ethics approval and consent were part of the synthetic design, not real facts.",
  "All claims about real recruiters, ethics approval and consent removed. Reviewers are now explicitly simulated agents. The code writes SIMULATED_reviewer_profiles.csv and SIMULATED_reviewer_session_log.csv (Table 2, Appendix A.2). If you want real recruiters, a real study is needed first."],
 ["6", "Algorithm 1: mid band says show AI score first and also reveal it after independent judgment.", "Valid. A genuine contradiction.",
  "One order of events per band (Section 3.3, Fig. 2): high band shows the recommendation; mid band hides the model until the reviewer has judged; low band uses two independent reviewers, then reveals. The simulation implements exactly this."],
 ["7", "Language is ungrammatical, fragmented and repetitive.", "Valid. The uploaded file had garbled sentences (for example 'assigned independently from the DNA') and an abstract that stops mid-sentence, which looks like damage from an automatic paraphraser.",
  "Manuscript rewritten from scratch in plain prose. Garbled text removed. The synthetic-data caveat is stated once (Section 4.1). Paragraphs shortened. Do not run the new text through a paraphrasing tool again."],
]
tbl(["#", "Reviewer comment", "What it meant / valid?", "What was done and where"], rows, [0.3, 1.8, 2.0, 2.9])
d.add_heading("3. How the results changed", 2)
tbl(["Quantity", "Earlier draft", "New paper (computed)"],
    [["HAC AUC / validity r", "0.83 / .58", f"{L.f(t1.loc['HAC','AUC'],3)} / {L.f(t1.loc['HAC','validity_r'],3)}"],
     ["HAC vs AO accuracy", "Significantly better", f"Not significant (Holm p = {L.pw_get('HAC','AO','DeLong_p_holm'):.2f}); HAC higher in {L.pct(L.rep_wins('AUC','HAC','AO'),0)} of replications"],
     ["Fairness", "HAC had the smallest gaps", "HAC between HO and AO on region; no gender improvement; depends on relative bias (Fig. 6)"],
     ["Time saving of HAC vs HO", "65% of AO's saving (inconsistent)", f"{L.pct(t1.loc['HAC','share_of_ao_saving_retained'],1)}"],
     ["Protocol steps (independent first, consult)", "Said to drive the benefit", "No measurable accuracy or fairness benefit in ablations"],
     ["H1 / H2 / H3 / H4", "All supported", " / ".join(L.hyp.loc[h, 'verdict'] for h in ['H1','H2','H3','H4'])]],
    [2.0, 2.0, 3.0])
d.add_heading("4. Code changes", 2)
for x in ["simulate_study.py (new): full simulation of candidates, model, 45 reviewer agents and the corrected protocol; all assumptions in Params.",
          "analyze_hiring.py: reviewer time summed per candidate; cost per hire and cost per good hire; share of AO saving retained; GEE tables with SE, z, p, CI, OR; value-added regression; computed H1-H4 verdicts; separate Holm families for headline and ablation tests.",
          "run_all.py, make_paper_figures.py, build_paper.py (new): regenerate every result, figure and the manuscript.",
          "check_dois.py (new): verifies every reference DOI against Crossref. test_metrics.py: new test of the efficiency model.",
          "The Windows folder C:\\Users\\GeniusVipin\\... could not be opened from here. Replace its contents with Hiring_Analysis_Toolkit.zip."]:
    d.add_paragraph(x, style="List Bullet")
d.add_heading("5. What you still need to do", 2)
for x in ["Push the folder (especially results_paper/) to https://github.com/DrVipinKumar/AI_Hiring_Paper.",
          "The reference list is now exactly your original 42 (numbered by first citation). Where a sentence used to rely on an extra source I rewrote it or softened the claim. Note that 42 is below the 60-80 you first asked for.",
          "Run python check_dois.py with internet access. I could not reach Crossref from here, so the DOIs have NOT been machine-verified. Fix any TITLE MISMATCH by hand and check the " + str(sum("https://doi.org/" not in v for v in L.REFS.values())) + " references without a DOI manually.",
          "Complete the Declarations placeholders (funding, competing interests, author contributions). The uploaded file shows affiliations, emails and ORCIDs but no author names; add them as the journal requires.",
          "Check the three ORCID iDs (the file spelled the label 'Orchid-ID').",
          "Read the whole paper once yourself and edit it in your own words. I cannot promise that any AI-text detector will pass it, and many journals require you to disclose AI assistance. That decision is yours.",
          "If you want to claim results about real hiring, collect real data and run analyze_hiring.py on it. Do not describe the simulated reviewers as real."]:
    d.add_paragraph(x, style="List Number")
d.add_heading("6. Remaining weak points a reviewer may still raise", 2)
for x in ["All results are conditional on assumptions I chose (bias sizes, reviewer weights, time costs). The sensitivity grid mitigates this but does not remove it.",
          "Pipelines use different selection rates, which affects demographic-parity comparisons (Section 8).",
          "A simulation paper is a smaller contribution than a field study. Some journals will not consider it."]:
    d.add_paragraph(x, style="List Bullet")
d.save("results_paper/Revision_Report.docx"); print("report saved")
