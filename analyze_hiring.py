#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_hiring.py
=================
Statistical analysis pipeline for the paper

  "Human-AI Collaborative Hiring: An Empirical Comparison of Human-Only,
   AI-Only, and Human-AI Employee Selection for Accuracy, Fairness,
   Efficiency, and Decision Quality"

Feed it YOUR real data (one CSV, long format: one row per candidate x pipeline
x reviewer-or-model) and it reproduces every quantity the paper reports:

  Table 1  accuracy / efficiency / decision quality  (AUC, F1, validity r, time, cost, utility)
  Table 2  pairwise tests (DeLong AUC, Williams validity, McNemar) + Holm correction
  Table 3  fairness gaps (DPD, EOD) with BCa bootstrap CIs + paired gap differences
  Table 4  HAC confidence-band / override analysis (+ GEE logistic regression)
  Table 5  threshold sensitivity
  Figures  accuracy, fairness, efficiency-vs-quality, ROC
  Extras   inter-rater reliability ICC, data-quality report, paper_snippets.md

Usage
-----
  python analyze_hiring.py --data my_data.csv --outdir results
  python analyze_hiring.py --help

See README.md for the exact column schema.
"""
import argparse
import json
import os
import sys
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------------------------------------------------------------
# 0. Constants
# --------------------------------------------------------------------------
REQUIRED_COLS = ["candidate_id", "pipeline", "decision", "quality_label"]
OPTIONAL_COLS = ["score", "quality_score", "time_minutes", "reviewer_id",
                 "ai_decision", "ai_confidence", "role_family"]


# --------------------------------------------------------------------------
# 1. Loading, validation, aggregation
# --------------------------------------------------------------------------
def load_data(path, group_cols):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLS + list(group_cols) if c not in df.columns]
    if missing:
        sys.exit(f"[ERROR] Missing required column(s): {missing}\n"
                 f"        Required: {REQUIRED_COLS + list(group_cols)}")
    df["pipeline"] = df["pipeline"].astype(str).str.strip()
    for c in ["decision", "quality_label"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def data_quality_report(df, group_cols, pipelines, min_group=20):
    lines = ["DATA QUALITY REPORT", "=" * 60]
    lines.append(f"Rows: {len(df)} | Unique candidates: {df.candidate_id.nunique()}")
    lines.append(f"Pipelines found: {sorted(df.pipeline.unique())}")
    missing_pipes = [p for p in pipelines if p not in set(df.pipeline)]
    if missing_pipes:
        lines.append(f"[WARN] Requested pipelines not in data: {missing_pipes}")
    for c in ["decision", "quality_label"]:
        n_na = df[c].isna().sum()
        if n_na:
            lines.append(f"[WARN] {n_na} missing values in '{c}' (rows will be dropped)")
        bad = df[c].dropna()[~df[c].dropna().isin([0, 1])]
        if len(bad):
            lines.append(f"[ERROR] '{c}' must be 0/1; found values like {bad.unique()[:5]}")
    # label consistency: one quality_label per candidate
    inc = df.groupby("candidate_id")["quality_label"].nunique()
    if (inc > 1).any():
        lines.append(f"[ERROR] {int((inc > 1).sum())} candidates have >1 distinct quality_label")
    base = df.drop_duplicates("candidate_id")["quality_label"].mean()
    lines.append(f"Base rate of good hires (quality_label=1): {base:.3f}")
    for g in group_cols:
        cnt = df.drop_duplicates("candidate_id")[g].value_counts()
        lines.append(f"Group sizes for '{g}': {cnt.to_dict()}")
        small = cnt[cnt < min_group]
        if len(small):
            lines.append(f"[WARN] '{g}' groups with n<{min_group}: {small.to_dict()} "
                         f"-> fairness gaps will be unstable")
    cand_per_pipe = df.groupby("pipeline").candidate_id.nunique().to_dict()
    lines.append(f"Candidates per pipeline: {cand_per_pipe}")
    if len(set(cand_per_pipe.values())) > 1:
        lines.append("[WARN] Pipelines evaluated different numbers of candidates; "
                     "paired tests use only the shared candidates.")
    for opt in OPTIONAL_COLS:
        if opt not in df.columns:
            lines.append(f"[INFO] Optional column '{opt}' absent -> related analyses skipped")
    return "\n".join(lines)


def aggregate_to_candidate(df, group_cols):
    """One row per candidate x pipeline: mean score, majority decision, summed time."""
    agg = {"decision": "mean", "quality_label": "first"}
    if "score" in df.columns:
        agg["score"] = "mean"
    if "quality_score" in df.columns:
        agg["quality_score"] = "first"
    if "time_minutes" in df.columns:
        agg["time_minutes"] = "sum"   # total reviewer time per candidate (not the mean per review)
    for g in group_cols:
        agg[g] = "first"
    if "ai_decision" in df.columns:
        agg["ai_decision"] = "mean"
    if "ai_confidence" in df.columns:
        agg["ai_confidence"] = "mean"
    out = df.groupby(["candidate_id", "pipeline"], as_index=False).agg(agg)
    out["decision"] = (out["decision"] >= 0.5).astype(int)  # majority vote, ties -> hire
    if "ai_decision" in out:
        out["ai_decision"] = (out["ai_decision"] >= 0.5).astype(int)
    return out


# --------------------------------------------------------------------------
# 2. Accuracy metrics
# --------------------------------------------------------------------------
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_auc_cov(preds, y):
    """Fast DeLong (Sun & Xu 2014). preds: k x n; y: 0/1. Returns aucs (k,), cov (k,k)."""
    preds = np.atleast_2d(preds)
    order = (-y).argsort(kind="stable")
    preds = preds[:, order]
    m = int(y.sum())
    n = len(y) - m
    if m == 0 or n == 0:
        raise ValueError("DeLong needs both classes present.")
    pos, neg = preds[:, :m], preds[:, m:]
    k = preds.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r], ty[r], tz[r] = _midrank(pos[r]), _midrank(neg[r]), _midrank(preds[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, s


def delong_ci(auc, var, level=0.95):
    se = np.sqrt(max(var, 1e-12))
    z = stats.norm.ppf(0.5 + level / 2)
    return max(0, auc - z * se), min(1, auc + z * se)


def delong_pair_test(s_a, s_b, y):
    aucs, cov = delong_auc_cov(np.vstack([s_a, s_b]), y)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return aucs[0] - aucs[1], z, 2 * stats.norm.sf(abs(z))


def f1_prec_rec(y, d):
    tp = int(((d == 1) & (y == 1)).sum())
    fp = int(((d == 1) & (y == 0)).sum())
    fn = int(((d == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec


def validity(score, criterion):
    r, p = stats.pearsonr(score, criterion)
    n = len(score)
    z = np.arctanh(np.clip(r, -0.9999, 0.9999))
    se = 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return r, lo, hi, p


def williams_test(r12, r13, r23, n):
    """Williams (1959) test: dependent, overlapping correlations (criterion=1)."""
    det = 1 - r12**2 - r13**2 - r23**2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    denom = 2 * ((n - 1) / (n - 3)) * det + (rbar**2) * (1 - r23) ** 3
    t = (r12 - r13) * np.sqrt(((n - 1) * (1 + r23)) / denom)
    p = 2 * stats.t.sf(abs(t), n - 3)
    q = np.arctanh(np.clip(r12, -0.9999, 0.9999)) - np.arctanh(np.clip(r13, -0.9999, 0.9999))
    return t, p, q


def mcnemar_exact(correct_a, correct_b):
    b = int(((correct_a == 1) & (correct_b == 0)).sum())
    c = int(((correct_a == 0) & (correct_b == 1)).sum())
    if b + c == 0:
        return b, c, 1.0
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, p


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------
# 3. Fairness metrics + bootstrap
# --------------------------------------------------------------------------
def group_rates(d, y, g):
    sel, tpr = {}, {}
    for lvl in pd.unique(g):
        m = g == lvl
        sel[lvl] = d[m].mean() if m.sum() else np.nan
        mp = m & (y == 1)
        tpr[lvl] = d[mp].mean() if mp.sum() else np.nan
    return sel, tpr


def gap(vals):
    v = [x for x in vals.values() if not np.isnan(x)]
    return (max(v) - min(v)) if len(v) >= 2 else np.nan


def dpd(d, y, g):
    return gap(group_rates(d, y, g)[0])


def eod(d, y, g):
    return gap(group_rates(d, y, g)[1])


def boot_ci(stat_fn, n, n_boot=2000, seed=42, level=0.95):
    """BCa bootstrap CI over candidate indices; falls back to percentile."""
    idx = np.arange(n)
    try:
        res = stats.bootstrap((idx,), stat_fn, vectorized=False, n_resamples=n_boot,
                              confidence_level=level, method="BCa",
                              random_state=np.random.default_rng(seed))
        lo, hi = res.confidence_interval.low, res.confidence_interval.high
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError
        return float(lo), float(hi), "BCa"
    except Exception:
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n_boot):
            vals.append(stat_fn(rng.integers(0, n, n)))
        vals = np.array([v for v in vals if not np.isnan(v)])
        a = (1 - level) / 2
        return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)), "percentile"


# --------------------------------------------------------------------------
# 4. Per-pipeline summary (Table 1)
# --------------------------------------------------------------------------
def pipeline_table(cand, raw, pipelines, ref, gamma, hourly_rate, ai_cost,
                   human_prefix=("HO", "HAC"), ai_prefix=("AO", "HAC"), ao_name="AO"):
    """Accuracy, efficiency and decision-quality table.

    Efficiency model (all quantities per candidate unless stated):
      reviewer_minutes  = total reviewer time summed over every reviewer who touched the candidate
      cost_per_candidate = reviewer_minutes/60 * hourly_rate + ai_cost (AI pipelines only)
      total_cost        = cost_per_candidate * number of candidates
      cost_per_hire     = total_cost / number of candidates hired
      cost_per_good_hire= total_cost / number of hired candidates whose quality_label = 1
      share_of_ao_saving_retained = (T_ref - T_p) / (T_ref - T_ao), T = reviewer minutes per candidate
    """
    rows = []
    has_time = "time_minutes" in raw.columns
    per_cand_time = raw.groupby(["pipeline", "candidate_id"])["time_minutes"].sum() if has_time else None
    for p in pipelines:
        sub = cand[cand.pipeline == p]
        if sub.empty:
            continue
        y, d = sub.quality_label.values.astype(int), sub.decision.values.astype(int)
        n = len(sub)
        row = {"pipeline": p, "n_candidates": n}
        f1, prec, rec = f1_prec_rec(y, d)
        row.update(F1=f1, precision=prec, recall=rec, accuracy=(y == d).mean(), selection_rate=d.mean())
        if "score" in sub.columns and sub.score.notna().all() and len(np.unique(y)) == 2:
            aucs, cov = delong_auc_cov(sub.score.values, y)
            lo, hi = delong_ci(aucs[0], cov[0, 0])
            row.update(AUC=aucs[0], AUC_lo=lo, AUC_hi=hi)
            crit = sub["quality_score"].values if "quality_score" in sub.columns else y
            r, rlo, rhi, rp = validity(sub.score.values, crit)
            row.update(validity_r=r, validity_lo=rlo, validity_hi=rhi, validity_p=rp)
        tp = int(((d == 1) & (y == 1)).sum())
        fp = int(((d == 1) & (y == 0)).sum())
        hires = int(d.sum())
        row.update(hires=hires, good_hires=tp, false_hires=fp)
        row["utility_U"] = tp - gamma * fp
        row["utility_per_100"] = 100 * (tp - gamma * fp) / n
        row["precision_of_hires"] = tp / hires if hires else np.nan
        if "quality_score" in sub.columns:
            row["mean_perf_of_hired"] = float(sub.quality_score[d == 1].mean()) if hires else np.nan
        if has_time:
            t = per_cand_time.loc[p]
            is_h, is_ai = p.startswith(tuple(human_prefix)), p.startswith(tuple(ai_prefix))
            rm = float(t.mean()) if is_h else 0.0
            row["reviewer_min_per_candidate"] = rm
            row["reviewer_min_sd"] = float(t.std()) if is_h else 0.0
            cpc = rm / 60 * hourly_rate + (ai_cost if is_ai else 0.0)
            row["cost_per_candidate"] = cpc
            row["total_cost"] = cpc * n
            row["cost_per_hire"] = cpc * n / hires if hires else np.nan
            row["cost_per_good_hire"] = cpc * n / tp if tp else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    if has_time and ref in set(out.pipeline):
        r0 = out.loc[out.pipeline == ref].iloc[0]
        out["time_saving_vs_ref_pct"] = 100 * (1 - out.reviewer_min_per_candidate / r0.reviewer_min_per_candidate)
        out["cost_per_hire_relative_to_ref"] = out.cost_per_hire / r0.cost_per_hire
        if ao_name in set(out.pipeline):
            ao_saving = r0.reviewer_min_per_candidate - out.loc[out.pipeline == ao_name, "reviewer_min_per_candidate"].iloc[0]
            if ao_saving > 0:
                out["share_of_ao_saving_retained"] = (r0.reviewer_min_per_candidate - out.reviewer_min_per_candidate) / ao_saving
    return out


# --------------------------------------------------------------------------
# 5. Pairwise tests (Table 2)
# --------------------------------------------------------------------------
def wide(cand, pipelines, col):
    w = cand.pivot(index="candidate_id", columns="pipeline", values=col)
    return w[[p for p in pipelines if p in w.columns]]


def pairwise_tests(cand, pipelines, pairs=None):
    rows = []
    ws = wide(cand, pipelines, "score") if "score" in cand.columns else None
    wd = wide(cand, pipelines, "decision")
    wy = cand.drop_duplicates("candidate_id").set_index("candidate_id")["quality_label"]
    wq = (cand.drop_duplicates("candidate_id").set_index("candidate_id")["quality_score"]
          if "quality_score" in cand.columns else wy)
    avail = [p for p in pipelines if p in wd.columns]
    for a, b in (pairs if pairs is not None else combinations(avail, 2)):
        common = wd[[a, b]].dropna().index
        if ws is not None:
            common = common.intersection(ws[[a, b]].dropna().index)
        y = wy.loc[common].values.astype(int)
        row = {"comparison": f"{a} vs {b}", "n_shared": len(common)}
        if ws is not None and len(np.unique(y)) == 2:
            dauc, z, p = delong_pair_test(ws.loc[common, a].values, ws.loc[common, b].values, y)
            row.update(dAUC=dauc, DeLong_Z=z, DeLong_p=p)
            r12 = stats.pearsonr(ws.loc[common, a], wq.loc[common])[0]
            r13 = stats.pearsonr(ws.loc[common, b], wq.loc[common])[0]
            r23 = stats.pearsonr(ws.loc[common, a], ws.loc[common, b])[0]
            t, pv, q = williams_test(r12, r13, r23, len(common))
            row.update(d_validity=r12 - r13, Williams_t=t, Williams_p=pv, Cohens_q=q)
        ca = (wd.loc[common, a].values == y).astype(int)
        cb = (wd.loc[common, b].values == y).astype(int)
        b01, c01, pm = mcnemar_exact(ca, cb)
        row.update(McNemar_a_only_correct=b01, McNemar_b_only_correct=c01, McNemar_p=pm)
        rows.append(row)
    out = pd.DataFrame(rows)
    for col in ["DeLong_p", "Williams_p", "McNemar_p"]:
        if col in out:
            out[col + "_holm"] = holm(out[col].values)
    return out


# --------------------------------------------------------------------------
# 6. Fairness table (Table 3)
# --------------------------------------------------------------------------
def fairness_table(cand, pipelines, group_cols, n_boot, seed):
    rows = []
    for p in pipelines:
        sub = cand[cand.pipeline == p].reset_index(drop=True)
        if sub.empty:
            continue
        y, d = sub.quality_label.values.astype(int), sub.decision.values.astype(int)
        for g in group_cols:
            gv = sub[g].values
            for name, fn in (("DPD", dpd), ("EOD", eod)):
                est = fn(d, y, gv)
                lo, hi, how = boot_ci(lambda i: fn(d[i], y[i], gv[i]), len(sub), n_boot, seed)
                rows.append({"pipeline": p, "attribute": g, "metric": name,
                             "gap": est, "ci_lo": lo, "ci_hi": hi, "ci_method": how})
    return pd.DataFrame(rows)


def fairness_diffs(cand, pipelines, group_cols, n_boot, seed):
    rows = []
    wd = wide(cand, pipelines, "decision")
    first = cand.drop_duplicates("candidate_id").set_index("candidate_id")
    avail = [p for p in pipelines if p in wd.columns]
    for a, b in combinations(avail, 2):
        common = wd[[a, b]].dropna().index
        y = first.loc[common, "quality_label"].values.astype(int)
        da, db = wd.loc[common, a].values.astype(int), wd.loc[common, b].values.astype(int)
        for g in group_cols:
            gv = first.loc[common, g].values
            for name, fn in (("DPD", dpd), ("EOD", eod)):
                est = fn(da, y, gv) - fn(db, y, gv)
                lo, hi, how = boot_ci(lambda i: fn(da[i], y[i], gv[i]) - fn(db[i], y[i], gv[i]),
                                      len(common), n_boot, seed)
                rows.append({"comparison": f"{a} - {b}", "attribute": g, "metric": name,
                             "gap_difference": est, "ci_lo": lo, "ci_hi": hi,
                             "significant_95": bool(lo > 0 or hi < 0), "ci_method": how})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 7. HAC confidence-band / override analysis (Table 4)
# --------------------------------------------------------------------------
def _gee_table(model):
    ci = model.conf_int()
    t = pd.DataFrame({"coef": model.params, "std_err": model.bse, "z": model.tvalues,
                      "p": model.pvalues, "ci_lo": ci[0], "ci_hi": ci[1]})
    return t.reset_index().rename(columns={"index": "term"})


def override_analysis(raw, hac_name, alpha, beta, ao_name):
    """Per-band override table plus two GEE regressions clustered on reviewer.

    Table A (logistic): P(final decision correct) ~ band (ref = high) + AI recommendation correct.
                        Reports coefficient, SE, z, p, 95% CI and odds ratio.
    Table B (identity): value added by the human = correct(final) - correct(AI alone)  ~ band (ref = high).
                        A positive coefficient means humans add more value in that band than in the high band.
    """
    need = {"ai_confidence", "ai_decision"}
    if not need.issubset(raw.columns):
        return None, None, None
    h = raw[(raw.pipeline == hac_name)].dropna(subset=["ai_confidence", "ai_decision"]).copy()
    if h.empty:
        return None, None, None
    h["band"] = pd.cut(h.ai_confidence, [-np.inf, alpha, beta, np.inf], right=False, labels=["low", "mid", "high"])
    h["override"] = (h.decision != h.ai_decision).astype(int)
    h["final_correct"] = (h.decision == h.quality_label).astype(int)
    h["ai_correct"] = (h.ai_decision == h.quality_label).astype(int)
    h["value_added"] = h.final_correct - h.ai_correct
    h["override_helped"] = ((h.override == 1) & (h.final_correct == 1)).astype(int)
    h["override_harmed"] = ((h.override == 1) & (h.ai_correct == 1) & (h.final_correct == 0)).astype(int)
    tab = h.groupby("band", observed=True).agg(
        n=("decision", "size"), override_rate=("override", "mean"),
        final_accuracy=("final_correct", "mean"), ai_accuracy=("ai_correct", "mean"),
        mean_value_added=("value_added", "mean"),
        overrides_that_helped=("override_helped", "sum"),
        overrides_that_harmed=("override_harmed", "sum")).reset_index()
    tab["net_accuracy_gain_human_vs_ai"] = tab.final_accuracy - tab.ai_accuracy
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        cl = h["reviewer_id"] if "reviewer_id" in h.columns and h["reviewer_id"].astype(str).str.len().gt(0).all() \
            else h["candidate_id"]
        m1 = smf.gee("final_correct ~ C(band, Treatment('high')) + ai_correct", groups=cl, data=h,
                     family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        t1 = _gee_table(m1)
        t1["odds_ratio"] = np.exp(t1.coef)
        t1["or_lo"], t1["or_hi"] = np.exp(t1.ci_lo), np.exp(t1.ci_hi)
        m2 = smf.gee("value_added ~ C(band, Treatment('high'))", groups=cl, data=h,
                     family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        t2 = _gee_table(m2)
    except Exception as e:  # statsmodels missing or non-convergence
        t1 = t2 = pd.DataFrame({"note": [f"GEE skipped: {e}"]})
    return tab, t1, t2


def hypothesis_summary(t1, pw, fair, fdiff, bands, gee_value, pipes=("HO", "AO", "HAC")):
    """Plain-language verdict for H1-H4 computed from the result tables (nothing typed by hand)."""
    ho, ao, hac = pipes
    rows = []
    # H1: HAC > AO > HO on AUC and validity, with Holm-corrected tests
    g = t1.set_index("pipeline")
    order_ok = all(g.loc[hac, c] > g.loc[ao, c] > g.loc[ho, c] for c in ["AUC", "validity_r"])
    def p_of(a, b, col):
        r = pw[pw.comparison.isin([f"{a} vs {b}", f"{b} vs {a}"])]
        return float(r[col].iloc[0]) if len(r) else np.nan
    p_ha, p_hh = p_of(hac, ao, "DeLong_p_holm"), p_of(hac, ho, "DeLong_p_holm")
    if order_ok and p_ha < .05 and p_hh < .05:
        verdict = "Supported"
    elif g.loc[hac, "AUC"] > max(g.loc[ao, "AUC"], g.loc[ho, "AUC"]):
        verdict = "Partially supported"
    else:
        verdict = "Not supported"
    rows.append(("H1", verdict, f"AUC {g.loc[ho,'AUC']:.3f}/{g.loc[ao,'AUC']:.3f}/{g.loc[hac,'AUC']:.3f} (HO/AO/HAC); "
                 f"Holm p HAC-vs-AO={p_ha:.3f}, HAC-vs-HO={p_hh:.3f}"))
    # H2: AO has the largest gap and HAC a smaller gap than AO, for every attribute x metric
    f = fair[fair.pipeline.isin(pipes)]
    cells, ao_worst, hac_lt_ao = 0, 0, 0
    notes = []
    for (att, met), grp in f.groupby(["attribute", "metric"]):
        gp = grp.set_index("pipeline").gap
        cells += 1
        worst = gp.idxmax()
        ao_worst += int(worst == ao)
        hac_lt_ao += int(gp[hac] < gp[ao])
        notes.append(f"{att}/{met}: largest={worst}")
    verdict = "Supported" if ao_worst == cells and hac_lt_ao == cells else \
        ("Not supported" if ao_worst == 0 else "Partially supported")
    rows.append(("H2", verdict, f"AO largest gap in {ao_worst}/{cells} attribute-metric cells; HAC < AO in "
                 f"{hac_lt_ao}/{cells}. " + "; ".join(notes)))
    # H3: AO saves the most reviewer time; HAC keeps a majority but not all of the saving
    share = float(g.loc[hac, "share_of_ao_saving_retained"]) if "share_of_ao_saving_retained" in g else np.nan
    rows.append(("H3", "Supported" if 0.5 < share < 1 else "Not supported",
                 f"HAC retains {100*share:.1f}% of the reviewer-time saving that AO achieves over HO"))
    # H4: human value added is larger in the low band than the high band
    if gee_value is not None and "term" in gee_value:
        low = gee_value[gee_value.term.str.contains(r"\[T\.low\]")]
        hi_mean = bands.set_index("band").loc["high", "mean_value_added"]
        if len(low):
            cl = low.iloc[0]
            ok = cl.coef > 0 and cl.p < .05
            rows.append(("H4", "Supported" if ok else "Not supported",
                         f"low-minus-high difference in mean value added = {cl.coef:+.3f} (SE {cl.std_err:.3f}, "
                         f"p = {cl.p:.3f}); mean value added in the high band = {hi_mean:+.3f}"))
    return pd.DataFrame(rows, columns=["hypothesis", "verdict", "evidence"])


# --------------------------------------------------------------------------
# 8. Threshold sensitivity (Table 5)
# --------------------------------------------------------------------------
def threshold_sensitivity(cand, pipelines, group_cols, gamma, thresholds):
    rows = []
    if "score" not in cand.columns:
        return pd.DataFrame()
    for p in pipelines:
        sub = cand[cand.pipeline == p].dropna(subset=["score"])
        if sub.empty:
            continue
        y = sub.quality_label.values.astype(int)
        for t in thresholds:
            d = (sub.score.values >= t).astype(int)
            f1, _, rec = f1_prec_rec(y, d)
            row = {"pipeline": p, "threshold": t, "F1": f1, "recall": rec,
                   "selection_rate": d.mean(),
                   "utility_U": int(((d == 1) & (y == 1)).sum()) - gamma * int(((d == 1) & (y == 0)).sum())}
            for g in group_cols:
                row[f"DPD_{g}"] = dpd(d, y, sub[g].values)
                row[f"EOD_{g}"] = eod(d, y, sub[g].values)
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 9. Inter-rater reliability (one-way ICC, handles unbalanced raters)
# --------------------------------------------------------------------------
def icc_oneway(raw, pipeline, col="score"):
    if "reviewer_id" not in raw.columns or col not in raw.columns:
        return None
    s = raw[raw.pipeline == pipeline].dropna(subset=[col, "reviewer_id"])
    grp = s.groupby("candidate_id")[col]
    ks = grp.size()
    keep = ks[ks >= 2].index
    if len(keep) < 5:
        return None
    s = s[s.candidate_id.isin(keep)]
    grp = s.groupby("candidate_id")[col]
    n, ks = grp.ngroups, grp.size().values
    N = ks.sum()
    gm = s[col].mean()
    ssb = (grp.size() * (grp.mean() - gm) ** 2).sum()
    ssw = ((s[col] - grp.transform("mean")) ** 2).sum()
    msb, msw = ssb / (n - 1), ssw / (N - n)
    k0 = (N - (ks**2).sum() / N) / (n - 1)
    icc1 = (msb - msw) / (msb + (k0 - 1) * msw)
    icck = (msb - msw) / msb
    return {"pipeline": pipeline, "n_candidates_multi_rated": int(n),
            "mean_raters_per_candidate": float(ks.mean()),
            "ICC1_single_rater": float(icc1), "ICC1k_average_rater": float(icck)}


# --------------------------------------------------------------------------
# 10. Figures
# --------------------------------------------------------------------------
def make_figures(t1, fair, cand, pipelines, outdir, group_cols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    plt.rcParams["font.family"] = "serif"
    pal = ["#2e75b6", "#2a9d8f", "#7b4397", "#c9a227", "#7f7f7f", "#b3261e", "#1f3864"]
    names = list(t1.pipeline)
    x = np.arange(len(names))

    # Fig: accuracy
    if {"AUC", "F1", "validity_r"}.issubset(t1.columns):
        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        w = 0.26
        for k, (col, lab, c) in enumerate([("AUC", "AUC", "#1f3864"), ("F1", "F1-score", "#2e75b6"),
                                            ("validity_r", "Validity r", "#c9a227")]):
            bars = ax.bar(x + (k - 1) * w, t1[col], w, label=lab, color=c)
            for r in bars:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01,
                        f"{r.get_height():.2f}", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(names)
        ax.set_ylabel("Score"); ax.legend(frameon=False)
        ax.set_title("Predictive accuracy and criterion-related validity", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(f"{outdir}/fig_accuracy.png", dpi=300); plt.close(fig)

    # Fig: fairness
    if fair is not None and not fair.empty:
        fig, axes = plt.subplots(1, len(group_cols), figsize=(5 * len(group_cols), 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, g in zip(axes, group_cols):
            sub = fair[fair.attribute == g]
            for k, m in enumerate(["DPD", "EOD"]):
                s = sub[sub.metric == m].set_index("pipeline").reindex(names)
                yerr = np.vstack([s.gap - s.ci_lo, s.ci_hi - s.gap]).clip(min=0)
                ax.bar(x + (k - 0.5) * 0.35, s.gap, 0.35, yerr=yerr, capsize=2,
                       label={"DPD": "Demographic parity diff.", "EOD": "Equal opportunity diff."}[m],
                       color=["#2e75b6", "#b3261e"][k], alpha=0.9)
            ax.set_xticks(x); ax.set_xticklabels(names); ax.set_title(g, weight="bold")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Fairness gap (95% CI)"); axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle("Subgroup fairness gaps by pipeline", weight="bold")
        fig.tight_layout(); fig.savefig(f"{outdir}/fig_fairness.png", dpi=300); plt.close(fig)

    # Fig: efficiency vs quality
    if {"reviewer_min_per_candidate", "mean_perf_of_hired"}.issubset(t1.columns):
        fig, ax1 = plt.subplots(figsize=(8.6, 4.6))
        ax1.bar(x, t1.reviewer_min_per_candidate, 0.5, color=pal[: len(x)], alpha=0.85)
        ax1.set_ylabel("Reviewer minutes per candidate"); ax1.set_xticks(x); ax1.set_xticklabels(names)
        ax2 = ax1.twinx()
        ax2.plot(x, t1.mean_perf_of_hired, "o-", color="#b3261e", lw=2)
        ax2.set_ylabel("Mean performance of hired (SD units)", color="#b3261e")
        ax1.set_title("Efficiency vs decision quality", weight="bold")
        fig.tight_layout(); fig.savefig(f"{outdir}/fig_efficiency_quality.png", dpi=300); plt.close(fig)

    # Fig: ROC
    if "score" in cand.columns:
        fig, ax = plt.subplots(figsize=(5.4, 5))
        for k, p in enumerate(names):
            s = cand[cand.pipeline == p].dropna(subset=["score"])
            y = s.quality_label.values.astype(int)
            if len(np.unique(y)) == 2:
                fpr, tpr, _ = roc_curve(y, s.score.values)
                auc = t1.loc[t1.pipeline == p, "AUC"].iloc[0] if "AUC" in t1 else np.nan
                ax.plot(fpr, tpr, color=pal[k % len(pal)], lw=2, label=f"{p} (AUC={auc:.2f})")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.legend(frameon=False); ax.set_title("ROC curves", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(f"{outdir}/fig_roc.png", dpi=300); plt.close(fig)


# --------------------------------------------------------------------------
# 11. Paper snippets (numbers ready to paste into Section 6)
# --------------------------------------------------------------------------
def fmt_p(p):
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".")


def write_snippets(path, t1, pw, fair, fdiff, bands, icc, args):
    L = ["# Auto-generated numbers for the paper (verify before pasting)\n"]
    L.append("## Table 1 -> Section 6.1\n")
    for _, r in t1.iterrows():
        s = f"- **{r.pipeline}**: "
        parts = []
        if "AUC" in r and not pd.isna(r.AUC):
            parts.append(f"AUC = {r.AUC:.2f} [{r.AUC_lo:.2f}, {r.AUC_hi:.2f}]")
        parts.append(f"F1 = {r.F1:.2f}")
        if "validity_r" in r and not pd.isna(r.validity_r):
            parts.append(f"r = {r.validity_r:.2f} [{r.validity_lo:.2f}, {r.validity_hi:.2f}]")
        if "reviewer_min_per_candidate" in r and not pd.isna(r.reviewer_min_per_candidate):
            parts.append(f"reviewer time = {r.reviewer_min_per_candidate:.1f} min/candidate")
        parts.append(f"U = {r.utility_U:.0f}")
        L.append(s + "; ".join(parts))
    L.append("\n## Pairwise tests -> Section 6.2 (Holm-corrected)\n")
    for _, r in pw.iterrows():
        bits = [f"n = {int(r.n_shared)}"]
        if "DeLong_Z" in r and not pd.isna(r.DeLong_Z):
            bits.append(f"DeLong Z = {r.DeLong_Z:.2f}, {fmt_p(r.DeLong_p_holm)}")
            bits.append(f"validity diff = {r.d_validity:.2f}, Williams t = {r.Williams_t:.2f}, "
                        f"{fmt_p(r.Williams_p_holm)}, q = {r.Cohens_q:.2f}")
        bits.append(f"McNemar {fmt_p(r.McNemar_p_holm)}")
        L.append(f"- {r.comparison}: " + "; ".join(bits))
    L.append("\n## Fairness -> Section 6.4\n")
    for _, r in fair.iterrows():
        L.append(f"- {r.pipeline} / {r.attribute} / {r.metric}: {r.gap:.2f} "
                 f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}] ({r.ci_method})")
    if fdiff is not None and not fdiff.empty:
        L.append("\n### Paired gap differences\n")
        for _, r in fdiff.iterrows():
            L.append(f"- {r.comparison} / {r.attribute} / {r.metric}: {r.gap_difference:+.2f} "
                     f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] significant={r.significant_95}")
    if bands is not None:
        L.append("\n## HAC confidence bands -> Section 6.4 / 6.5\n")
        L.append(bands.to_markdown(index=False, floatfmt=".3f"))
    if icc:
        L.append("\n## Inter-rater reliability -> Section 5.3\n")
        L.append(f"- {icc}")
    L.append("\n> Replace the synthetic-benchmark language in Sections 4.1, 7.5 and 8 "
             "with a description of your REAL data source, sampling, consent and ethics approval.")
    open(path, "w", encoding="utf-8").write("\n".join(L))


# --------------------------------------------------------------------------
# 12. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="CSV file (see README for schema)")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--pipelines", nargs="+", default=["HO", "AO", "HAC"],
                    help="Pipeline names in display order (add ablations/baselines here)")
    ap.add_argument("--ref", default="HO", help="Reference pipeline for relative cost / time saving")
    ap.add_argument("--hac", default="HAC", help="Name of the human-AI pipeline (for override analysis)")
    ap.add_argument("--ao", default="AO")
    ap.add_argument("--group-cols", nargs="+", default=["gender"], help="Protected-attribute columns")
    ap.add_argument("--gamma", type=float, default=1.5, help="False-hire cost weight in utility U")
    ap.add_argument("--hourly-rate", type=float, default=40.0, help="Reviewer fully-loaded cost / hour")
    ap.add_argument("--ai-cost", type=float, default=0.05, help="AI inference cost per candidate")
    ap.add_argument("--human-pipelines", nargs="+", default=["HO", "HAC"],
                    help="Pipeline-name prefixes whose time_minutes are human reviewer time (costed hourly)")
    ap.add_argument("--ai-pipelines", nargs="+", default=["AO", "HAC"],
                    help="Pipeline-name prefixes that incur the per-case AI cost")
    ap.add_argument("--alpha", type=float, default=0.15, help="Low/mid confidence cut-point")
    ap.add_argument("--beta", type=float, default=0.40, help="Mid/high confidence cut-point")
    ap.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples (paper used 10000)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    raw = load_data(args.data, args.group_cols)
    report = data_quality_report(raw, args.group_cols, args.pipelines)
    print(report)
    open(f"{args.outdir}/data_quality_report.txt", "w", encoding="utf-8").write(report)
    if "[ERROR]" in report:
        sys.exit("\nFix the [ERROR] items above and re-run.")
    if "demo" in os.path.basename(args.data).lower():
        print("\n*** DEMO DATA DETECTED: these results are synthetic and must NOT be reported "
              "as real findings. ***\n")

    raw = raw.dropna(subset=["decision", "quality_label"])
    pipes = [p for p in args.pipelines if p in set(raw.pipeline)]
    cand = aggregate_to_candidate(raw, args.group_cols)

    t1 = pipeline_table(cand, raw, pipes, args.ref, args.gamma, args.hourly_rate, args.ai_cost,
                        tuple(args.human_pipelines), tuple(args.ai_pipelines), args.ao)
    core = [p for p in (args.ref, args.ao, args.hac) if p in pipes]
    pw = pairwise_tests(cand, core)                      # Holm over the three headline comparisons
    abl = [(args.hac, p) for p in pipes if p.startswith(args.hac + "_")]
    pw_abl = pairwise_tests(cand, pipes, pairs=abl) if abl else None   # Holm over the ablation comparisons
    fair = fairness_table(cand, pipes, args.group_cols, args.n_boot, args.seed)
    fdiff = fairness_diffs(cand, core, args.group_cols, args.n_boot, args.seed)
    bands, gee, gee_value = override_analysis(raw, args.hac, args.alpha, args.beta, args.ao)
    sens = threshold_sensitivity(cand, pipes, args.group_cols, args.gamma, np.arange(0.3, 0.71, 0.05))
    icc = icc_oneway(raw, args.ref)

    hyp = hypothesis_summary(t1, pw, fair, fdiff, bands, gee_value, tuple(pipes[:3])) \
        if {"HO", "AO", "HAC"} <= set(pipes) and bands is not None else None
    for name, tab in [("table6_hypotheses", hyp), ("table1_main", t1), ("table2_pairwise_tests", pw), ("table2b_ablation_tests", pw_abl), ("table3_fairness", fair),
                      ("table3b_fairness_pairwise_diff", fdiff), ("table4_hac_bands", bands),
                      ("table4b_hac_gee_logit", gee), ("table4c_hac_gee_value_added", gee_value), ("table5_threshold_sensitivity", sens)]:
        if tab is not None and len(tab):
            tab.to_csv(f"{args.outdir}/{name}.csv", index=False)
    json.dump({"icc": icc, "args": vars(args)}, open(f"{args.outdir}/results.json", "w"), indent=2)

    make_figures(t1, fair, cand, pipes, args.outdir, args.group_cols)
    write_snippets(f"{args.outdir}/paper_snippets.md", t1, pw, fair, fdiff, bands, icc, args)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== TABLE 1 ===\n", t1.round(3).to_string(index=False))
    print("\n=== PAIRWISE TESTS ===\n", pw.round(4).to_string(index=False))
    print("\n=== FAIRNESS ===\n", fair.round(3).to_string(index=False))
    if bands is not None:
        print("\n=== HAC BANDS ===\n", bands.round(3).to_string(index=False))
    print(f"\nAll outputs written to: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
