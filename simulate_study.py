#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simulate_study.py
=================
Simulation engine for the paper on Human-Only (HO), AI-Only (AO) and
Human-AI Collaborative (HAC) hiring pipelines.

Everything in this file is an ASSUMPTION about how a hiring process might work.
No real applicants and no real recruiters are involved. The 45 "reviewers" are
simulated agents. Every number reported in the paper is produced by running this
code (see run_all.py), so the manuscript and the code cannot disagree.

Pipelines produced
------------------
HO              two simulated reviewers judge every candidate independently, then average
AO              gradient-boosted model, threshold tau
AO_NoText       same model without the resume-text feature (shows the effect of a biased proxy)
HAC             confidence-contingent protocol (Algorithm 1, corrected order of events)
HAC_AlwaysShow  ablation: AI recommendation shown first for every candidate, one reviewer
HAC_NoConsult   ablation: low-confidence cases get one reviewer instead of two
HAC_NoIndep     ablation: mid-confidence cases show the AI score before the reviewer judges
RAND            random selection at the base rate

Algorithm 1 (order of events)
-----------------------------
 high  (c >= beta)        : AI score and recommendation are shown; reviewer accepts or overrides.
 mid   (alpha <= c < beta): reviewer records an independent judgment FIRST; only then the AI score
                            and attributions are revealed and the reviewer may revise.
 low   (c < alpha)        : two reviewers judge independently; AI score is revealed only after both
                            have recorded; they agree a joint decision.
"""
from dataclasses import dataclass, field, asdict
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass
class Params:
    # sample sizes
    n_train: int = 3000
    n_test: int = 2000
    n_reviewers: int = 45
    # population
    p_female: float = 0.42
    p_nonmetro: float = 0.45
    base_rate: float = 0.40
    perf_noise: float = 0.80
    # how strongly each observed feature is related to latent ability
    rho_assess: float = 0.45
    rho_exp: float = 0.20
    rho_edu: float = 0.15
    rho_text: float = 0.30
    rho_soft: float = 0.40          # interview impression: seen by humans, NOT available to the model
    # AI-side bias assumptions (multiplied by ai_bias_scale)
    text_shift_f: float = 0.30      # resume-text score is lower for women by this many SD
    text_shift_nm: float = 0.20     # ... and for non-metro applicants
    label_bias_f: float = 0.30      # historical decisions used as training labels were biased
    label_bias_nm: float = 0.15
    ai_bias_scale: float = 1.0
    # human-side bias assumptions (multiplied by human_bias_scale)
    rev_bias_nm_mean: float = 0.20
    rev_bias_nm_sd: float = 0.10
    rev_bias_f_mean: float = 0.05
    rev_bias_f_sd: float = 0.05
    human_bias_scale: float = 1.0
    # human information weights (assess, experience, text, soft)
    w_assess: float = 0.25
    w_exp: float = 0.15
    w_text: float = 0.30
    w_soft: float = 0.30
    rev_noise_base: float = 0.80    # reviewer noise in SD of the signal, reduced with experience
    rev_noise_per_year: float = 0.03
    # decision rule
    tau: float = 0.50
    alpha: float = 0.15
    beta: float = 0.40
    # weight reviewers give the AI score when it is visible
    w_high: float = 0.70
    w_mid: float = 0.50
    w_low: float = 0.35
    # time model (minutes of reviewer time)
    t_review: float = 15.0          # HO: one full review
    t_high: float = 2.0             # HAC: accept a high-confidence recommendation
    t_override_extra: float = 3.0   # HAC high band: written justification for an override
    t_mid_indep: float = 11.0
    t_mid_revise: float = 2.0
    t_low_each: float = 11.0
    t_low_consult: float = 5.0
    t_ai: float = 0.02              # machine time, not reviewer time
    # cost model
    rate_per_hour: float = 30.0
    ai_cost: float = 0.02
    gamma: float = 1.5              # cost of a false hire relative to a true hire (utility)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def draw_population(n, p, rng):
    theta = rng.normal(size=n)
    female = rng.random(n) < p.p_female
    nonmetro = rng.random(n) < p.p_nonmetro

    def feat(rho):
        return rho * theta + np.sqrt(1 - rho ** 2) * rng.normal(size=n)

    text = feat(p.rho_text) - p.ai_bias_scale * (p.text_shift_f * female + p.text_shift_nm * nonmetro)
    df = pd.DataFrame({
        "assess": feat(p.rho_assess), "exp": feat(p.rho_exp), "edu": feat(p.rho_edu),
        "text": text, "soft": feat(p.rho_soft),
        "female": female, "nonmetro": nonmetro,
    })
    perf = theta + p.perf_noise * rng.normal(size=n)
    df["quality_score"] = (perf - perf.mean()) / perf.std()
    cut = np.quantile(df.quality_score, 1 - p.base_rate)
    df["quality_label"] = (df.quality_score > cut).astype(int)
    # historical decisions (training labels): same performance signal, but biased against some groups
    hist = df.quality_score - p.ai_bias_scale * (p.label_bias_f * female + p.label_bias_nm * nonmetro) \
        + 0.3 * rng.normal(size=n)
    df["hist_label"] = (hist > np.quantile(hist, 1 - p.base_rate)).astype(int)
    return df


def make_reviewers(p, rng):
    k = p.n_reviewers
    exp_years = np.clip(rng.normal(7, 3, k), 1, 20).round(1)
    noise = np.clip(p.rev_noise_base - p.rev_noise_per_year * (exp_years - 7)
                    + rng.normal(0, 0.05, k), 0.4, 1.2)
    return pd.DataFrame({
        "reviewer_id": [f"R{i + 1:02d}" for i in range(k)],
        "site": rng.choice(["Site-A", "Site-B", "Site-C"], k),
        "experience_years": exp_years,
        "noise_sd": noise,
        "bias_nonmetro": np.clip(rng.normal(p.rev_bias_nm_mean, p.rev_bias_nm_sd, k), 0, None) * p.human_bias_scale,
        "bias_female": np.clip(rng.normal(p.rev_bias_f_mean, p.rev_bias_f_sd, k), 0, None) * p.human_bias_scale,
        "speed": np.exp(rng.normal(0, 0.15, k)),
    })


class HumanModel:
    """Turns candidate features into a reviewer's independent probability-like judgment."""

    def __init__(self, p, train_df):
        self.p = p
        base_tr = self._base(train_df)
        self.center = np.quantile(base_tr, 1 - p.base_rate)
        self.scale = base_tr.std()

    def _base(self, d):
        p = self.p
        return (p.w_assess * d["assess"].values + p.w_exp * d["exp"].values
                + p.w_text * d["text"].values + p.w_soft * d["soft"].values)

    def judge(self, d, rev, ridx, rng):
        r = rev.iloc[ridx]
        raw = self._base(d) + r.noise_sd.values * self.scale * rng.normal(size=len(d)) \
            - self.scale * (r.bias_nonmetro.values * d["nonmetro"].values + r.bias_female.values * d["female"].values)
        return sigmoid((raw - self.center) / (0.5 * self.scale))


def fit_ai(train, test, p, seed, use_text=True):
    cols = ["assess", "exp", "edu"] + (["text"] if use_text else [])
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                       random_state=seed)
    m.fit(train[cols], train.hist_label)
    return m.predict_proba(test[cols])[:, 1]


def simulate(seed=1, p=None):
    p = p or Params()
    rng = np.random.default_rng(seed)
    train = draw_population(p.n_train, p, rng)
    test = draw_population(p.n_test, p, rng)
    n = len(test)
    rev = make_reviewers(p, rng)
    hm = HumanModel(p, train)

    s_ai = fit_ai(train, test, p, seed)
    s_nt = fit_ai(train, test, p, seed, use_text=False)
    conf = np.abs(s_ai - p.tau) / max(p.tau, 1 - p.tau)
    band = np.where(conf >= p.beta, "high", np.where(conf >= p.alpha, "mid", "low"))
    ai_dec = (s_ai >= p.tau).astype(int)

    # reviewer assignment and independent judgments (the same reviewer judgments are reused across
    # HAC variants so that ablations differ only in the protocol, not in reviewer luck)
    r1 = rng.integers(0, p.n_reviewers, n)
    r2 = (r1 + rng.integers(1, p.n_reviewers, n)) % p.n_reviewers
    h1 = hm.judge(test, rev, r1, rng)
    h2 = hm.judge(test, rev, r2, rng)
    sp1, sp2 = rev.speed.values[r1], rev.speed.values[r2]
    tn = lambda m, s: np.clip(rng.normal(m, s, n), 0.3 * m, None)

    rows, sessions = [], []

    def add(pipe, score, dec, minutes, rid, **extra):
        d = pd.DataFrame({
            "candidate_id": [f"C{i:05d}" for i in range(n)], "pipeline": pipe, "score": score,
            "decision": dec.astype(int), "quality_label": test.quality_label.values,
            "quality_score": test.quality_score.values,
            "gender": np.where(test.female, "F", "M"), "region": np.where(test.nonmetro, "Non-metro", "Metro"),
            "time_minutes": minutes, "reviewer_id": rid})
        for k, v in extra.items():
            d[k] = v
        rows.append(d)

    rid1 = rev.reviewer_id.values[r1]
    # ---- HO: two independent reviews, averaged
    t_ho1, t_ho2 = tn(p.t_review, 3) * sp1, tn(p.t_review, 3) * sp2
    ho = (h1 + h2) / 2
    add("HO", ho, ho >= 0.5, t_ho1 + t_ho2, rid1)
    sessions += [("HO", "first", r1, h1, t_ho1), ("HO", "second", r2, h2, t_ho2)]
    # ---- AO and AO without the text feature
    add("AO", s_ai, ai_dec, np.full(n, p.t_ai), "")
    add("AO_NoText", s_nt, (s_nt >= p.tau).astype(int), np.full(n, p.t_ai), "")
    # ---- RAND
    add("RAND", rng.random(n), rng.random(n) < p.base_rate, np.zeros(n), "")

    # ---- HAC protocol (and ablations)
    def hac(name, high_w, mid_mode, low_mode):
        score = np.empty(n)
        minutes = np.empty(n)
        for_extra = {"indep_decision": np.full(n, -1)}
        hi, mi, lo = band == "high", band == "mid", band == "low"
        # high band: AI recommendation visible
        score[hi] = high_w * s_ai[hi] + (1 - high_w) * h1[hi]
        ov = ((score >= 0.5).astype(int) != ai_dec)[hi]
        minutes[hi] = tn(p.t_high, 0.5)[hi] * sp1[hi] + p.t_override_extra * ov
        # mid band
        if mid_mode == "independent_first":
            w = p.w_mid
            for_extra["indep_decision"][mi] = (h1[mi] >= 0.5).astype(int)
            minutes[mi] = (tn(p.t_mid_indep, 2.5) * sp1 + tn(p.t_mid_revise, 0.5))[mi]
        else:  # AI shown first, stronger anchoring
            w = p.w_high
            minutes[mi] = (tn(p.t_high, 0.5) * sp1 + p.t_override_extra * rng.random(n) * 0.3)[mi]
        score[mi] = w * s_ai[mi] + (1 - w) * h1[mi]
        # low band
        if low_mode == "two_reviewers":
            hc = (h1 + h2) / 2
            score[lo] = p.w_low * s_ai[lo] + (1 - p.w_low) * hc[lo]
            minutes[lo] = ((tn(p.t_low_each, 2.5) * sp1 + tn(p.t_low_each, 2.5) * sp2) + tn(p.t_low_consult, 1))[lo]
            for_extra["indep_decision"][lo] = (hc[lo] >= 0.5).astype(int)
        else:
            w = p.w_mid if low_mode == "single_independent" else p.w_high
            score[lo] = w * s_ai[lo] + (1 - w) * h1[lo]
            minutes[lo] = (tn(p.t_mid_indep, 2.5) * sp1 + tn(p.t_mid_revise, 0.5))[lo] if low_mode == "single_independent" \
                else (tn(p.t_high, 0.5) * sp1)[lo]
            for_extra["indep_decision"][lo] = (h1[lo] >= 0.5).astype(int)
        dec = score >= 0.5
        add(name, score, dec, minutes + p.t_ai, rid1, ai_decision=ai_dec, ai_confidence=conf, band=band,
            **for_extra)
        # session log (first reviewer; second reviewer only in the two-reviewer low band)
        sessions.append((name, "first", r1, np.where(mi | lo, h1, score), None))

    hac("HAC", p.w_high, "independent_first", "two_reviewers")
    hac("HAC_AlwaysShow", p.w_high, "ai_first", "ai_first")
    hac("HAC_NoConsult", p.w_high, "independent_first", "single_independent")
    hac("HAC_NoIndep", p.w_high, "ai_first", "two_reviewers")

    cand = pd.concat(rows, ignore_index=True)
    cand["band"] = cand["band"].where(cand["band"].notna(), "")

    # per-session log for HO (used for inter-rater reliability) and a reviewer-time log
    log_rows = []
    cid = np.array([f"C{i:05d}" for i in range(n)])
    for slot, ridx, h, t in [("first", r1, h1, t_ho1), ("second", r2, h2, t_ho2)]:
        log_rows.append(pd.DataFrame({
            "candidate_id": cid, "pipeline": "HO", "reviewer_id": rev.reviewer_id.values[ridx],
            "slot": slot, "score": h, "decision": (h >= 0.5).astype(int), "duration_min": t,
            "sim_day": rng.integers(1, 11, n)}))
    sess = pd.concat(log_rows, ignore_index=True)

    return {"cand": cand, "sessions": sess, "reviewers": rev, "params": asdict(p),
            "band_share": pd.Series(band).value_counts(normalize=True).to_dict()}


if __name__ == "__main__":
    out = simulate(1)
    c = out["cand"]
    print(c.groupby("pipeline").decision.mean())
    print(out["band_share"])
