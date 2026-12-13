#!/usr/bin/env python3
"""run_all.py - regenerates every result used in the paper.
   python run_all.py            # about 5-8 minutes
Outputs go to results_paper/ ; the paper builder reads results_paper/numbers.json."""
import json, os, subprocess, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import simulate_study as S
import analyze_hiring as A

OUT = "results_paper"
PIPES = ["HO", "AO", "HAC", "AO_NoText", "HAC_AlwaysShow", "HAC_NoConsult", "HAC_NoIndep", "RAND"]
PRIMARY_SEED, N_REP, GRID_REPS = 20261, 50, 8
os.makedirs(OUT, exist_ok=True)

def metrics(c, p):
    """Compact per-pipeline metrics for replication and grid runs."""
    out = {}
    for pipe, g in c.groupby("pipeline"):
        y, d = g.quality_label.values, g.decision.values
        r = {"AUC": roc_auc_score(y, g.score) if pipe != "RAND" else np.nan,
             "validity": np.corrcoef(g.score, g.quality_score)[0, 1],
             "minutes": g.time_minutes.mean() if pipe.startswith(("HO", "HAC")) else 0.0,
             "hires": d.sum(), "perf_hired": g.quality_score[d == 1].mean() if d.sum() else np.nan}
        for att in ["gender", "region"]:
            r[f"DPD_{att}"] = A.dpd(d, y, g[att].values)
            r[f"EOD_{att}"] = A.eod(d, y, g[att].values)
        tp = ((d == 1) & (y == 1)).sum(); fp = ((d == 1) & (y == 0)).sum()
        r["utility"] = tp - p.gamma * fp
        out[pipe] = r
    return out

t0 = time.time()
# ---------------- 1. primary run -> CSV -> toolkit CLI
p0 = S.Params()
sim = S.simulate(PRIMARY_SEED, p0)
sim["cand"].to_csv(f"{OUT}/simulated_candidates.csv", index=False)
sim["sessions"].to_csv(f"{OUT}/SIMULATED_reviewer_session_log.csv", index=False)
sim["reviewers"].to_csv(f"{OUT}/SIMULATED_reviewer_profiles.csv", index=False)
json.dump(sim["params"], open(f"{OUT}/simulation_parameters.json", "w"), indent=2)
cmd = [sys.executable, "analyze_hiring.py", "--data", f"{OUT}/simulated_candidates.csv", "--outdir", f"{OUT}/primary",
       "--pipelines", *PIPES, "--group-cols", "gender", "region", "--gamma", str(p0.gamma),
       "--hourly-rate", str(p0.rate_per_hour), "--ai-cost", str(p0.ai_cost),
       "--alpha", str(p0.alpha), "--beta", str(p0.beta), "--n-boot", "2000", "--seed", "42"]
subprocess.run(cmd, check=True, stdout=open(f"{OUT}/primary_console.txt", "w"))
icc = A.icc_oneway(sim["sessions"].rename(columns={"score": "score"}), "HO")
print("primary done", round(time.time() - t0), "s")

# ---------------- 2. replications (new random world each time, same parameters)
reps = []
for i in range(N_REP):
    o = S.simulate(1000 + i, S.Params(n_test=1000))
    for pipe, r in metrics(o["cand"], p0).items():
        reps.append({"rep": i, "pipeline": pipe, **r})
rep = pd.DataFrame(reps); rep.to_csv(f"{OUT}/replications.csv", index=False)
print("replications done", round(time.time() - t0), "s")

# ---------------- 3. sensitivity grid: strength of AI-side bias x strength of reviewer bias
grid = []
for ab in [0.0, 0.5, 1.0, 1.5, 2.0]:
    for hb in [0.0, 0.5, 1.0, 1.5, 2.0]:
        for i in range(GRID_REPS):
            o = S.simulate(5000 + i, S.Params(n_test=1000, ai_bias_scale=ab, human_bias_scale=hb))
            m = metrics(o["cand"], p0)
            for pipe in ["HO", "AO", "HAC"]:
                grid.append({"ai_bias": ab, "human_bias": hb, "rep": i, "pipeline": pipe, **m[pipe]})
pd.DataFrame(grid).to_csv(f"{OUT}/sensitivity_grid.csv", index=False)
print("grid done", round(time.time() - t0), "s")

json.dump({"icc": icc, "band_share": sim["band_share"], "primary_seed": PRIMARY_SEED,
           "n_rep": N_REP, "grid_reps": GRID_REPS}, open(f"{OUT}/numbers.json", "w"), indent=2)
