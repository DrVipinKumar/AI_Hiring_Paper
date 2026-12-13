#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_demo_data.py
---------------------
Creates a SYNTHETIC CSV in the exact schema expected by analyze_hiring.py so you can
test that the code runs end-to-end BEFORE you load real data.

!!  The numbers it produces are random. NEVER report them as real findings.  !!

  python generate_demo_data.py --n 400 --out demo_data.csv
"""
import argparse
import numpy as np
import pandas as pd


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--reviewers", type=int, default=12)
    ap.add_argument("--out", default="demo_data.csv")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    n = a.n
    q = rng.normal(size=n)                                   # latent job-relevant quality
    gender = rng.choice(["F", "M"], n, p=[0.42, 0.58])
    region = rng.choice(["Metro", "Non-metro"], n, p=[0.55, 0.45])
    role = rng.choice(["Software", "Analytics"], n)
    quality_score = 0.8 * q + rng.normal(0, 0.6, n)          # 6-month performance composite
    y = (quality_score > 0.15).astype(int)                   # good-hire label

    rows = []
    for i in range(n):
        cid = f"C{i:04d}"
        base = dict(candidate_id=cid, quality_label=int(y[i]), quality_score=float(quality_score[i]),
                    gender=gender[i], region=region[i], role_family=role[i])

        # ---- AI-only: decent signal + small gender-linked bias
        s_ao = sigmoid(1.6 * q[i] + rng.normal(0, 0.9) - (0.35 if gender[i] == "F" else 0))
        conf = min(1.0, abs(s_ao - 0.5) * 2)
        d_ao = int(s_ao >= 0.5)
        rows.append({**base, "pipeline": "AO", "score": s_ao, "decision": d_ao,
                     "time_minutes": abs(rng.normal(0.9, 0.1)), "reviewer_id": ""})

        # ---- Human-only: noisier, 2-3 reviewers each
        for r in rng.choice(a.reviewers, size=rng.integers(2, 4), replace=False):
            s_ho = sigmoid(1.0 * q[i] + rng.normal(0, 1.1) - (0.15 if region[i] == "Non-metro" else 0))
            rows.append({**base, "pipeline": "HO", "score": s_ho, "decision": int(s_ho >= 0.5),
                         "time_minutes": abs(rng.normal(18, 3)), "reviewer_id": f"R{r:02d}"})

        # ---- Human-AI: human reviews AI output, overrides more when low confidence
        r = rng.integers(0, a.reviewers)
        human_view = sigmoid(1.0 * q[i] + rng.normal(0, 1.0))
        w = 0.35 if conf >= 0.4 else 0.65                    # human weight higher when AI is unsure
        s_hac = (1 - w) * s_ao + w * human_view
        d_hac = int(s_hac >= 0.5)
        t = abs(rng.normal(1.1, 0.3)) if conf >= 0.4 else abs(rng.normal(6.4, 1.2))
        rows.append({**base, "pipeline": "HAC", "score": s_hac, "decision": d_hac,
                     "time_minutes": t, "reviewer_id": f"R{r:02d}",
                     "ai_decision": d_ao, "ai_confidence": conf})

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df)} rows ({n} candidates) to {a.out}  -- SYNTHETIC DEMO DATA ONLY")


if __name__ == "__main__":
    main()
