"""
Offline evaluation: Hit Rate@K for random, popularity, content-based and hybrid.

Method (leave-last-out):
  - Take users with 2+ interactions, ordered by time.
  - Hold out the user's LAST product as the target.
  - Use the SECOND-TO-LAST product as the "seed" for content/hybrid models.
  - Recommend K products (excluding anything the user already interacted with).
  - Hit = the held-out product is in the top K.

Run from the same folder as recommender.py, products.csv, interactions.csv:
    python evaluate.py
    python evaluate.py --users 5000 --alpha 0.7
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import linear_kernel

import recommender as rec  # reuses df, tfidf_matrix and pop_scaled from your script

KS = (5, 10, 20)


def main(args):
    df = rec.df
    tfidf_matrix = rec.tfidf_matrix
    pop = df["pop_scaled"].values
    pid_to_idx = pd.Series(df.index, index=df["product_id"]).to_dict()

    # ---------- load interactions ----------
    inter = pd.read_csv("interactions.csv")
    inter = inter[inter["product_id"].isin(pid_to_idx)]
    inter = inter.sort_values(["user_id", "timestamp"])

    counts = inter.groupby("user_id").size()
    eligible = counts[counts >= 2].index
    print(f"Users with 2+ interactions: {len(eligible):,}")

    rng = np.random.default_rng(42)
    if len(eligible) > args.users:
        eligible = rng.choice(eligible, size=args.users, replace=False)
    print(f"Evaluating on {len(eligible):,} users\n")

    user_items = (
        inter[inter["user_id"].isin(eligible)]
        .groupby("user_id")["product_id"]
        .apply(list)
    )

    methods = ["random", "popularity", "content", "hybrid"]
    hits = {m: {k: 0 for k in KS} for m in methods}
    n = 0
    kmax = max(KS)

    for items in user_items:
        idxs = [pid_to_idx[p] for p in items]
        target, seed, history = idxs[-1], idxs[-2], idxs[:-1]
        if target in history:       # user re-bought something; skip, not a fair test
            continue
        n += 1

        sims = linear_kernel(tfidf_matrix[seed], tfidf_matrix).flatten()
        scores = {
            "random": rng.random(len(df)),
            "popularity": pop.copy(),
            "content": sims,
            "hybrid": args.alpha * sims + (1 - args.alpha) * pop,
        }

        for m, s in scores.items():
            s = s.copy()
            s[history] = -np.inf    # never recommend what the user already has
            top = np.argpartition(-s, kmax)[:kmax]
            top = top[np.argsort(-s[top])]
            for k in KS:
                if target in top[:k]:
                    hits[m][k] += 1

    # ---------- report ----------
    rows = []
    for m in methods:
        row = {"model": m}
        for k in KS:
            row[f"HitRate@{k}"] = round(hits[m][k] / n, 4)
        rows.append(row)
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    result.to_csv("results.csv", index=False)
    print(f"\nUsers evaluated: {n:,}  (saved to results.csv)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--users", type=int, default=3000,
                   help="max number of users to evaluate (keeps it fast)")
    p.add_argument("--alpha", type=float, default=0.7,
                   help="hybrid weight on similarity (rest goes to popularity)")
    main(p.parse_args())