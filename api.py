"""
FastAPI backend for the product recommender.

Run:   python -m uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from sklearn.metrics.pairwise import linear_kernel

import recommender as rec   # reuses df, tfidf_matrix, pop_scaled (built once at startup)

app = FastAPI(title="Product Recommender API", version="1.0")

df = rec.df
tfidf_matrix = rec.tfidf_matrix
pop = df["pop_scaled"].values
pid_to_idx = {pid: i for i, pid in enumerate(df["product_id"])}


def to_records(idx, scores=None):
    out = df.iloc[idx][["product_id", "title", "category", "avg_rating", "num_ratings"]].copy()
    if scores is not None:
        out["score"] = np.round(scores, 4)
    return out.to_dict(orient="records")


@app.get("/health")
def health():
    return {"status": "ok", "products": len(df)}


@app.get("/popular")
def popular(n: int = Query(10, ge=1, le=50)):
    """Top products by weighted rating x log(volume)."""
    idx = np.argsort(-df["popularity"].values)[:n]
    return {"results": to_records(idx, df["popularity"].values[idx])}


@app.get("/search")
def search(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=50)):
    """Find products by title keyword, so a user can pick a seed product."""
    mask = df["title"].str.contains(q, case=False, regex=False)
    idx = np.where(mask.values)[0]
    # most-rated matches first
    idx = idx[np.argsort(-df["num_ratings"].values[idx])][:limit]
    return {"results": to_records(idx)}


@app.get("/recommend")
def recommend(
    product_id: str,
    n: int = Query(10, ge=1, le=50),
    alpha: float = Query(0.7, ge=0.0, le=1.0, description="weight on similarity"),
):
    """Hybrid recommendations for a product (alpha*similarity + (1-alpha)*popularity)."""
    if product_id not in pid_to_idx:
        raise HTTPException(status_code=404, detail="Unknown product_id")
    seed = pid_to_idx[product_id]
    sims = linear_kernel(tfidf_matrix[seed], tfidf_matrix).flatten()
    score = alpha * sims + (1 - alpha) * pop
    score[seed] = -np.inf   # never recommend the product itself
    top = np.argpartition(-score, n)[:n]
    top = top[np.argsort(-score[top])]
    return {
        "seed": to_records([seed])[0],
        "results": to_records(top, score[top]),
    }