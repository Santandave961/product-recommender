"""
Turn Amazon Reviews 2023 files into the files the recommender expects.

Download ONE category from the McAuley Lab dataset (Hugging Face:
McAuley-Lab/Amazon-Reviews-2023). You need two files for that category:
    - the reviews file:   e.g. All_Beauty.jsonl      (or .jsonl.gz)
    - the metadata file:  e.g. meta_All_Beauty.jsonl (or .jsonl.gz)

Outputs:
    products.csv      product_id, title, category, description, avg_rating, num_ratings
    interactions.csv  user_id, product_id, rating, timestamp   (for Hit Rate@K later)

Usage:
    python prepare_data.py --reviews All_Beauty.jsonl --meta meta_All_Beauty.jsonl \
        --max-reviews 150000
"""
import argparse
import json
import gzip
import pandas as pd


def read_jsonl(path, max_rows=None, keep=None):
    """Stream a .jsonl / .jsonl.gz file, keeping only the fields in `keep`."""
    opener = gzip.open if path.endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_rows and i >= max_rows:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append({k: rec.get(k) for k in keep} if keep else rec)
    return pd.DataFrame(rows)


def to_text(value):
    """Metadata fields like description/features are lists of strings."""
    if isinstance(value, list):
        return " ".join(str(v) for v in value if v)
    return str(value) if isinstance(value, str) else ""


def pick_category(row):
    cats = row["categories"]
    if isinstance(cats, list) and len(cats) > 0:
        return cats[0]
    return row["main_category"] if isinstance(row["main_category"], str) else "Unknown"


def main(args):
    # ---------- 1. Reviews (interactions) ----------
    reviews = read_jsonl(
        args.reviews,
        max_rows=args.max_reviews,
        keep=["user_id", "parent_asin", "rating", "timestamp"],
    )
    reviews = reviews.dropna(subset=["user_id", "parent_asin", "rating"])
    reviews = reviews.drop_duplicates(subset=["user_id", "parent_asin"])
    reviews = reviews.rename(columns={"parent_asin": "product_id"})
    print(f"Reviews loaded: {len(reviews):,}")

    # ---------- 2. Metadata (products) ----------
    meta = read_jsonl(
        args.meta,
        keep=[
            "parent_asin", "title", "main_category", "categories",
            "description", "features", "average_rating", "rating_number",
        ],
    )
    meta = meta.dropna(subset=["parent_asin", "title"])
    meta = meta.drop_duplicates(subset=["parent_asin"])
    meta = meta.rename(columns={"parent_asin": "product_id"})

    # keep only products that appear in the review sample
    meta = meta[meta["product_id"].isin(reviews["product_id"])].copy()

    # ---------- 3. Build the columns the recommender expects ----------
    meta["category"] = meta.apply(pick_category, axis=1)
    meta["description"] = (
        meta["description"].apply(to_text) + " " + meta["features"].apply(to_text)
    ).str.strip()
    meta["title"] = meta["title"].astype(str).str.strip()

    products = meta.rename(
        columns={"average_rating": "avg_rating", "rating_number": "num_ratings"}
    )[["product_id", "title", "category", "description", "avg_rating", "num_ratings"]]

    products["avg_rating"] = pd.to_numeric(products["avg_rating"], errors="coerce")
    products["num_ratings"] = pd.to_numeric(products["num_ratings"], errors="coerce")
    products = products.dropna(subset=["avg_rating", "num_ratings"])

    # ---------- 4. Clean ----------
    # drop products with no usable text (content-based needs words)
    products = products[(products["title"].str.len() > 3)]
    products = products[
        (products["description"].str.len() > 0) | (products["category"] != "Unknown")
    ]
    # drop duplicate titles so title lookups in the recommender are unambiguous
    products = products.drop_duplicates(subset=["title"])
    # keep products with a minimum number of ratings
    products = products[products["num_ratings"] >= args.min_ratings]
    products["num_ratings"] = products["num_ratings"].astype(int)

    # keep interactions only for products we kept
    interactions = reviews[reviews["product_id"].isin(products["product_id"])]

    # ---------- 5. Save ----------
    products.to_csv("products.csv", index=False)
    interactions.to_csv("interactions.csv", index=False)
    print(f"products.csv: {len(products):,} products")
    print(f"interactions.csv: {len(interactions):,} interactions, "
          f"{interactions['user_id'].nunique():,} users")
    print(products.head(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reviews", required=True, help="reviews .jsonl or .jsonl.gz")
    p.add_argument("--meta", required=True, help="metadata .jsonl or .jsonl.gz")
    p.add_argument("--max-reviews", type=int, default=150000,
                   help="read only the first N reviews (50k-200k is a good range)")
    p.add_argument("--min-ratings", type=int, default=5,
                   help="drop products with fewer ratings than this")
    main(p.parse_args())