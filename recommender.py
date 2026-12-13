"""
Product recommender: popularity + content-based (TF-IDF) + hybrid blend.

Expected products.csv columns:
    product_id, title, category, description, avg_rating, num_ratings
Adjust the column names below to match your dataset.
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

df = pd.read_csv("products.csv").dropna(subset=["title"]).reset_index(drop=True)
df["description"] = df["description"].fillna("")
df["category"] = df["category"].fillna("")
junk = r"sticker|label|envelope|note card|mouse ears|bark|deterrent|chalkboard|stationery"
df = df[~df["title"].str.contains(junk, case=False, regex=True)].reset_index(drop=True)

# ---------- 1. Popularity (weighted rating, IMDB-style) ----------
C = df["avg_rating"].mean()                  # mean rating across all products
m = df["num_ratings"].quantile(0.95)         # min votes to be considered



def weighted_rating(row):
    v, R = row["num_ratings"], row["avg_rating"]
    return (v / (v + m)) * R + (m / (v + m)) * C

df["popularity"] = df.apply(weighted_rating, axis=1)
import numpy as np
df["popularity"] = df["popularity"] * np.log1p(df["num_ratings"])  # boost by log(num_ratings)
# scale to 0-1 so it can be blended with similarity
df["pop_scaled"] = (df["popularity"] - df["popularity"].min()) / (
    df["popularity"].max() - df["popularity"].min()
)

def top_popular(n=10, category=None):
    data = df if category is None else df[df["category"] == category]
    return data.sort_values("popularity", ascending=False)[
        ["title", "category", "popularity"]
    ].head(n)

# ---------- 2. Content-based (TF-IDF + cosine similarity) ----------
df["text"] = df["title"] + " " + df["category"] + " " + df["description"]
tfidf = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2))
tfidf_matrix = tfidf.fit_transform(df["text"])

title_to_idx = pd.Series(df.index, index=df["title"]).drop_duplicates()

def similar_products(title, n=10):
    idx = title_to_idx[title]
    sims = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    top = sims.argsort()[::-1][1 : n + 1]    # skip itself
    out = df.iloc[top][["title", "category"]].copy()
    out["similarity"] = sims[top]
    return out

# ---------- 3. Hybrid blend ----------
def hybrid(title, n=10, alpha=0.7):
    """alpha = weight on similarity; (1 - alpha) = weight on popularity."""
    idx = title_to_idx[title]
    sims = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    score = alpha * sims + (1 - alpha) * df["pop_scaled"].values
    top = score.argsort()[::-1]
    top = [i for i in top if i != idx][:n]
    out = df.iloc[top][["title", "category"]].copy()
    out["score"] = score[top]
    return out

if __name__ == "__main__":
    print("Top popular:\n", top_popular(5))
    sample = df["title"].iloc[0]
    print(f"\nSimilar to '{sample}':\n", similar_products(sample, 5))
    print(f"\nHybrid for '{sample}':\n", hybrid(sample, 5))