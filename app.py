"""
Streamlit demo for the product recommender.

Start the API first (python -m uvicorn api:app --reload), then:
    streamlit run app.py
"""
import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Product Recommender", page_icon="🛒", layout="wide")
st.title("🛒 Product Recommender")
st.caption("Popularity + content-based hybrid on Amazon Beauty data")


def call_api(path, **params):
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"Could not reach the API at {API_URL}. Is it running? ({e})")
        st.stop()


def show_products(items, score_label="Score"):
    for p in items:
        with st.container(border=True):
            st.markdown(f"**{p['title'][:140]}**")
            cols = st.columns(4)
            cols[0].write(f"⭐ {p['avg_rating']:.1f}")
            cols[1].write(f"🗳️ {int(p['num_ratings']):,} ratings")
            cols[2].write(p["category"])
            if "score" in p:
                cols[3].write(f"{score_label}: {p['score']}")


with st.sidebar:
    st.header("Settings")
    n = st.slider("Number of recommendations", 3, 20, 8)
    alpha = st.slider(
        "Similarity vs popularity", 0.0, 1.0, 0.7, 0.05,
        help="1.0 = only similar products, 0.0 = only popular products",
    )

tab1, tab2 = st.tabs(["Find similar products", "Most popular"])

with tab1:
    query = st.text_input("Search for a product", placeholder="e.g. eye patch, lipstick, shampoo")
    if query and len(query) >= 2:
        matches = call_api("/search", q=query, limit=15)["results"]
        if not matches:
            st.info("No products matched that search.")
        else:
            labels = {m["product_id"]: m["title"][:110] for m in matches}
            chosen = st.selectbox(
                "Pick a product", options=list(labels.keys()), format_func=lambda x: labels[x]
            )
            if st.button("Recommend", type="primary"):
                data = call_api("/recommend", product_id=chosen, n=n, alpha=alpha)
                st.subheader("Because you picked:")
                show_products([data["seed"]])
                st.subheader("You might also like:")
                show_products(data["results"])

with tab2:
    st.subheader("Top products overall")
    show_products(call_api("/popular", n=n)["results"], score_label="Popularity")