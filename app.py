import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Customer Segmentation & Basket Insights", page_icon="🛒", layout="wide")
st.title("🛒 Customer Segmentation & Association Mining")
st.caption("Retail analytics dashboard | K-Means clustering + Apriori association rules")

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv("data/retail_transactions.csv")

uploaded = st.sidebar.file_uploader("Upload transaction CSV (optional)", type=["csv"])
try:
    df = load_data(uploaded)
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

required = {"TransactionID", "CustomerID", "Product", "Quantity", "UnitPrice"}
if not required.issubset(df.columns):
    st.error("CSV must contain: " + ", ".join(sorted(required)))
    st.stop()

df = df.dropna(subset=["TransactionID", "CustomerID", "Product"])
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(1)
df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce").fillna(0)
df["Sales"] = df["Quantity"] * df["UnitPrice"]

st.sidebar.header("Analysis settings")
k = st.sidebar.slider("Number of customer segments (K)", 3, 6, 3)
min_support = st.sidebar.slider("Minimum support", 0.01, 0.20, 0.01, 0.01)
min_conf = st.sidebar.slider("Minimum confidence", 0.50, 1.00, 0.50, 0.05)

# Customer-level feature engineering
customer = df.groupby("CustomerID").agg(
    TotalSpend=("Sales", "sum"),
    TotalQuantity=("Quantity", "sum"),
    Transactions=("TransactionID", "nunique"),
    UniqueProducts=("Product", "nunique"),
    AvgOrderValue=("Sales", "sum")
)
customer["AvgOrderValue"] = customer["TotalSpend"] / customer["Transactions"].clip(lower=1)

features = ["TotalSpend", "TotalQuantity", "Transactions", "UniqueProducts", "AvgOrderValue"]
X = customer[features].replace([np.inf, -np.inf], np.nan).fillna(0)
scaled = StandardScaler().fit_transform(X)
model = KMeans(n_clusters=min(k, len(customer)), random_state=42, n_init=10)
customer["Segment"] = model.fit_predict(scaled).astype(str)
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(scaled)
customer["PC1"], customer["PC2"] = coords[:, 0], coords[:, 1]

# Segment labels based on spend profile
means = customer.groupby("Segment")[features].mean()
rank = means["TotalSpend"].rank(method="first")
labels = {}
for seg in means.index:
    if rank[seg] == rank.max():
        labels[seg] = "High-value"
    elif rank[seg] == rank.min():
        labels[seg] = "Budget-focused"
    else:
        labels[seg] = "Regular"
customer["SegmentName"] = customer["Segment"].map(labels)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(customer):,}")
c2.metric("Transactions", f"{df['TransactionID'].nunique():,}")
c3.metric("Products", f"{df['Product'].nunique():,}")
c4.metric("Total sales", f"₹{df['Sales'].sum():,.0f}")

tab1, tab2, tab3, tab4 = st.tabs(["Customer segments", "Segment profiles", "Association rules", "Business insights"])

with tab1:
    st.subheader("Customer cluster map")
    fig = px.scatter(customer.reset_index(), x="PC1", y="PC2", color="SegmentName",
                     hover_data=["CustomerID", "TotalSpend", "Transactions"],
                     title="K-Means customer segments (PCA projection)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Each point represents one customer. PCA reduces the customer features to two dimensions for visualization.")

with tab2:
    st.subheader("Average customer profile by segment")
    profile = customer.groupby("SegmentName")[features].mean().reset_index()
    metric = st.selectbox("Profile metric", features, index=0)
    fig = px.bar(profile, x="SegmentName", y=metric, color="SegmentName", title=f"Average {metric} by segment")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(profile.round(2), use_container_width=True)

with tab3:
    st.subheader("Frequently purchased itemsets and association rules")
    basket = df.pivot_table(index="TransactionID", columns="Product", values="Quantity",
                            aggfunc="sum", fill_value=0)
    basket = basket.gt(0)
    try:
        frequent = apriori(basket, min_support=min_support, use_colnames=True)
        if frequent.empty:
            st.warning("No frequent itemsets found. Try lowering minimum support.")
        else:
            rules = association_rules(frequent, metric="confidence", min_threshold=min_conf)
            if rules.empty:
                st.warning("No association rules meet the selected confidence. Try lowering the confidence threshold.")
            else:
                rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(list(x))))
                rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(sorted(list(x))))
                rules = rules.sort_values(["lift", "confidence"], ascending=False)
                st.dataframe(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(20).round(3),
                             use_container_width=True)
                st.caption("Support = share of baskets containing both sides; confidence = likelihood of consequent given antecedent; lift > 1 indicates a positive association.")
    except Exception as e:
        st.error(f"Apriori could not run on this data: {e}")

with tab4:
    st.subheader("Actionable business recommendations")
    st.markdown("""
    - **High-value customers:** Use loyalty tiers, early access, and personalized bundles. Promote complementary items with strong lift from the association-rules tab.
    - **Regular customers:** Use cross-sell recommendations at checkout and multi-buy offers on frequently co-purchased products.
    - **Budget-focused customers:** Offer value packs, price promotions, and essential-product bundles. Avoid broad discounts on products they already buy regularly.

    **How to use the rules:** Select rules with high confidence and lift above 1. For example, if *A → B* has high confidence, show product B when a customer adds product A to the cart. Validate campaign performance with an A/B test before scaling.
    """)
    st.subheader("Segment summary")
    summary = customer.groupby("SegmentName").agg(Customers=("Segment", "size"),
                AvgSpend=("TotalSpend", "mean"), AvgTransactions=("Transactions", "mean"),
                AvgOrderValue=("AvgOrderValue", "mean")).reset_index()
    st.dataframe(summary.round(2), use_container_width=True)

with st.expander("Dataset preview"):
    st.dataframe(df.head(100), use_container_width=True)
st.markdown("---")
st.caption("Academic demo dataset is synthetic. Replace it with a real transaction CSV for business use.")
