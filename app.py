
import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
import os

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="DBSCAN Digit Clustering",
    page_icon="🔢",
    layout="wide"
)

# =====================================================
# LOAD FILES
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

with open(
    os.path.join(
        MODEL_DIR,
        "scaler.pkl"
    ),
    "rb"
) as f:
    scaler = pickle.load(f)

with open(
    os.path.join(
        MODEL_DIR,
        "rf_classifier.pkl"
    ),
    "rb"
) as f:
    rf = pickle.load(f)

df = pd.read_csv(
    os.path.join(
        MODEL_DIR,
        "clustered_digits.csv"
    )
)

# =====================================================
# HEADER
# =====================================================

st.title(
    "🔢 Handwritten Digit Clustering using DBSCAN"
)

st.markdown(
    """
    This project uses **DBSCAN Clustering**
    to group handwritten digit images based on
    pixel similarity.
    """
)

# =====================================================
# KPI CARDS
# =====================================================

total_digits = len(df)

total_clusters = (
    df["Cluster"]
    .nunique()
)

noise_points = (
    df["Cluster"] == -1
).sum()

noise_percentage = round(
    noise_points / total_digits * 100,
    2
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "🔢 Total Digits",
    total_digits
)

c2.metric(
    "🎯 Clusters",
    total_clusters
)

c3.metric(
    "🚨 Noise Points",
    noise_points
)

c4.metric(
    "📉 Noise %",
    noise_percentage
)

# =====================================================
# PCA VISUALIZATION
# =====================================================

st.subheader(
    "📌 PCA Cluster Visualization"
)

fig = px.scatter(
    df,
    x="PCA1",
    y="PCA2",
    color=df["Cluster"].astype(str),
    height=450
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# CLUSTER DISTRIBUTION
# =====================================================

st.subheader(
    "📊 Cluster Distribution"
)

cluster_count = (
    df["Cluster"]
    .value_counts()
    .reset_index()
)

cluster_count.columns = [
    "Cluster",
    "Count"
]

fig = px.bar(
    cluster_count,
    x="Cluster",
    y="Count",
    height=400
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# NOISE ANALYSIS
# =====================================================

st.subheader(
    "🚨 Noise Analysis"
)

st.info(
    f"""
    DBSCAN detected
    {noise_points} noise points
    ({noise_percentage}% of dataset).
    """
)

# =====================================================
# DIGIT CLUSTER PREDICTION
# =====================================================

st.subheader(
    "🔍 Predict Digit Cluster"
)

st.write(
    """
    Enter values for a few important pixels.
    Remaining pixels will be assumed as 0.
    """
)

col1, col2 = st.columns(2)

with col1:

    pixel_20 = st.slider(
        "Pixel 20",
        0,
        16,
        8
    )

    pixel_21 = st.slider(
        "Pixel 21",
        0,
        16,
        8
    )

    pixel_28 = st.slider(
        "Pixel 28",
        0,
        16,
        8
    )

with col2:

    pixel_35 = st.slider(
        "Pixel 35",
        0,
        16,
        8
    )

    pixel_42 = st.slider(
        "Pixel 42",
        0,
        16,
        8
    )

    pixel_43 = st.slider(
        "Pixel 43",
        0,
        16,
        8
    )

# =====================================================
# PREDICTION
# =====================================================

if st.button(
    "🚀 Predict Cluster"
):

    sample = [0] * 64

    sample[20] = pixel_20
    sample[21] = pixel_21
    sample[28] = pixel_28
    sample[35] = pixel_35
    sample[42] = pixel_42
    sample[43] = pixel_43

    sample_scaled = scaler.transform(
        [sample]
    )

    cluster = rf.predict(
        sample_scaled
    )[0]

    if cluster == -1:

        st.error(
            "🚨 Noise Digit"
        )

    else:

        st.success(
            f"🎯 Predicted Cluster: {cluster}"
        )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    ### 🎓 AIML Project

    ✅ DBSCAN Clustering  
    ✅ PCA Visualization  
    ✅ Noise Detection  
    ✅ RandomForest Prediction  
    ✅ Streamlit Dashboard
    """
)

