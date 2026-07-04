import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from evaluation import run_full_evaluation, plot_and_save_evaluation

logo_path = os.path.join(
    "assets",
    "logo.png"
)

#Page config
st.set_page_config(
    page_title="Analytics",
    page_icon=logo_path,
    layout="wide"
)

#Load CSS
def load_css():
    with open("assets/style.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css()

#Page title
st.title("System Analytics")

st.image(logo_path, width=70)

#Auth check
if not st.session_state.get("logged_in", False):
    st.switch_page("0_ARI_Music_Recommendation_System.py")

#Sidebar
with st.sidebar:

    st.markdown("# 🎵 Ari Music")

    st.caption(
        "Adaptive Music Recommendation System"
    )

    st.markdown("---")

    st.write(
        f"Logged in as User {st.session_state.current_user}"
    )

    st.markdown("---")

    st.success("System Active")

    st.markdown("---")

    if st.button("Logout"):

        st.session_state.logged_in = False
        st.session_state.current_user = None

        st.switch_page("0_ARI_Music_Recommendation_System.py")

# LOAD DATA

@st.cache_data
def load_data():
    return pd.read_csv("processed_music_dataset.csv")

df = load_data()

# RUN REAL EVALUATION
@st.cache_data
def get_evaluation_results(dataframe):
    return run_full_evaluation(dataframe)

with st.spinner("Running evaluation..."):
    evaluation_data = get_evaluation_results(df)

st.markdown(
    "Performance evaluation of the recommendation system. The evaluation uses an 80/20 train-test split to compare Collaborative, Content-Based, and Hybrid recommendation approaches."
)

st.markdown("---")

#Metrics table
st.subheader("Evaluation Metrics")

st.dataframe(
    evaluation_data,
    use_container_width=True
)

st.markdown("---")

plt.style.use('dark_background')

# GENERATE CHARTS
plot_and_save_evaluation(evaluation_data)


# Display charts
st.subheader("RMSE Comparison")

st.image(
    "rmse_comparison.png",
    use_container_width=True
)

st.subheader("Precision & Recall @ 10")

st.image(
    "precision_recall_comparison.png",
    use_container_width=True
)

#Interpretation
st.subheader("Results Interpretation")

st.info("""
Content-Based Filtering using Cosine Similarity
achieved strong recommendation relevance by
matching user preference profiles with song features.

Collaborative Filtering using Pearson Correlation
helped identify users with similar listening
behaviors and interaction patterns.

The Hybrid Recommendation System combined both
approaches to generate more adaptive and
personalized music recommendations while reducing
cold-start and sparsity limitations.
""")

# Similarity Metrics
st.subheader("Similarity Metrics")

st.markdown("""
### Cosine Similarity
Measures similarity based on the angle between
user preference vectors.

### Pearson Correlation
Measures similarity while normalizing user bias
and interaction frequency differences.

Pearson Correlation helped analyze similarity
between users with different interaction
frequencies and listening behaviors.
""")