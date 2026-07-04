import streamlit as st
import pandas as pd
import numpy as np
import os
from recommendation_engine import get_recommendations

logo_path = os.path.join(
    "assets",
    "logo.png"
)

st.image(logo_path, width=70)

# Page Config
st.set_page_config(
    page_title="Recommendations",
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

@st.cache_data
def load_preference_vector():
    return pd.read_csv(
        "preference_vector.csv",
        index_col=0
    )

user_profiles = load_preference_vector()

# AUTH CHECK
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

#Load data
@st.cache_data
def load_data():
    return pd.read_csv("processed_music_dataset.csv")

df = load_data()

current_user = int(st.session_state.current_user)

selected_genre = st.session_state.get(
    "selected_genre",
    None
)

# EXPLAINABILITY
def explain_recommendation(song, user_history):

    top_genre = (
        user_history['track_genre']
        .value_counts()
        .idxmax()
    )

    return (
        f"Recommended because you frequently "
        f"listen to {top_genre.title()} music."
    )

# PAGE TITLE
st.title("🎧 Personalized Recommendations")

st.markdown(
    "Discover music tailored to your listening preferences."
)

st.markdown("---")

# REFRESH BUTTON
refresh = st.button("Refresh Recommendations")

# GET RECOMMENDATIONS
import random

# REFRESH STATE
if "refresh_count" not in st.session_state:
    st.session_state.refresh_count = 0

if refresh:
    st.session_state.refresh_count += 1

current_user = int(
    st.session_state.current_user
)

# GET RECOMMENDATIONS
recommendations = get_recommendations(
    user_id=current_user,
    music_df=df,
    user_profiles=user_profiles,
    top_n=10
)

# Filter by selected genre
if selected_genre:

    recommendations = recommendations[
        recommendations['track_genre'] == selected_genre
    ]

# Shuffle recommendations dynamically
recommendations = recommendations.sample(
    frac=1,
    random_state=st.session_state.refresh_count
)

if selected_genre:

    st.subheader(
        f"🎧 {selected_genre.title()} Recommendations"
    )

    if st.button("Clear Genre Filter"):

        st.session_state.selected_genre = None

        st.rerun()

selected_artist = st.session_state.get(
    "selected_artist",
    None
)

if selected_artist:

    recommendations = recommendations[
        recommendations['artists'] == selected_artist
    ]

if selected_artist:

    st.subheader(
        f"🎤 {selected_artist.replace(';', ', ')}"
    )

    if st.button("Clear Artist Filter"):

        st.session_state.selected_artist = None

        st.rerun()

# DISPLAY SONG CARDS
user_history = df[df['user_id'] == current_user]
for _, song in recommendations.iterrows():

    artists = song['artists'].replace(";", ", ")

    explanation = explain_recommendation(
        song,
        user_history
    )

    genre = song['track_genre'].title()

    popularity = song['popularity']

    with st.container():

        st.markdown("""
        <style>
        .song-card {
            background: linear-gradient(135deg, #181818, #202020);
            padding: 20px;
            border-radius: 20px;
            border: 1px solid #282828;
            margin-bottom: 20px;
        }
        </style>
        """, unsafe_allow_html=True)

        st.markdown('<div class="song-card">', unsafe_allow_html=True)

        col1, col2 = st.columns([1, 6])

        # Album icon
        with col1:

            # Genre-based colors
            genre_colors = {
                "pop": ("#ff4ecd", "#7b2ff7"),
                "rock": ("#ff512f", "#dd2476"),
                "edm": ("#00c6ff", "#0072ff"),
                "jazz": ("#f7971e", "#ffd200"),
                "classical": ("#8e9eab", "#eef2f3"),
                "hip-hop": ("#f12711", "#f5af19"),
                "rap": ("#f12711", "#f5af19"),
                "latin": ("#fc466b", "#3f5efb"),
                "dance": ("#3eb5a1", "#32a8a2"),
                "default": ("#E00FD2", "#C14EC1")
            }

            genre_lower = genre.lower()

            color1, color2 = genre_colors.get(
                genre_lower,
                genre_colors["default"]
            )

            genre_text = genre[:3].upper()

            st.markdown(
                f"""
                <div style="
                    width:90px;
                    height:90px;
                    border-radius:18px;
                    background: linear-gradient(
                        135deg,
                        {color1},
                        {color2}
                    );
                    display:flex;
                    justify-content:center;
                    align-items:center;
                    font-size:24px;
                    font-weight:bold;
                    color:white;
                    box-shadow:0px 4px 15px rgba(0,0,0,0.4);
                ">
                    {genre_text}
                </div>
                """,
                unsafe_allow_html=True
            )

        # Song information
        with col2:

            st.markdown(
                f"### {song['track_name']}"
            )

            st.write(artists)

            badge_col1, badge_col2 = st.columns(2)

            with badge_col1:
                st.success(genre)

            with badge_col2:
                st.info(f"⭐ Popularity: {popularity}")

            st.caption(explanation)
            st.markdown(
                """
                <div style="
                    margin-top:10px;
                    display:inline-block;
                    background:#1DB954;
                    color:white;
                    padding:6px 12px;
                    border-radius:20px;
                    font-size:12px;
                    font-weight:bold;
                ">
                    Adaptive Recommendation
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("</div>", unsafe_allow_html=True)