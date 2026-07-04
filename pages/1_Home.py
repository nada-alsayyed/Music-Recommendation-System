import streamlit as st
import pandas as pd
import os
logo_path = os.path.join(
    "assets",
    "logo.png"
)

st.image(logo_path, width=70)

# Page config
st.set_page_config(
    page_title="Your Library",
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

# Auth check
if not st.session_state.get("logged_in", False):
    st.switch_page("0_ARI_Music_Recommendation_System.py")

# Sidebar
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

# Load data
@st.cache_data
def load_data():
    return pd.read_csv("processed_music_dataset.csv")

df = load_data()

current_user = st.session_state.current_user

# User data
user_data = df[df['user_id'] == current_user]

favorite_genres = (
    user_data['track_genre']
    .value_counts()
    .head(3)
)

# Page UI
st.title("Home")

st.write(f"Welcome User {current_user}")

# Top genres

st.subheader("🎧 Top Genres")

top_genres = (
    user_data['track_genre']
    .value_counts()
    .head(5)
)

genre_cols = st.columns(len(top_genres))

for col, genre in zip(genre_cols, top_genres.index):

    with col:

        if st.button(
            genre.title(),
            key=f"genre_{genre}"
        ):

            st.session_state.selected_genre = genre
            st.session_state.selected_artist = None

            st.switch_page("pages/4_Browse.py")

# Top artists
st.subheader("Favorite Artists")

top_artists = (
    user_data['artists']
    .value_counts()
    .head(5)
)

for artist in top_artists.index:

    clean_artist = artist.replace(";", ", ")

    if st.button(
        f"🎤 {clean_artist}",
        key=f"artist_{artist}"
    ):

        st.session_state.selected_artist = artist
        st.session_state.selected_genre = None

        st.switch_page("pages/4_Browse.py")

st.subheader("Listening Activity")

st.write(f"Songs listened to: {len(user_data)}")