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

# LOAD CSS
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

#Load data
@st.cache_data
def load_data():
    return pd.read_csv("processed_music_dataset.csv")

df = load_data()

current_user = st.session_state.current_user

#User data
user_data = df[df['user_id'] == current_user]

#Page title
st.title("Your Library")

st.markdown(
    "Explore your listening history and favorite music."
)

st.markdown("---")

#Top section — user stats

total_songs = len(user_data)

top_genre = (
    user_data['track_genre']
    .mode()[0]
)

top_artist = (
    user_data['artists']
    .mode()[0]
    .replace(";", ", ")
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Songs Played",
        total_songs
    )

with col2:
    st.metric(
        "Top Genre",
        top_genre.title()
    )

with col3:
    st.metric(
        "Favorite Artist",
        top_artist
    )

st.markdown("---")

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
            key=f"library_genre_{genre}"
        ):

            st.session_state.selected_genre = genre
            st.session_state.selected_artist = None

            st.switch_page("pages/4_Browse.py")

st.markdown("")

#Recently played

st.subheader("Recently Played")

recent_tracks = (
    user_data
    .sort_values(by='popularity', ascending=False)
    [['track_name', 'artists', 'track_genre', 'popularity']]
    .drop_duplicates()
    .head(10)
)

for _, song in recent_tracks.iterrows():

    artists = song['artists'].replace(";", ", ")

    with st.container():

        st.markdown(
            """
            <div style="
                background-color:#181818;
                padding:15px;
                border-radius:12px;
                margin-bottom:10px;
            ">
            """,
            unsafe_allow_html=True
        )

        col1, col2 = st.columns([1, 6])

        with col1:
            st.markdown("# 🎵")

        with col2:

            st.markdown(
                f"### {song['track_name']}"
            )

            st.write(artists)

            st.caption(
                f"{song['track_genre'].title()} • Popularity: {song['popularity']}"
            )

        st.markdown("</div>", unsafe_allow_html=True)