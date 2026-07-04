import streamlit as st
import pandas as pd
import os
logo_path = os.path.join(
    "assets",
    "logo.png"
)

st.image(logo_path, width=70)

#Page config
st.set_page_config(
    page_title="Browse",
    page_icon=logo_path,
    layout="wide"
)

#Auth check
if not st.session_state.get("logged_in", False):
    st.switch_page("0_ARI_Music_Recommendation_System.py")

#Load CSS
def load_css():
    with open("assets/style.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css()

#Load data
@st.cache_data
def load_data():
    return pd.read_csv(
        "processed_music_dataset.csv"
    )

df = load_data()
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

#Get filters
selected_genre = st.session_state.get(
    "selected_genre",
    None
)

selected_artist = st.session_state.get(
    "selected_artist",
    None
)

#Filter data
filtered_df = df.copy()

#Genre browsing
if selected_genre:

    filtered_df = filtered_df[
        filtered_df['track_genre'] == selected_genre
    ]

    st.title(
        f"🎧 {selected_genre.title()}"
    )

# Artist browsing
elif selected_artist:

    filtered_df = filtered_df[
        filtered_df['artists'] == selected_artist
    ]

    st.title(
        f"🎤 {selected_artist.replace(';', ', ')}"
    )

#Song list
filtered_df = (
    filtered_df
    .drop_duplicates(subset=['track_name'])
    .sort_values(by='popularity', ascending=False)
    .head(30)
)

#Display songs
for _, song in filtered_df.iterrows():

    artists = song['artists'].replace(
        ";",
        ", "
    )

    genre = song['track_genre'].title()

    popularity = song['popularity']

    with st.container():

        col1, col2 = st.columns([1, 6])

        with col1:

            st.markdown(
                """
                <div style="
                    width:80px;
                    height:80px;
                    border-radius:15px;
                    background: linear-gradient(
                        135deg,
                        #3652f5,
                        #4107ad
                    );
                    display:flex;
                    justify-content:center;
                    align-items:center;
                    font-size:28px;
                ">
                    🎵
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                f"### {song['track_name']}"
            )

            st.write(artists)

            st.caption(
                f"{genre} • Popularity: {popularity}"
            )

        st.markdown("---")