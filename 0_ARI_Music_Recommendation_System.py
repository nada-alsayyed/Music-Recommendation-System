import streamlit as st
import pandas as pd
import os
#Logo path
logo_path = os.path.join(
    "assets",
    "logo.png"
)

#Page config
st.set_page_config(
    page_title="ARI Music",
    page_icon="logo_path",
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

#Load data
@st.cache_data
def load_data():
    return pd.read_csv(
        "processed_music_dataset.csv"
    )

df = load_data()

#Session state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "current_user" not in st.session_state:
    st.session_state.current_user = None

#Landing page
if not st.session_state.logged_in:

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2,1.3,2])

    with col2:

        st.image(
            logo_path,
            width=230
        )

        st.markdown(
            """
            <h1 style="
                text-align:center;
                color:white;
                font-size:60px;
                margin-bottom:0;
            ">
                ARI Music
            </h1>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <p style="
                text-align:center;
                color:#9ca3af;
                font-size:22px;
            ">
                Music That Adapts To You
            </p>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br><br>", unsafe_allow_html=True)

    #Features section
    st.subheader("Our Features")

    feature1, feature2, feature3 = st.columns(3)

    with feature1:
        st.info(
            "🎧 Personalized Recommendations"
        )

    with feature2:
        st.info(
            "🧠 Adaptive User Modeling"
        )

    with feature3:
        st.info(
            "📊 Intelligent Music Analytics"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    #Login card
    login_col1, login_col2, login_col3 = st.columns([1,1.2,1])

    with login_col2:
        st.subheader("🔐 Login")

        user_id_input = st.number_input(
            "User ID",
            min_value=1,
            max_value=int(df['user_id'].max()),
            step=1
        )

        if st.button(
            "Enter ARI Music",
            use_container_width=True
        ):

            st.session_state.logged_in = True
            st.session_state.current_user = user_id_input

            st.switch_page(
                "pages/1_Home.py"
            )

        st.markdown(
            "</div>",
            unsafe_allow_html=True
        )

#Redirect if logged in
else:

    st.switch_page("pages/1_Home.py")