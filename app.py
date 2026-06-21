
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Human Emotion Detection",
    page_icon="🧠",
    layout="wide"
)

MAX_HISTORY = 200

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource(show_spinner="Loading Emotion Engine...")
def load_assets():

    try:
        model = joblib.load("emotion_model.pkl")
        vectorizer = joblib.load("vectorizer.pkl")

        return model, vectorizer

    except Exception:

        return None, None


model, vectorizer = load_assets()

if model is None or vectorizer is None:

    st.error(
        "🚨 emotion_model.pkl or vectorizer.pkl not found."
    )

    st.stop()

HAS_PROBA = hasattr(
    model,
    "predict_proba"
)

# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:

    st.session_state.history = []

# ==========================================
# EMOTION CONFIG
# ==========================================

emoji_map = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😨",
    "love": "❤️",
    "surprise": "😲"
}

color_map = {
    "joy": "#27ae60",
    "sadness": "#3498db",
    "anger": "#e74c3c",
    "fear": "#9b59b6",
    "love": "#ff4d6d",
    "surprise": "#f39c12"
}


def get_emoji(label):

    return emoji_map.get(
        str(label).lower(),
        "😐"
    )


def get_color(label):

    return color_map.get(
        str(label).lower(),
        "#2ecc71"
    )

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧠 Navigation")

    page = st.radio(
        "Select Page",
        [
            "Home",
            "Emotion Detection",
            "History",
            "Analytics"
        ]
    )

    st.markdown("---")

    st.caption(
        f"Model: {type(model).__name__}"
    )

    st.caption(
        f"Predictions: {len(st.session_state.history)}"
    )

# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.markdown(
        """
        <div style='padding:35px;
        border-radius:15px;
        text-align:center;
        background:linear-gradient(90deg,#0f2027,#203a43,#2c5364);'>

        <h1 style='color:white;'>
        🧠 Human Emotion Detection System
        </h1>

        <h3 style='color:#dddddd;'>
        Detect Human Emotions using NLP & Machine Learning
        </h3>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset Size",
        "20,000"
    )

    col2.metric(
        "Model Accuracy",
        "87.35%"
    )

    col3.metric(
        "Emotions",
        "6"
    )

    st.markdown("### Supported Emotions")

    cols = st.columns(6)

    emotions = [
        ("😊", "Joy"),
        ("😢", "Sadness"),
        ("😡", "Anger"),
        ("😨", "Fear"),
        ("❤️", "Love"),
        ("😲", "Surprise")
    ]

    for col, (emoji, emotion) in zip(
        cols,
        emotions
    ):

        with col:

            st.markdown(
                f"""
                <div style="text-align:center">
                <div style="font-size:50px">
                {emoji}
                </div>
                <b>{emotion}</b>
                </div>
                """,
                unsafe_allow_html=True
            )

# ==========================================
# EMOTION DETECTION
# ==========================================

elif page == "Emotion Detection":

    st.header("🎯 Emotion Detection")

    text = st.text_area(
        "Enter Text",
        placeholder="Type how you feel..."
    )

    if st.button(
        "Analyze Emotion",
        type="primary"
    ):

        if text.strip():

            text_vector = vectorizer.transform(
                [text]
            )

            prediction = model.predict(
                text_vector
            )[0]

            emoji = get_emoji(
                prediction
            )

            color = get_color(
                prediction
            )

            st.markdown(
                f"""
                <div style="
                text-align:center;
                padding:30px;
                border-radius:15px;
                background:{color};">

                <div style="
                font-size:180px;
                line-height:180px;">
                {emoji}
                </div>

                <h1 style='color:white;'>
                {str(prediction).upper()}
                </h1>

                </div>
                """,
                unsafe_allow_html=True
            )

            confidence = None

            if HAS_PROBA:

                probabilities = model.predict_proba(
                    text_vector
                )[0]

                confidence = (
                    max(probabilities)
                    * 100
                )

                st.metric(
                    "Confidence Score",
                    f"{confidence:.2f}%"
                )

                prob_df = pd.DataFrame({
                    "Emotion":
                    model.classes_,
                    "Probability":
                    probabilities
                })

                fig = px.bar(
                    prob_df,
                    x="Probability",
                    y="Emotion",
                    orientation="h",
                    text_auto=".1%"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.session_state.history.append(
                {
                    "Text": text,
                    "Emotion": prediction,
                    "Confidence":
                    round(confidence, 2)
                    if confidence
                    else None
                }
            )

            st.session_state.history = (
                st.session_state.history[
                    -MAX_HISTORY:
                ]
            )

        else:

            st.warning(
                "Please enter text."
            )

# ==========================================
# HISTORY
# ==========================================

elif page == "History":

    st.header(
        "📜 Prediction History"
    )

    if st.session_state.history:

        df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download History",
            csv,
            "emotion_history.csv",
            "text/csv"
        )

        if st.button(
            "🗑️ Clear History"
        ):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No predictions yet."
        )

# ==========================================
# ANALYTICS
# ==========================================

elif page == "Analytics":

    st.header(
        "📊 Emotion Analytics Dashboard"
    )

    if st.session_state.history:

        df = pd.DataFrame(
            st.session_state.history
        )

        col1, col2 = st.columns(2)

        with col1:

            emotion_counts = (
                df["Emotion"]
                .value_counts()
                .reset_index()
            )

            emotion_counts.columns = [
                "Emotion",
                "Count"
            ]

            pie = px.pie(
                emotion_counts,
                names="Emotion",
                values="Count",
                title="Emotion Distribution"
            )

            st.plotly_chart(
                pie,
                use_container_width=True
            )

        with col2:

            valid_conf = df[
                "Confidence"
            ].dropna()

            if len(valid_conf) > 0:

                avg_conf = (
                    df.groupby(
                        "Emotion"
                    )["Confidence"]
                    .mean()
                    .reset_index()
                )

                bar = px.bar(
                    avg_conf,
                    x="Emotion",
                    y="Confidence",
                    title="Average Confidence"
                )

                st.plotly_chart(
                    bar,
                    use_container_width=True
                )

        st.subheader(
            "📈 Statistics"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Predictions",
            len(df)
        )

        c2.metric(
            "Most Common Emotion",
            df["Emotion"].mode()[0]
        )

        c3.metric(
            "Average Confidence",
            f"{df['Confidence'].dropna().mean():.2f}%"
            if df["Confidence"].dropna().size
            else "N/A"
        )

        st.markdown("---")

        st.subheader(
            "☁️ Word Cloud"
        )

        text_blob = " ".join(
            df["Text"]
            .astype(str)
        )

        if text_blob.strip():

            wordcloud = WordCloud(
                width=1000,
                height=400,
                background_color="white"
            ).generate(
                text_blob
            )

            fig_wc, ax = plt.subplots(
                figsize=(12, 5)
            )

            ax.imshow(
                wordcloud,
                interpolation="bilinear"
            )

            ax.axis("off")

            st.pyplot(fig_wc)

    else:

        st.info(
            "No analytics data available."
        )

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "Built with Streamlit • Scikit-Learn • TF-IDF • Logistic Regression"
)

