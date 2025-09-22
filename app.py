import streamlit as st
import pandas as pd
import pickle

# --- Load trained model and vectorizer ---
with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# --- Map sentiment to emotion ---
def sentiment_to_emotion(sentiment):
    if sentiment == "Positive":
        return "Happy 😊", "#13743B"
    elif sentiment == "Negative":
        return "Disappointment 😞", "#d9091a"
    elif sentiment == "Neutral":
        return "Satisfied 🙂", "#f1c40f"
    else:
        return "Unknown 😐", "#7f8c8d"

# --- Analyze multiple reviews ---
def analyze_reviews(reviews):
    reviews_vec = vectorizer.transform(reviews)
    probs = model.predict_proba(reviews_vec)
    results = []

    for i, review in enumerate(reviews):
        prob_dict = dict(zip(model.classes_, probs[i]))
        if all(0.35 < p < 0.65 for p in prob_dict.values()):
            sentiment = "Neutral"
        else:
            sentiment = model.predict(reviews_vec[i])[0]
        emotion, _ = sentiment_to_emotion(sentiment)
        results.append({"Review": review, "Sentiment": sentiment, "Emotion": emotion})
    return pd.DataFrame(results)

# --- Streamlit Config ---
st.set_page_config(page_title="Review Analyzer", page_icon="🛒", layout="wide")

# --- Custom CSS ---
st.markdown("""
<style>
/* Main background */
.stApp {
    background: linear-gradient(135deg, #2a1f3d, #3a2f55);
    color: #ffffff !important;
}

/* Text Inputs */
.stTextInput > div > div > input, .stTextArea textarea {
    background-color: #2f2640;
    color: #ffffff !important;
    border: 1px solid #a855f7;
    border-radius: 8px;
    padding: 0.6em 1em;
}

/* Buttons */
div.stButton > button {
    background-color: #c084fc;
    color: #ffffff !important;
    border: none;
    border-radius: 8px;
    padding: 0.6em 1.2em;
    font-size: 1em;
    font-weight: 600;
    transition: all 0.3s ease;
}
div.stButton > button:hover {
    background-color: #a855f7;
    transform: scale(1.05);
}

/* Cards */
.card {
    padding: 15px;
    border-radius: 12px;
    margin-bottom: 12px;
    transition: transform 0.2s, box-shadow 0.2s;
}
.card:hover {
    transform: scale(1.02);
    box-shadow: 0 5px 20px rgba(0,0,0,0.4);
}

/* Sidebar background & text */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1f1f2e, #3a2f55);
    padding: 20px;
    border-radius: 0 12px 12px 0;
}

/* Sidebar text & checkbox labels in bright color */
[data-testid="stSidebar"] * {
    color: #fffcf5 !important;  /* bright cream color for readability */
}
[data-testid="stSidebar"] .stCheckbox label {
    color: #fffcf5 !important;
}

/* Sidebar title */
[data-testid="stSidebar"] h2 {
    color: #c084fc !important;
    font-weight: bold;
    text-align: center;
}

/* Sidebar hover effects */
[data-testid="stSidebar"] .stCheckbox, 
[data-testid="stSidebar"] .stButton {
    transition: all 0.3s ease;
}
[data-testid="stSidebar"] .stCheckbox:hover,
[data-testid="stSidebar"] .stButton:hover {
    transform: scale(1.05);
    color: #c084fc !important;
}

/* Sidebar markdown hover */
[data-testid="stSidebar"] p:hover {
    color: #a855f7 !important;
    transition: all 0.3s ease;
}
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.title("⚙️ App Options")
    st.markdown("Welcome to the **Review Analyzer** 🎉")
    st.markdown("---")
    st.markdown("📌 **How to use:**\n1. Enter reviews in the text box.\n2. Click **Analyze Reviews**.\n3. See results below.")
    st.markdown("---")
    st.markdown("### Filter Sentiments")
    filter_positive = st.checkbox("Show Positive", value=True)
    filter_negative = st.checkbox("Show Negative", value=True)
    filter_neutral = st.checkbox("Show Neutral", value=True)

# --- Header ---
st.markdown("<h1 style='text-align: center; color: #c084fc;'>🛒 E-commerce Review Sentiment & Emotion Analyzer</h1>", unsafe_allow_html=True)

# --- User Input ---
st.markdown("### Enter your reviews:")
user_input = st.text_area("", height=200, placeholder="Type/paste multiple reviews here, each on a new line...")

# --- Analyze Button ---
if st.button("Analyze Reviews"):
    if user_input.strip() != "":
        reviews_list = [line.strip() for line in user_input.strip().split("\n") if line.strip() != ""]
        output_df = analyze_reviews(reviews_list)

        # Apply Filters
        filtered_df = output_df[
            ((output_df['Sentiment'] == "Positive") & filter_positive) |
            ((output_df['Sentiment'] == "Negative") & filter_negative) |
            ((output_df['Sentiment'] == "Neutral") & filter_neutral)
        ]

        st.markdown("### 📊 Analysis Results:")
        for _, row in filtered_df.iterrows():
            review = row['Review']
            sentiment = row['Sentiment']
            emotion = row['Emotion']
            _, bg_color = sentiment_to_emotion(sentiment)

            st.markdown(f"""
            <div class="card" style="
                background-color: {bg_color};
                color: black;
            ">
                <strong>Review:</strong> {review}<br>
                <strong>Sentiment:</strong> {sentiment}<br>
                <strong>Emotion:</strong> {emotion}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("⚠️ Please enter at least one review to analyze.")
