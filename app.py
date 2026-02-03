import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import altair as alt
import re
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AMDOX Task Optimizer",
    page_icon="🧠",
    layout="wide"
)

# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    model_path = "models/emotion_model.pkl"
    vec_path = "models/tfidf_vectorizer.pkl"
    
    if os.path.exists(model_path) and os.path.exists(vec_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(vec_path, "rb") as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    return None, None

model, vectorizer = load_models()

# --- LOAD DATA ---
@st.cache_data
def load_data():
    if os.path.exists("dataset/synthetic_employee_data.csv"):
        df = pd.read_csv("dataset/synthetic_employee_data.csv")
        df['date'] = pd.to_datetime(df['date'])
        return df
    return pd.DataFrame()

df = load_data()

# --- HELPER FUNCTIONS ---
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def get_recommendation(emotion):
    recommendations = {
        "Happy": "✅ Recommended: Creative Idea Generation, Mentoring, Client Meetings. (High Energy)",
        "Neutral": "✅ Recommended: Routine Documentation, Coding, Email Management. (Steady Focus)",
        "Sad": "⚠️ Recommended: Low-Pressure Tasks, Self-Paced Learning. (Take it easy)",
        "Stressed": "🛑 Recommended: Light Workload, Administrative Tasks. (Minimize Pressure)",
        "Angry": "🛑 Recommended: Solo Work, Research, Avoid Team Conflicts. (Cool Down)"
    }
    return recommendations.get(emotion, "Contact HR for support.")

# --- SIDEBAR ---
st.sidebar.title("AMDOX AI Dashboard")
menu = st.sidebar.radio("Navigation", ["Home", "Emotion Analyzer", "Team Analytics", "About"])

# --- HOME PAGE ---
if menu == "Home":
    st.title("🚀 AMDOX AI-Powered Task Optimizer")
    st.subheader("Enhancing Productivity through Emotion Intelligence")
    st.image("https://source.unsplash.com/random/800x300/?office,technology", caption="AI in Workplace")
    
    st.markdown("""
    **Project Overview:**
    This project utilizes Artificial Intelligence to analyze employee feedback and detect emotional states. 
    Based on the detected emotion, it recommends authorized tasks to optimize productivity and mental well-being.
    
    **Key Features:**
    - 🎭 **Emotion Detection**: Classifies text into Happy, Neutral, Sad, Stressed, Angry.
    - 🚨 **Stress Alert System**: Identifies high-stress patterns.
    - 📋 **Smart Task Recommendation**: Suggests tasks aligned with current mood.
    - 📊 **Team Analytics**: visualizes overall team morale and trends.
    """)

# --- EMOTION ANALYZER PAGE ---
elif menu == "Emotion Analyzer":
    st.title("🧩 Individual Emotion & Task Recommender")
    
    # Input
    user_input = st.text_area("Enter your daily feedback or current status:", "I am feeling a bit overwhelmed with the deadline approaching.")
    
    if st.button("Analyze Status"):
        if model and vectorizer:
            # 1. Preprocess
            cleaned_input = clean_text(user_input)
            
            # 2. Vectorize
            vec_input = vectorizer.transform([cleaned_input])
            
            # 3. Predict
            prediction = model.predict(vec_input)[0]
            probs = model.predict_proba(vec_input)[0]
            
            # 4. Display Results
            st.divider()
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Detected Emotion")
                if prediction == "Happy":
                    st.success(f"😊 {prediction}")
                elif prediction == "Neutral":
                    st.info(f"😐 {prediction}")
                elif prediction == "Sad":
                    st.warning(f"😔 {prediction}")
                elif prediction == "Stressed":
                    st.error(f"😫 {prediction}")
                elif prediction == "Angry":
                    st.error(f"😠 {prediction}")
                
                # Confidence
                confidence = np.max(probs) * 100
                st.caption(f"Confidence: {confidence:.2f}%")

            with col2:
                st.subheader("Task Recommendation")
                rec = get_recommendation(prediction)
                st.info(rec)
            
            # 5. Stress Alert Logic
            if prediction in ["Stressed", "Angry"]:
                st.error("🚨 HIGH STRESS ALERT: It is recommended to take a short break or switch to a lower-priority task.")
        
        else:
            st.error("Model not found. Please train the model first.")

# --- TEAM ANALYTICS PAGE ---
elif menu == "Team Analytics":
    st.title("📊 Team Mood Analytics")
    
    if not df.empty:
        # Metrics
        total_feedback = len(df)
        high_stress_count = df[df['stress_level'] == "High"].shape[0]
        happy_count = df[df['detected_emotion'] == "Happy"].shape[0]
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Feedback Entries", total_feedback)
        m2.metric("High Stress Cases", high_stress_count, delta_color="inverse")
        m3.metric("Happy Employees", happy_count)
        
        st.divider()
        
        # Charts Row 1
        c1, c2 = st.columns(2)
        
        with c1:
            st.subheader("Emotion Distribution")
            fig1 = plt.figure(figsize=(6,6))
            df['detected_emotion'].value_counts().plot.pie(autopct='%1.1f%%', startangle=90, colors=sns.color_palette("pastel"))
            st.pyplot(fig1)
            
        with c2:
            st.subheader("Stress Level Breakdown")
            fig2 = plt.figure(figsize=(6,4))
            sns.countplot(x='stress_level', data=df, palette="viridis", order=["Low", "Medium", "High"])
            st.pyplot(fig2)
            
        # Charts Row 2 - Trends
        st.subheader("📅 Mood Trends Over Time")
        # Aggregating by date
        daily_mood = df.groupby('date')['detected_emotion'].value_counts().unstack().fillna(0)
        st.line_chart(daily_mood)
        
        # Data View
        with st.expander("View Raw Data"):
            st.dataframe(df)
            
    else:
        st.warning("No dataset found. Please generate data first.")

# --- ABOUT PAGE ---
elif menu == "About":
    st.title("ℹ️ About the Project")
    st.markdown("""
    **AMDOX AI-Powered Task Optimizer using Data Science**
    
    This project was developed as part of a Data Science Internship.
    
    **Tech Stack:**
    - Python (Logic & Data)
    - Pandas & NumPy (Data Processing)
    - Scikit-Learn (Machine Learning)
    - Streamlit (Web Application)
    - Matplotlib/Seaborn (Visualization)
    
    **Objective:** To demonstrate how AI can assist in Human Resource management by prioritizing mental well-being and optimizing task allocation.
    """)
