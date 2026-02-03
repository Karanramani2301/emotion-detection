# AMDOX AI-Powered Task Optimizer

## 📌 Project Overview
**AMDOX AI-Powered Task Optimizer** is an internship-based Data Science project designed to enhance workplace productivity and mental well-being. By analyzing employee feedback using Natural Language Processing (NLP), the system detects emotions and stress levels to recommend appropriate tasks, helping to prevent burnout and improve job satisfaction.

## 🎯 Objectives
- **Emotion Detection**: Analyze text feedback to identify emotions (Happy, Neutral, Sad, Stressed, Angry).
- **Stress Alert System**: Flag high-stress situations to prevent burnout.
- **Task Recommendation**: Suggest tasks based on the employee's current emotional state.
- **Analytics Dashboard**: Visualize team mood trends for HR/management insights.

## 🛠️ Tech Stack
- **Language**: Python 3.8+
- **Web Framework**: Streamlit
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn (TF-IDF + Logistic Regression)
- **Visualization**: Matplotlib, Seaborn, Altair

## 📂 Project Structure
```
emotinproject/
├── dataset/
│   └── synthetic_employee_data.csv  # Generated dataset
├── models/
│   ├── emotion_model.pkl            # Trained Classifier
│   └── tfidf_vectorizer.pkl         # TF-IDF Vectorizer
├── notebooks/
│   └── train_model.py               # Model Training Script
├── app.py                           # Main Streamlit Application
├── generate_data.py                 # Data Generation Script
├── requirements.txt                 # Dependencies
├── README.md                        # Project Documentation
└── INTERNSHIP_REPORT.md             # Report Content
```

## 🚀 How to Run the Project

### 1. Prerequisites
Ensure you have Python installed. Clone the repository and navigate to the project folder.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Data (First Run Only)
Create the synthetic dataset:
```bash
python generate_data.py
```

### 4. Train the Model
Train the emotion detection model:
```bash
python notebooks/train_model.py
```

### 5. Run the Web App
Launch the Streamlit application:
```bash
streamlit run app.py
```

## 📊 Key Features
- **Real-time Prediction**: Enter text to see the predicted emotion and confidence score.
- **Smart Recommendations**: Logic-based task suggestions (e.g., Stressed -> Light Work).
- **Interactive Dashboard**: View charts on stress distribution and mood trends over time.

## 🔒 Data Privacy
This project uses **synthetic data** generated programmatically. No real employee personal data is collected or stored, ensuring complete privacy and ethical AI compliance.
