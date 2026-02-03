# INTERNSHIP REPORT: AMDOX AI-Powered Task Optimizer

## 1. Introduction
In standard corporate environments, employee mental health and productivity are closely linked. Neglecting emotional well-being can lead to burnout and reduced efficiency. The **AMDOX AI-Powered Task Optimizer** is a Data Science solution aimed at bridging the gap between employee feedback and task allocation using Artificial Intelligence.

## 2. Problem Statement
Managers often assign tasks without knowing an employee's current mental state.
- **High Stress + High Workload** = Burnout & Errors.
- **High Energy + Low Challenge** = Boredom & Low Engagement.
Traditional methods of gauging mood (surveys) are manual and infrequent. There is a need for an automated, real-time system.

## 3. Project Objective
1. To build an NLP model that classifies employee feedback into emotions.
2. To create a logic-based recommendation system for assigning tasks based on emotion.
3. To develop a dashboard for monitoring team morale trends.

## 4. Methodology
The project follows the standard Data Science Lifecycle:
1. **Data Collection**: Generated a synthetic dataset (500 samples) simulating employee feedback to ensure privacy.
2. **Preprocessing**: specific steps included Lowercasing, removing special characters, and TF-IDF Vectorization.
3. **Model Building**: Used **Logistic Regression** for its efficiency and interpretability in text classification.
4. **App Development**: Built a user-friendly web interface using **Streamlit**.

## 5. Results
- **Model Accuracy**: The Logistic Regression model achieved satisfactory accuracy (approx 85-95% on synthetic data) in classifying emotions.
- **Application**: The Streamlit app successfully takes input, predicts emotion, and suggests relevant tasks in real-time.
- **Analytics**: The dashboard correctly identifies trends such as peak stress days or overall team happiness.

## 6. Conclusion
The "AMDOX AI-Powered Task Optimizer" demonstrates how AI can effectively support HR processes. By aligning tasks with emotional states, organizations can foster a healthier, more productive work environment. The project highlights the importance of "Empathetic AI" in the workplace.

## 7. Future Scope
- **Advanced NLP**: Integrating BERT or Transformers for better context understanding.
- **Integration**: Connecting with tools like Slack or Jira for automated task routing.
- **Personalization**: Learning individual employee patterns over time for better accuracy.
