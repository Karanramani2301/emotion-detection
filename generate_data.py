import pandas as pd
import random
from faker import Faker
import datetime

# Initialize Faker
fake = Faker()

# Configuration
NUM_SAMPLES = 500  # Number of rows
output_file = "dataset/synthetic_employee_data.csv"

# Pre-defined lists to ensure meaningful data
emotions = ["Happy", "Neutral", "Sad", "Stressed", "Angry"]
stress_levels = ["Low", "Medium", "High"]

# Feedback templates to make text realistic
feedback_templates = {
    "Happy": [
        "I feel great about the recent project success.",
        "The team collaboration is amazing!",
        "I love the work culture here, feeling very motivated.",
        "Had a productive day, feeling satisfied.",
        "Excited about the upcoming challenges!"
    ],
    "Neutral": [
        "The work is going as expected.",
        "Just a regular day at the office.",
        "Finished my tasks, nothing special to report.",
        "Attended meetings and cleared emails.",
        "Routine work, everything is stable."
    ],
    "Sad": [
        "I feel a bit down due to personal reasons.",
        "Not feeling very motivated today.",
        "Missed a deadline, feeling bad about it.",
        "The office atmosphere feels gloomy.",
        "Struggling to find joy in the current task."
    ],
    "Stressed": [
        "Too many deadlines are piling up!",
        "I feel overwhelmed with the workload.",
        "Need a break, feeling burnt out.",
        "The pressure is getting to me.",
        "Cannot handle this much multitasking."
    ],
    "Angry": [
        "Frustrated with the lack of support.",
        "The new policy is making things difficult!",
        "Had a conflict with a colleague, feeling upset.",
        "Why is the system so slow? It's annoying.",
        "I am angry about the unclear requirements."
    ]
}

def get_recommendation(emotion):
    """
    Simple rule-based recommendation logic for dataset generation.
    """
    if emotion == "Happy":
        return random.choice(["Take up creative tasks", "Mentor a junior", "Lead a brainstorming session"])
    elif emotion == "Neutral":
        return random.choice(["Continue routine work", "Update documentation", "Clear pending emails"])
    elif emotion == "Sad":
        return random.choice(["Talk to a peer", "Take a short break", "Listen to music while working"])
    elif emotion == "Stressed":
        return random.choice(["Reduce workload", "Take a mental health break", "Prioritize tasks"])
    elif emotion == "Angry":
        return random.choice(["Cool down break", "Discuss with manager", "Switch to solo task"])
    return "Check in with HR"

def generate_data():
    data = []
    
    start_date = datetime.date(2025, 1, 1)
    
    for _ in range(NUM_SAMPLES):
        # 1. Employee ID
        emp_id = f"EMP{random.randint(100, 199)}"
        
        # 2. Date (Random date within last 60 days)
        days_offset = random.randint(0, 60)
        date = start_date + datetime.timedelta(days=days_offset)
        
        # 3. Emotion
        emotion = random.choice(emotions)
        
        # 4. Stress Level (Correlated with emotion for realism)
        if emotion in ["Stressed", "Angry"]:
            stress = random.choice(["Medium", "High"])
        elif emotion in ["Sad"]:
            stress = random.choice(["Low", "Medium"])
        else: # Happy, Neutral
            stress = "Low"
            
        # 5. Text Feedback (Pick from templates or generate random text - using templates for better NLP demo)
        text = random.choice(feedback_templates[emotion])
        
        # 6. Recommended Task
        task = get_recommendation(emotion)
        
        data.append({
            "employee_id": emp_id,
            "date": date,
            "text_feedback": text,
            "detected_emotion": emotion,
            "stress_level": stress,
            "recommended_task": task
        })
        
    df = pd.DataFrame(data)
    
    # Save to CSV
    # Ensure directory exists is handled by the user manual step or os.makedirs if needed, 
    # but for this script I'll trust the folder exists or add checks.
    import os
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    df.to_csv(output_file, index=False)
    print(f"Successfully generated {NUM_SAMPLES} samples at {output_file}")
    print(df.head())

if __name__ == "__main__":
    generate_data()
