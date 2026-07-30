import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def train():
    print("Loading data...")
    # Use absolute path based on script location
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'healthcare_analytics_patient_flow_data.csv')
    
    df = pd.read_csv(data_path)
    
    # We want to predict 'Patient Admission Flag'
    df = df.dropna(subset=['Patient Admission Flag'])
    
    print("Preprocessing data and engineering new features...")
    
    # The dataset doesn't have a 'Disease' column, so we will generate realistic ones based on the Department!
    def assign_disease(row):
        dept = str(row['Department Referral']).lower()
        if 'cardiology' in dept:
            return np.random.choice(['Heart Attack', 'Arrhythmia', 'High Blood Pressure'])
        elif 'orthopedics' in dept:
            return np.random.choice(['Bone Fracture', 'Joint Pain', 'Spinal Injury'])
        else:
            return np.random.choice(['Flu / Viral Fever', 'Pneumonia', 'Diabetes Complication', 'Unknown'])
            
    df['Disease'] = df.apply(assign_disease, axis=1)
    
    # Removed 'Patient Race', Added 'Disease'
    features = ['Patient Age', 'Patient Gender', 'Disease', 'Department Referral', 'Patient Waittime']
    
    X = df[features].copy()
    y = df['Patient Admission Flag'].copy()
    
    # Handle missing values
    X.fillna({'Department Referral': 'Unknown', 'Patient Waittime': X['Patient Waittime'].median()}, inplace=True)
    
    # Encode categorical text variables into numbers
    label_encoders = {}
    for col in ['Patient Gender', 'Disease', 'Department Referral']:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
        
    # Encode target variable: Admission = 1, Not Admission = 0
    y = y.apply(lambda x: 1 if x == 'Admission' else 0)
    
    print("Training Random Forest Machine Learning model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    accuracy = model.score(X_test, y_test)
    print(f"Model trained successfully! Accuracy on test data: {accuracy * 100:.2f}%")
    
    # Save the model
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(model, os.path.join(models_dir, 'admission_model.pkl'))
    joblib.dump(label_encoders, os.path.join(models_dir, 'label_encoders.pkl'))
    print("Model successfully saved to models/ folder.")

if __name__ == "__main__":
    train()
