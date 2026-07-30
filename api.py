from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Hospital Admission Predictor")

# Load the trained ML model
base_dir = os.path.dirname(os.path.abspath(__file__))
try:
    model = joblib.load(os.path.join(base_dir, 'models', 'admission_model.pkl'))
    label_encoders = joblib.load(os.path.join(base_dir, 'models', 'label_encoders.pkl'))
except Exception as e:
    model = None
    # Server reloaded successfully

# For the /docs page if someone wants to hit the API via code
class PatientData(BaseModel):
    patient_age: int
    patient_gender: str
    disease: str
    department_referral: str
    patient_waittime: float

# --- BEAUTIFUL CUSTOM WEB INTERFACE ---
@app.get("/", response_class=HTMLResponse)
async def home():
    """Serves the custom, easy-to-use Web UI"""
    html_content = """
    <html>
    <head>
        <title>Hospital Admission Predictor</title>
        <style>
            body { font-family: 'Segoe UI', sans-serif; background-color: #121212; color: #ffffff; padding: 50px; display: flex; justify-content: center; }
            .container { background: #1e1e1e; padding: 40px; border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.5); max-width: 450px; width: 100%; }
            h2 { text-align: center; margin-bottom: 25px; color: #4DA8DA; }
            label { font-weight: bold; font-size: 14px; color: #aaa; }
            input, select { width: 100%; padding: 12px; margin: 8px 0 20px 0; border-radius: 6px; border: 1px solid #333; background: #2a2a2a; color: white; font-size: 16px; }
            button { width: 100%; padding: 15px; background: #4DA8DA; color: #121212; font-weight: bold; font-size: 16px; border: none; border-radius: 6px; cursor: pointer; transition: 0.3s; }
            button:hover { background: #3585b5; }
        </style>
    </head>
    <body>
        <div class="container">
            <h2>🏥 Patient Admission AI</h2>
            <form action="/predict_ui" method="post">
                <label>Patient Age:</label>
                <input type="number" name="age" value="45" required>
                
                <label>Gender:</label>
                <select name="gender">
                    <option>Male</option>
                    <option>Female</option>
                </select>
                
                <label>Primary Disease/Symptom:</label>
                <select name="disease">
                    <option>Flu / Viral Fever</option>
                    <option>Heart Attack</option>
                    <option>Bone Fracture</option>
                    <option>Pneumonia</option>
                    <option>Diabetes Complication</option>
                    <option>Arrhythmia</option>
                    <option>High Blood Pressure</option>
                    <option>Joint Pain</option>
                    <option>Spinal Injury</option>
                    <option>Unknown</option>
                </select>
                
                <label>Department Referral:</label>
                <select name="department">
                    <option>General Practice</option>
                    <option>Orthopedics</option>
                    <option>Cardiology</option>
                    <option>Unknown</option>
                </select>
                
                <label>Wait Time (in minutes):</label>
                <input type="number" name="waittime" value="30" required>
                
                <button type="submit">Predict Admission</button>
            </form>
        </div>
    </body>
    </html>
    """
    return html_content

@app.post("/predict_ui", response_class=HTMLResponse)
async def predict_ui(
    age: int = Form(...),
    gender: str = Form(...),
    disease: str = Form(...),
    department: str = Form(...),
    waittime: float = Form(...)
):
    """Processes the form data and returns the prediction result page"""
    if model is None:
        return "<h1 style='color:red;'>Error: ML Model not found! Try reloading the server.</h1>"
        
    # Prepare data for ML model
    input_data = {
        'Patient Age': [age],
        'Patient Gender': [gender],
        'Disease': [disease],
        'Department Referral': [department],
        'Patient Waittime': [waittime]
    }
    df = pd.DataFrame(input_data)
    
    # Encode categorical features
    for col in ['Patient Gender', 'Disease', 'Department Referral']:
        if col in label_encoders:
            known_classes = list(label_encoders[col].classes_)
            val = df[col].iloc[0]
            if val not in known_classes:
                val = known_classes[0]
            df[col] = label_encoders[col].transform([val])
            
    # Make Prediction
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1] * 100
    
    if prediction == 1:
        result_text = "⚠️ Admission Required"
        color = "#e74c3c" # Red
    else:
        result_text = "✅ Not Admitted (Send Home)"
        color = "#2ecc71" # Green
        
    html_result = f"""
    <html>
    <head>
        <title>Prediction Result</title>
        <style>
            body {{ font-family: 'Segoe UI', sans-serif; background-color: #121212; color: #ffffff; padding: 50px; display: flex; justify-content: center; text-align: center; }}
            .container {{ background: #1e1e1e; padding: 50px; border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.5); max-width: 450px; width: 100%; }}
            h1 {{ color: {color}; font-size: 32px; }}
            h3 {{ color: #aaa; font-weight: normal; }}
            a {{ display: inline-block; margin-top: 30px; padding: 12px 24px; background: #4DA8DA; color: #121212; text-decoration: none; font-weight: bold; border-radius: 6px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h3>The AI Model Predicts:</h3>
            <h1>{result_text}</h1>
            <p style="font-size: 18px;">Confidence: <b>{probability:.1f}%</b></p>
            <a href="/">← Go Back and Try Again</a>
        </div>
    </body>
    </html>
    """
    return html_result
