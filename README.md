# Hospital Admission Prediction AI

An end-to-end Machine Learning pipeline that predicts emergency room patient admissions using a Random Forest Classifier and a FastAPI backend.

## Project Architecture
- **Data Engineering:** Ingests triage data, handles missing values, and engineers synthetic clinical features (Disease) using Pandas.
- **Machine Learning:** A regularized Random Forest Classification model trained using Scikit-Learn to prevent overfitting (achieving balanced Train/Test accuracy).
- **Backend & Deployment:** A fully asynchronous REST API built with FastAPI, serving a custom dark-themed HTML/CSS web interface.

## Project Structure
- `data/` : Contains the raw patient datasets.
- `models/` : Stores the trained `.pkl` binary model and label encoders.
- `src/train_model.py` : The ETL and ML training script. Run this to generate the model.
- `api.py` : The FastAPI application that hosts the web server and the UI.
- `requirements.txt` : The dependencies required to run the project.

## Getting Started Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the ML Model:**
   ```bash
   python src/train_model.py
   ```

3. **Launch the Web Server:**
   ```bash
   python -m uvicorn api:app --reload
   ```
   Then open your browser and go to `http://localhost:8000`.
