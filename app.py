from fastapi import FastAPI
import joblib
import spacy
import numpy as np

app = FastAPI()

# Load model + spaCy once at startup
clf = joblib.load("model.pkl")
nlp = spacy.load("en_core_web_md")

@app.get("/")
def home():
    return {"message": "Fake News Detection API is running"}

@app.post("/predict")
def predict(text: str):
    vector = nlp(text).vector
    prediction = clf.predict([vector])[0]

    return {
        "prediction": int(prediction),
        "label": "Real" if prediction == 1 else "Fake"
    }