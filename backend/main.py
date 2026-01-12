from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

# ---------------- APP INIT ----------------
app = FastAPI(title="Banana Wilt Image Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- LOAD MODEL ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "banana_disease_cnn.h5")

model = tf.keras.models.load_model(MODEL_PATH)

CLASS_NAMES = ["banana_wilt", "black_sigatoka", "healthy"]

# ---------------- RESPONSE SCHEMA ----------------
class BananaDiseaseResponse(BaseModel):
    disease: str
    probability: float
    severity: str
    recommendations: str

# ---------------- IMAGE PREPROCESS ----------------
def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# ---------------- SEVERITY LOGIC ----------------
def severity_score(prob, disease):
    if disease == "healthy":
        return "None"
    if prob > 0.85:
        return "High"
    elif prob > 0.60:
        return "Medium"
    return "Low"

# ---------------- RECOMMENDATIONS ----------------
def recommendations(disease):
    if disease == "banana_wilt":
        return (
            "Immediately uproot and destroy infected plants. "
            "Disinfect tools and avoid replanting in the same area."
        )
    if disease == "black_sigatoka":
        return (
            "Apply recommended fungicides and remove infected leaves. "
            "Improve field aeration."
        )
    return "Plant is healthy. Maintain good farm hygiene."

# ---------------- PREDICTION ENDPOINT ----------------
@app.post("/predict", response_model=BananaDiseaseResponse)
async def predict_banana_disease(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = preprocess_image(image_bytes)

    preds = model.predict(image)[0]
    idx = np.argmax(preds)

    disease = CLASS_NAMES[idx]
    prob = float(preds[idx])

    return BananaDiseaseResponse(
        disease=disease,
        probability=round(prob * 100, 2),
        severity=severity_score(prob, disease),
        recommendations=recommendations(disease),
    )
