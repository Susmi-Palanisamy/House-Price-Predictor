import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import gradio as gr

saved = joblib.load("model.pkl")
model = saved["model"]
FEATURES = saved["features"]

app = FastAPI()

class PredictRequest(BaseModel):
    features: dict

@app.get("/")
def home():
    return {"message": "Go to /gradio for the UI"}

@app.post("/predict")
def predict(req: PredictRequest):
    row = [req.features[f] for f in FEATURES]
    pred = model.predict([row])[0]
    return {"prediction": float(pred)}

def gr_predict(*args):
    pred = model.predict([args])[0]
    return float(pred)

inputs = [gr.Number(label=f) for f in FEATURES]
demo = gr.Interface(fn=gr_predict, inputs=inputs, outputs="number", title="House Price Predictor")

gr.mount_gradio_app(app, demo, path="/gradio")
