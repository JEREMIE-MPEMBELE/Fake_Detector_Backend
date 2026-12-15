from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.predictor import FakeNewsPredictor

app = FastAPI(
    title="FakeNews Detector API",
    description="Détection Real vs Fake avec DistilCamemBERT",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = FakeNewsPredictor()


class NewsInput(BaseModel):
    text: str = Field(
        ..., min_length=10, description="Texte de l'article à analyser"
    )


@app.get("/")
def root():
    return {
        "project": "FakeDetector",
        "description": (
            "API de détection de fake news en français basée sur DistilCamemBERT"
            " fine-tuné."
        ),
        "author": "Jérémie Mpembele",
        "model": {
            "base": "cmarkea/distilcamembert-base",
            "source": predictor.model_source,
            "test_accuracy": "95.93%",
        },
        "endpoints": {
            "root": "/",
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(predictor.device),
        "model_source": predictor.model_source,
    }


@app.post("/predict")
def predict_news(payload: NewsInput):
    try:
        return predictor.predict(payload.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
