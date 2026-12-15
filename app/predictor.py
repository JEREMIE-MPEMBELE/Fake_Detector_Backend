import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_LOCAL_MODEL = str(
    Path(__file__).resolve().parents[2] / "models" / "distilbert_fakenews"
)
MODEL_ID = os.getenv("MODEL_ID", DEFAULT_LOCAL_MODEL)

LABELS = {
    0: "Real",
    1: "Fake",
}


class FakeNewsPredictor:
    def __init__(self, model_source: str = MODEL_ID):
        if not model_source:
            raise ValueError("Aucune source de modèle spécifiée.")

        local_path = Path(model_source)
        self.model_source = str(local_path) if local_path.exists() else model_source
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None

    def _ensure_loaded(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_source, use_fast=False
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_source)

        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_source,
            low_cpu_mem_usage=True,
        )
        model.to(self.device)
        model.eval()
        self.model = model

    def predict(self, text: str, max_length: int = 128) -> dict:
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Le texte à analyser ne peut pas être vide.")

        self._ensure_loaded()

        inputs = self.tokenizer(
            cleaned_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).squeeze(0).cpu().tolist()

        label_id = 0 if probs[0] >= probs[1] else 1
        return {
            "prediction": LABELS[label_id],
            "label_id": label_id,
            "confidence": round(probs[label_id], 4),
            "probabilities": {
                LABELS[0]: round(probs[0], 4),
                LABELS[1]: round(probs[1], 4),
            },
        }
