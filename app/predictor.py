import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

DEFAULT_LOCAL_MODEL = str(
    Path(__file__).resolve().parents[2] / "models" / "distilbert_fakenews_onnx"
)
MODEL_ID = os.getenv("MODEL_ID", "Jeremie-ML-X/fake-detector-distilcamembert")
ONNX_FILENAME = os.getenv("ONNX_FILENAME", "model_quantized.onnx")

LABELS = {
    0: "Real",
    1: "Fake",
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


class FakeNewsPredictor:
    def __init__(
        self,
        model_source: str = MODEL_ID,
        onnx_filename: str = ONNX_FILENAME,
    ):
        if not model_source:
            raise ValueError("Aucune source de modèle spécifiée.")

        local_path = Path(model_source)
        self.model_source = str(local_path) if local_path.exists() else model_source
        self.onnx_filename = onnx_filename
        self.device = "cpu"
        self.tokenizer = None
        self.session = None

    def _ensure_loaded(self) -> None:
        if self.session is not None and self.tokenizer is not None:
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_source, use_fast=False
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_source)

        local_candidate = Path(self.model_source) / self.onnx_filename
        if local_candidate.exists():
            onnx_model_path = str(local_candidate)
        else:
            onnx_model_path = hf_hub_download(
                repo_id=self.model_source,
                filename=self.onnx_filename,
            )

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            onnx_model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, text: str, max_length: int = 128) -> dict:
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Le texte à analyser ne peut pas être vide.")

        self._ensure_loaded()

        encoded = self.tokenizer(
            cleaned_text,
            return_tensors="np",
            truncation=True,
            padding=True,
            max_length=max_length,
        )

        feed_dict = {
            "input_ids": encoded["input_ids"].astype(np.int64),
            "attention_mask": encoded["attention_mask"].astype(np.int64),
        }

        logits = self.session.run(["logits"], feed_dict)[0]
        probs = _softmax(logits)[0]

        label_id = int(np.argmax(probs))
        return {
            "prediction": LABELS[label_id],
            "label_id": label_id,
            "confidence": round(float(probs[label_id]), 4),
            "probabilities": {
                LABELS[0]: round(float(probs[0]), 4),
                LABELS[1]: round(float(probs[1]), 4),
            },
        }
