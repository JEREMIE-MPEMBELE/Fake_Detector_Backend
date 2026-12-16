
# FakeDetector Backend API

API REST développée avec **FastAPI** pour la détection automatique de fake news en français (**Real** vs **Fake**), basée sur le modèle **DistilCamemBERT** fine-tuné (`Jeremie-ML-X/fake-detector-distilcamembert`) et optimisée en **ONNX INT8** (`model_quantized.onnx`) pour tourner sous la limite de **512 MB de RAM** de Render Free sans `PyTorch`.

## Aperçu technique

* **Modèle de base :** `cmarkea/distilcamembert-base` (précision test rapportée : `95.93 %`)
* **Source du modèle :** [`Jeremie-ML-X/fake-detector-distilcamembert`](https://huggingface.co/Jeremie-ML-X/fake-detector-distilcamembert)
* **Inférence :** `onnxruntime` (`CPUExecutionProvider`) sur `model_quantized.onnx` (quantification dynamique INT8)
* **Framework API :** FastAPI + Uvicorn + Pydantic

## Structure du dépôt

```text
.
├── .python-version
├── requirements.txt
└── app/
    ├── main.py
    └── predictor.py
```

## Endpoints

### `GET /`
Retourne les informations générales de l'API, les métadonnées du modèle et la liste des routes disponibles.

### `GET /health`
Vérifie l'état du service, l'environnement d'exécution (`cpu`) et la source du modèle configurée.

Exemple de réponse (`200 OK`) :
```json
{
  "status": "ok",
  "device": "cpu",
  "model_source": "Jeremie-ML-X/fake-detector-distilcamembert"
}
```

### `POST /predict`
Analyse un texte en français et renvoie la classe prédite ainsi que les probabilités associées.

Corps de la requête :
```json
{
  "text": "Exemple de texte ou d'extrait d'article à vérifier."
}
```

Exemple de réponse (`200 OK`) :
```json
{
  "prediction": "Real",
  "label_id": 0,
  "confidence": 0.6612,
  "probabilities": {
    "Real": 0.6612,
    "Fake": 0.3388
  }
}
```

### `GET /docs`
Documentation interactive Swagger UI générée automatiquement par FastAPI.

## Variables d'environnement

| Variable | Valeur par défaut | Description |
| --- | --- | --- |
| `MODEL_ID` | `Jeremie-ML-X/fake-detector-distilcamembert` | ID du dépôt Hugging Face ou chemin local contenant le tokenizer et le modèle ONNX |
| `ONNX_FILENAME` | `model_quantized.onnx` | Nom du fichier ONNX chargé par `onnxruntime` |

## Installation et exécution en local

1. Cloner le dépôt :
```bash
git clone [https://github.com/JEREMIE-MPEMBELE/Fake_Detector_Backend.git](https://github.com/JEREMIE-MPEMBELE/Fake_Detector_Backend.git)
cd Fake_Detector_Backend
```

2. Installer les dépendances :
```bash
pip install -r requirements.txt
```

3. Lancer le serveur FastAPI :
```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Déploiement sur Render

* **Build command :** `pip install -r requirements.txt`
* **Start command :** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

Sur l'offre gratuite Render, l'instance peut passer en veille après une période d'inactivité ; la première requête suivante déclenche un *cold start* avant de répondre.

## Auteur

**Jérémie Mpembele** — Master 1 Intelligence Artificielle et Data Science (UNIKIN)
- GitHub : [github.com/JEREMIE-MPEMBELE](https://github.com/JEREMIE-MPEMBELE)
- LinkedIn : [linkedin.com/in/jeremie-mpembele](https://linkedin.com/in/jeremie-mpembele)
```
