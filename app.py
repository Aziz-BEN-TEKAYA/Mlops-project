

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import REGION_MAP, load_model, predict

# Chemin du modèle sauvegardé par save_model() (main.py --train)
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

NIVEAUX = {
    1: "Primaire (Preschool à 5th-6th)",
    2: "Secondaire inachevé (7th à 12th)",
    3: "Lycée / études courtes (HS-grad, Some-college, Assoc)",
    4: "Supérieur (Bachelors et plus)",
}

app = FastAPI(title="API niveau d'études (Adult)", version="1.0.0")

# Chargement du modèle UNE seule fois, au démarrage de l'API
try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH.name}")
except FileNotFoundError:
    model = None
    print(f"Modèle introuvable : {MODEL_PATH} (lancez d'abord main.py --train)")


class Person(BaseModel):
    """Caractéristiques d'une personne, au format brut du dataset Adult."""

    age: int = Field(..., ge=17, le=90)
    workclass: str
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(0, ge=0)
    capital_loss: int = Field(0, ge=0)
    hours_per_week: int = Field(..., ge=1, le=99)
    native_country: str
    income: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "age": 45,
                    "workclass": "Private",
                    "marital_status": "Married-civ-spouse",
                    "occupation": "Prof-specialty",
                    "relationship": "Husband",
                    "race": "White",
                    "sex": "Male",
                    "capital_gain": 0,
                    "capital_loss": 0,
                    "hours_per_week": 50,
                    "native_country": "United-States",
                    "income": ">50K",
                }
            ]
        }
    }


@app.get("/")
def index():
    """Vérifie que l'API est en ligne et que le modèle est chargé."""
    return {"message": "API en ligne", "model_loaded": model is not None}


@app.post("/predict")
def predict_endpoint(person: Person):
    """Prédit le niveau d'études (1 à 4) d'une personne."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    try:
        # Mêmes transformations que prepare_data() : gain et region
        row = {
            "age": person.age,
            "hours_per_week": person.hours_per_week,
            "gain": person.capital_gain - person.capital_loss,
            "workclass": person.workclass,
            "marital_status": person.marital_status,
            "occupation": person.occupation,
            "relationship": person.relationship,
            "race": person.race,
            "sex": person.sex,
            "region": REGION_MAP.get(person.native_country, "Other"),
            "income": person.income,
        }
        # DataFrame avec noms de colonnes : le modèle sélectionne les colonnes par nom
        niveau = int(predict(model, pd.DataFrame([row]))[0])
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Erreur pendant la prédiction : {error}"
        ) from error
    return {"prediction": niveau, "label": NIVEAUX[niveau]}
