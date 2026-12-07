import os

import joblib

import config


def save_models(models, columns, metrics, path=config.MODEL_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"models": models, "columns": columns,
                 "metrics": metrics, "model": models["Случайный лес"]}, path)


def load_models(path=config.MODEL_FILE):
    return joblib.load(path)
