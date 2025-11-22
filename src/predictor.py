import joblib
import pandas as pd
from loguru import logger
import os

class Predictor:
    """Load trained model and make predictions."""

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = joblib.load(model_path)
        logger.info("Model loaded from {}", model_path)

    def predict(self, data: dict):
        """Predict performance from a dictionary of features."""
        df = pd.DataFrame([data])
        prediction = self.model.predict(df)[0]
        return prediction
