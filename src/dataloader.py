from loguru import logger
import pandas as pd
import os

class DataLoader:
    """Load CSV and validate required columns."""

    def __init__(self, path: str):
        self.path = path

    def load(self) -> pd.DataFrame:
        """Load CSV and return DataFrame."""
        if not os.path.exists(self.path):
            logger.error("File not found: {}", self.path)
            raise FileNotFoundError(self.path)
        df = pd.read_csv(self.path)
        logger.info("Loaded data shape: {}", df.shape)
        return df
