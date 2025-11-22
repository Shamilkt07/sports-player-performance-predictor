# src/preprocessor.py
from loguru import logger
import pandas as pd

class Preprocessor:
    """Preprocess FIFA dataset: drop useless columns + fill missing values."""

    def __init__(self):
        self.num_cols = None
        self.cat_cols = None

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 1) Drop columns that are not useful or have free-form text
        drop_cols = [
            "player_url", "dob", "player_tags", "real_face",
            "team_jersey_number", "player_positions", "short_name", "long_name"
        ]
        for col in drop_cols:
            if col in df.columns:
                df.drop(columns=[col], inplace=True)

        # 2) Separate numeric and categorical
        self.num_cols = df.select_dtypes(include="number").columns.tolist()
        self.cat_cols = df.select_dtypes(exclude="number").columns.tolist()

        # 3) Numeric: fill NaN with median
        for col in self.num_cols:
            df[col].fillna(df[col].median(), inplace=True)

        # 4) Categorical: fill NaN with mode (most frequent)
        for col in self.cat_cols:
            if df[col].isnull().any():
                try:
                    df[col].fillna(df[col].mode().iloc[0], inplace=True)
                except Exception:
                    df[col].fillna("missing", inplace=True)

        # 5) Final safety: convert any remaining NaNs to sensible defaults
        if df.isnull().sum().sum() > 0:
            logger.warning("Remaining NaNs found: %d — filling with zeros / 'missing'.", df.isnull().sum().sum())
            for col in df.columns:
                if df[col].isnull().any():
                    if col in self.num_cols:
                        df[col].fillna(0, inplace=True)
                    else:
                        df[col].fillna("missing", inplace=True)

        logger.info("Preprocessing complete. Final shape: %s", df.shape)
        return df
