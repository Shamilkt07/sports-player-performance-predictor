from loguru import logger
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

class ModelTrainer:
    """Train regression models and save the best model."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        logger.info("Trainer initialized. Model will be saved at: {}", model_path)

    def _build_preprocessor(self, df: pd.DataFrame, features):
        num_features = df[features].select_dtypes(include="number").columns.tolist()
        cat_features = [c for c in features if c not in num_features]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_features),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ]
        )

        return preprocessor

    def train(self, df: pd.DataFrame, target: str):
        if target not in df.columns:
            raise ValueError(f"Target '{target}' not found in dataset.")

        features = [c for c in df.columns if c != target]

        preprocessor = self._build_preprocessor(df, features)

        X = df[features]
        y = df[target]

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        models = {
            "Linear Regression": Pipeline([
                ("preprocessor", preprocessor),
                ("model", LinearRegression())
            ]),
            "Random Forest": Pipeline([
                ("preprocessor", preprocessor),
                ("model", RandomForestRegressor(n_estimators=100, random_state=42))
            ]),
        }

        best_model = None
        best_rmse = float("inf")
        best_name = ""

        for name, model in models.items():
            logger.info("Training model: {}", name)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)

            mse = mean_squared_error(y_val, preds)   # returns mean squared error (no 'squared' kw)
            rmse = mse ** 0.5                        # root -> RMSE

            r2 = r2_score(y_val, preds)

            logger.info("{} → RMSE: {:.3f}, R2: {:.3f}", name, rmse, r2)

            if rmse < best_rmse:
                best_rmse = rmse
                best_name = name
                best_model = model

        joblib.dump(best_model, self.model_path)
        logger.success("BEST MODEL: {} saved to {}", best_name, self.model_path)

        return best_name, best_rmse
