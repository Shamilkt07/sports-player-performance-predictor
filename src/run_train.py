from src.trainer import ModelTrainer
import pandas as pd
import os
from loguru import logger

logger.info("Loading cleaned data...")
df_path = os.path.join("data", "players_clean.csv")
if not os.path.exists(df_path):
    raise FileNotFoundError(f"Cleaned data not found: {df_path}")

df = pd.read_csv(df_path)
print("Columns:", df.columns.tolist()[:30])

# FIFA dataset target
target = "overall"
if target not in df.columns:
    raise ValueError(f"Target column '{target}' not found.")

os.makedirs("models", exist_ok=True)

trainer = ModelTrainer("models/model.pkl")
best_name, best_rmse = trainer.train(df, target)

print("\nBest Model:", best_name)
print("Best RMSE:", best_rmse)
