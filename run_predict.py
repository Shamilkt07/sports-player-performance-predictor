# run_predict.py  (place in project root)
import os
import joblib
import pandas as pd
from loguru import logger

MODEL_PATH = os.path.join("models", "model.pkl")
CLEAN_DATA_PATH = os.path.join("data", "players_clean.csv")

def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    model = joblib.load(path)
    logger.info("Loaded model from %s", path)
    return model

def build_full_input(sample: dict, train_csv: str):
    """
    Read train CSV to get full feature list & default fills (median/mode).
    Return a single-row DataFrame ready for model.predict.
    """
    if not os.path.exists(train_csv):
        raise FileNotFoundError(train_csv)
    df_train = pd.read_csv(train_csv)

    # features used for training = all columns except target 'overall'
    target = "overall"
    if target not in df_train.columns:
        # fallback: assume last column is target if named differently
        features = df_train.columns[:-1].tolist()
    else:
        features = [c for c in df_train.columns if c != target]

    # compute defaults
    num_cols = df_train[features].select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in features if c not in num_cols]

    num_defaults = df_train[num_cols].median()
    cat_defaults = df_train[cat_cols].mode().iloc[0] if len(cat_cols) > 0 else pd.Series(dtype=object)

    # create full-row dict
    row = {}
    for f in features:
        if f in sample:
            row[f] = sample[f]
        else:
            if f in num_cols:
                row[f] = float(num_defaults.get(f, 0.0))
            else:
                row[f] = cat_defaults.get(f, "missing")

    # Return DataFrame with columns in same order
    full_df = pd.DataFrame([row], columns=features)
    return full_df

if __name__ == "__main__":
    # Example partial sample - you can edit these fields
    sample_player = {
        "age": 25,
        "height_cm": 180,
        "weight_kg": 75,
        "pace": 78,
        "shooting": 74,
        "passing": 75,
        "dribbling": 80,
        "defending": 40,
        # add more fields if you want, others will be filled from train stats
    }

    model = load_model(MODEL_PATH)
    X = build_full_input(sample_player, CLEAN_DATA_PATH)

    # debug: show which columns we passed
    print("Input columns for model:", X.columns.tolist())
    print("Input row preview:")
    print(X.head(1).T.head(50))  # show first 50 rows or features for inspection

    pred = model.predict(X)[0]
    print("\nPredicted Overall Rating:", float(pred))
