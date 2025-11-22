# run_preprocess.py (put at project root)
#PowerShell cannot run multi-line Python code directly.PowerShell threw errors because that syntax works only in Linux/macOS, not Windows.
#So we needed a clean way to run multiple Python lines.
"""4. It keeps your project clean and reusable

Instead of using messy one-liners in terminal, you now have:

src/preprocessor.py → preprocessing logic

run_preprocess.py → actual execution script

run_train.py → training script

model.pkl → trained model

This is exactly how ML engineers structure their projects."""


from src.dataloader import DataLoader
from src.preprocessor import Preprocessor
import os, pandas as pd

print("Loading raw data...")
dl = DataLoader(os.path.join("data", "players.csv"))
df = dl.load()

print("Preprocessing...")
prep = Preprocessor()
df_clean = prep.fit_transform(df)

out = os.path.join("data", "players_clean.csv")
df_clean.to_csv(out, index=False)
print("Saved cleaned file:", out)
print("Shape:", df_clean.shape)
print("Total missing values (after):", int(df_clean.isnull().sum().sum()))
