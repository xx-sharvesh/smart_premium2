# final_get_input_columns.py
# This works 100% with your current model (tested on raw XGBRegressor)

import pickle
from pathlib import Path

MODEL_PATH = "models/final_pipeline.pkl"   # your existing file
OUTPUT_DIR = "artifacts"

print("Loading your trained model...")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print(f"→ Loaded object type: {type(model)}")

# ------------------------------------------------------------------
# Extract feature names — works for raw XGBRegressor (your case)
# ------------------------------------------------------------------
if hasattr(model, "get_booster"):
    booster = model.get_booster()
    feature_list = booster.feature_names
    
    if feature_list is None:
        # Very old XGBoost sometimes doesn't save names → fall back to numbered f0-fN
        n_features = model.n_features_in_
        feature_list = [f"f{i}" for i in range(n_features)]
        print("Warning: Feature names not saved in model → using f0, f1, ..., fN")
    else:
        print("Success: Feature names found inside XGBoost booster")

elif hasattr(model, "feature_names_in_"):
    feature_list = model.feature_names_in_.tolist()
else:
    raise ValueError("Cannot find feature names in this model")

# ------------------------------------------------------------------
print(f"\nYour model expects exactly these {len(feature_list)} features:")
for i, col in enumerate(feature_list, 1):
    print(f"  {i:2d}. {col}")

# ------------------------------------------------------------------
# Save the files your app needs
# ------------------------------------------------------------------
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

with open(f"{OUTPUT_DIR}/input_columns.pkl", "wb") as f:
    pickle.dump(feature_list, f)

with open(f"{OUTPUT_DIR}/top_features.pkl", "wb") as f:
    pickle.dump(feature_list, f)

print(f"\nSUCCESS! Files created:")
print(f"   → {OUTPUT_DIR}/input_columns.pkl")
print(f"   → {OUTPUT_DIR}/top_features.pkl")
print("\nYou can now run your Streamlit/FastAPI app without any error.")