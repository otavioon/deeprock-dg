import pandas as pd
import spfm
import traceback

model_registry = pd.read_csv("models_registry.csv")
loaded_ok = 0
print(f"There are {len(model_registry)} available models!")

for r_idx, row in model_registry.iterrows():
    registry_name = row["registry"]
    try:
        model = spfm.mlflow.load_model(registry_name)
        print(f"Model '{registry_name}' loaded successfully")
        loaded_ok += 1
    except Exception as e:
        print(f"Error loading '{registry_name}': {e}")
        traceback.print_exc()

print(f"Loaded {loaded_ok} / {len(model_registry)} models")