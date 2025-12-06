# data_loader.py
import pandas as pd

def load_dataset(path):
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print("Failed to load", path, ":", e)
        return None
    return df
