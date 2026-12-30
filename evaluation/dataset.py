import json
from pathlib import Path

DATASET_PATH = (
    Path(__file__).parent
    / "evaluation_dataset.json"
)

def load_evaluation_data():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data
