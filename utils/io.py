# utils/io.py
import json, csv

def load_predictions(path: str, pred_key: str = "prediction") -> list[str]:
    """Load model output strings from a JSON or CSV file."""
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        return [str(d[pred_key]) for d in data]

    elif path.endswith(".csv"):
        results = []
        with open(path) as f:
            for row in csv.DictReader(f):
                results.append(row[pred_key])
        return results

    raise ValueError(f"Unsupported format: {path}. Use .json or .csv")


def load_references(path: str, gold_key: str = "answer") -> list[str]:
    """Load ground truth answer strings from a JSON or CSV file."""
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        return [str(d[gold_key]) for d in data]

    elif path.endswith(".csv"):
        results = []
        with open(path) as f:
            for row in csv.DictReader(f):
                results.append(row[gold_key])
        return results

    raise ValueError(f"Unsupported format: {path}. Use .json or .csv")


def validate_lengths(predictions: list, references: list):
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs "
            f"{len(references)} references. Check that both files cover the same samples."
        )