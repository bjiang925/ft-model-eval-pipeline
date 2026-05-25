# metrics/numeric_metrics.py
import re

def normalize_num(text: str) -> str:
    return text.strip().lower().replace(",", "").replace("%", "").replace("$", "")

def extract_number(text: str) -> float | None:
    """Pull the first valid number (including scientific notation) from a string."""
    cleaned = normalize_num(text)
    match   = re.search(r"-?\d+\.?\d*(?:e[+-]?\d+)?", cleaned)
    return float(match.group()) if match else None

def exact_match_numeric(pred: str, gold: str) -> bool:
    return normalize_num(pred) == normalize_num(gold)

def execution_accuracy(pred: str, gold: str, tol: float = 1e-4) -> bool:
    """
    Primary FinQA metric.
    Falls back to string exact match if either side has no parseable number.
    """
    p_num = extract_number(pred)
    g_num = extract_number(gold)
    if p_num is None or g_num is None:
        return exact_match_numeric(pred, gold)
    return abs(p_num - g_num) <= tol

def run_numeric_eval(predictions: list[str], references: list[str], tol: float = 1e-4) -> dict:
    em_results   = [exact_match_numeric(p, r) for p, r in zip(predictions, references)]
    exec_results = [execution_accuracy(p, r, tol) for p, r in zip(predictions, references)]
    return {
        "exact_match":        round(sum(em_results)   / len(em_results),   4),
        "execution_accuracy": round(sum(exec_results) / len(exec_results), 4),
        "n_samples":          len(predictions),
    }