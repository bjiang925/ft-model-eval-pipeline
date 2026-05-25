# utils/report.py
import json, os
from datetime import datetime

def get_results_dir() -> str:
    """
    Always saves to a 'results/' folder in the current working directory —
    i.e., wherever you ran the evaluate.py command from.
    """
    results_dir = os.path.join(os.getcwd(), "results")
    os.makedirs(results_dir, exist_ok=True)
    return results_dir

def print_report(mode: str, results: dict, model_name: str = ""):
    header = f"MODEL: {model_name}  |  MODE: {mode.upper()}  |  {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    print("\n" + "=" * 60)
    print(header)
    print("=" * 60)
    for k, v in results.items():
        print(f"  {k:<25}: {v}")
    print("=" * 60 + "\n")

def save_report(mode: str, results: dict, model_name: str = "") -> str:
    output_dir = get_results_dir()
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name  = model_name.replace(" ", "_") if model_name else "unknown_model"
    filename   = f"{safe_name}_{mode}_{timestamp}.json"
    filepath   = os.path.join(output_dir, filename)

    payload = {
        "model":     model_name,
        "mode":      mode,
        "timestamp": timestamp,
        "results":   results,
    }
    with open(filepath, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"  Report saved → {filepath}")
    return filepath