# evaluate.py
import argparse, os, yaml
from utils.io     import load_predictions, load_references, validate_lengths
from utils.report import print_report, save_report

def extract_model_name(model_path: str) -> str:
    """
    Strips the model name from a folder path.
    e.g. "/home/user/models/qwen3-8b-finqa-ft/" → "qwen3-8b-finqa-ft"
    """
    return os.path.basename(os.path.normpath(model_path))

def main():
    parser = argparse.ArgumentParser(description="Evaluation Pipeline")
    parser.add_argument(
        "--predictions", required=True,
        help="Path to model output file (.json or .csv). Must contain a key matching pred_key in config."
    )
    parser.add_argument(
        "--references", required=True,
        help="Path to ground truth file (.json or .csv). Must contain a key matching gold_key in config."
    )
    parser.add_argument(
        "--mode", required=True, choices=["numeric", "text", "both"],
        help="'numeric' for FinQA-style number eval, 'text' for BERTScore/ROUGE, 'both' for all."
    )
    parser.add_argument(
        "--model-path", default="",
        help="Path to the fine-tuned model folder. Model name is extracted automatically from the folder name."
    )
    parser.add_argument(
        "--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"),
        help="Path to config.yaml. Defaults to the config in the eval_pipeline folder."
    )
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Derive model name from path if provided
    model_name = extract_model_name(args.model_path) if args.model_path else "unnamed_model"

    # Load data
    predictions = load_predictions(args.predictions, pred_key=cfg.get("pred_key", "prediction"))
    references  = load_references(args.references,   gold_key=cfg.get("gold_key", "answer"))
    validate_lengths(predictions, references)
    print(f"\nLoaded {len(predictions)} samples.")
    print(f"Model  : {model_name}")
    print(f"Mode   : {args.mode}")

    # Run selected evaluation tracks
    if args.mode in ("numeric", "both"):
        from metrics.numeric_metrics import run_numeric_eval
        print("\n[Numeric Evaluation]")
        num_results = run_numeric_eval(predictions, references, tol=cfg["numeric_tolerance"])
        print_report("numeric", num_results, model_name)
        save_report("numeric", num_results, model_name)

    if args.mode in ("text", "both"):
        from metrics.text_metrics import run_text_eval
        print("\n[Text Evaluation]")
        txt_results = run_text_eval(
            predictions, references,
            bertscore_model=cfg["bertscore_model"],
            hf_cache_dir=cfg["hf_cache_dir"],
        )
        print_report("text", txt_results, model_name)
        save_report("text", txt_results, model_name)

if __name__ == "__main__":
    main()