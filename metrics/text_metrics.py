# metrics/text_metrics.py
import os
from bert_score import score as bert_score_fn
from rouge_score import rouge_scorer as rouge_lib

def token_f1(pred: str, gold: str) -> float:
    pred_tokens = pred.strip().lower().split()
    gold_tokens = gold.strip().lower().split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    common    = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

def run_text_eval(
    predictions:     list[str],
    references:      list[str],
    bertscore_model: str  = "microsoft/deberta-v2-xlarge-mnli",
    hf_cache_dir:    str  = None,
    device:          str  = "cuda",
    batch_size:      int  = 64,
) -> dict:

    # Redirect HuggingFace cache to your data drive before any model is loaded
    if hf_cache_dir:
        os.environ["HF_HOME"] = hf_cache_dir

    # Token F1
    f1_scores = [token_f1(p, r) for p, r in zip(predictions, references)]

    # ROUGE-L
    scorer       = rouge_lib.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [
        scorer.score(r, p)["rougeL"].fmeasure
        for p, r in zip(predictions, references)
    ]

    # BERTScore
    print(f"  Running BERTScore with {bertscore_model}...")
    print(f"  Cache directory: {hf_cache_dir or 'default (~/.cache/huggingface)'}")
    P, R, F1 = bert_score_fn(
        predictions,
        references,
        lang="en",
        model_type=bertscore_model,
        device=device,
        batch_size=batch_size,
        verbose=False,
    )

    return {
        "token_f1":       round(sum(f1_scores)    / len(f1_scores),    4),
        "rouge_l":        round(sum(rouge_scores) / len(rouge_scores), 4),
        "bertscore_p":    round(P.mean().item(),  4),
        "bertscore_r":    round(R.mean().item(),  4),
        "bertscore_f1":   round(F1.mean().item(), 4),
        "n_samples":      len(predictions),
    }