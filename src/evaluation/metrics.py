import re
import string
from collections import Counter


def normalize(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction, ground_truth):
    return int(normalize(prediction) == normalize(ground_truth))


def f1_score(prediction, ground_truth):
    pred_toks = normalize(prediction).split()
    truth_toks = normalize(ground_truth).split()

    if not pred_toks or not truth_toks:
        return int(pred_toks == truth_toks)

    common = Counter(pred_toks) & Counter(truth_toks)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_toks)
    recall = num_common / len(truth_toks)
    return 2 * precision * recall / (precision + recall)


def cost_efficiency(f1, total_tokens):
    if total_tokens == 0:
        return 0.0
    return (f1 / total_tokens) * 1000


def evaluate_result(result, ground_truth):
    pred = result["answer"]
    f1 = f1_score(pred, ground_truth)
    return {
        "exact_match": exact_match(pred, ground_truth),
        "f1": f1,
        "total_tokens": result["usage"]["total_tokens"],
        "cost_efficiency": cost_efficiency(f1, result["usage"]["total_tokens"]),
        "recursion_depth": result.get("recursion_depth", 0),
    }
