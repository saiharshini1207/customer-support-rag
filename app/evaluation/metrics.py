import re


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"\b\w+\b", text.lower())
    return set(words)


def evaluate_answer(expected: str, actual: str) -> float:
    """Evaluates answer similarity using exact match and token overlap F1 score."""
    exp_clean = expected.strip().lower()
    act_clean = actual.strip().lower()

    if exp_clean == act_clean:
        return 1.0

    exp_tokens = _tokenize(expected)
    act_tokens = _tokenize(actual)

    if not exp_tokens or not act_tokens:
        return 0.0

    intersection = exp_tokens.intersection(act_tokens)
    if not intersection:
        return 0.0

    precision = len(intersection) / len(act_tokens)
    recall = len(intersection) / len(exp_tokens)

    f1 = 2 * (precision * recall) / (precision + recall)
    return round(f1, 4)
