from difflib import SequenceMatcher


def _normalize(code: str) -> str:
    return " ".join(code.split())


def self_consistency_agreement(samples: list[str]) -> float:
    """Average pairwise text similarity among independently sampled patches.

    1.0 = the model gave essentially the same answer every time (stable).
    Near 0 = wildly different answers each time (internally uncertain),
    regardless of what the model claims its confidence is.
    """
    normalized = [_normalize(s) for s in samples if s]
    if len(normalized) < 2:
        return 1.0
    scores = []
    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            scores.append(SequenceMatcher(None, normalized[i], normalized[j]).ratio())
    return sum(scores) / len(scores)
