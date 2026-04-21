import math


def entropy(l: list) -> float:
    if len(l) == 0:
        raise ValueError("Invalid input: list must be non-empty.")

    occurence = {}
    for item in l:
        occurence[item] = occurence.get(item, 0) + 1

    result = 0.0
    for _, value in occurence.items():
        p = value / len(l)
        result -= p * math.log2(p)

    return result
