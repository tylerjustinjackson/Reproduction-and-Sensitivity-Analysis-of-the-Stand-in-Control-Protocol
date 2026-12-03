from typing import List
import numpy as np


def jains_fairness_index(rates: List[float]) -> float:
    arr = np.asarray(rates, dtype=float)
    if arr.size == 0 or np.all(arr == 0):
        return 1.0
    denom = arr.size * np.sum(arr**2)
    return float((np.sum(arr) ** 2) / denom) if denom > 0 else 1.0
