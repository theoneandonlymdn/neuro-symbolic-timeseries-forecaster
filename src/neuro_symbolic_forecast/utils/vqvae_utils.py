import numpy as np

def compute_transition_matrix(symbols: np.ndarray | list[int],
                              num_codes: int) -> np.ndarray:
    """
    Compute transition probabilities P(next | current) as a (K,K) matrix.
    """
    syms = np.asarray(symbols, dtype=int)
    if syms.size < 2:
        return np.zeros((num_codes, num_codes), dtype=float)

    counts = np.zeros((num_codes, num_codes), dtype=float)
    for a, b in zip(syms[:-1], syms[1:]):
        if 0 <= a < num_codes and 0 <= b < num_codes:
            counts[a, b] += 1.0

    row_sums = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        probs = counts / np.maximum(row_sums, 1e-12)
    return probs