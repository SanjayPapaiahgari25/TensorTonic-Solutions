import numpy as np

def original_and_clipped(data: list, row_idx: int, lo: float, hi: float) -> np.ndarray:
    """
    Returns a (2, n) float64 array: original row, then clipped row.
    """
    data = np.asarray(data)

    row = data[row_idx]
    clipped_row = np.clip(row, lo, hi)

    return np.array([row, clipped_row], dtype=np.float64)
