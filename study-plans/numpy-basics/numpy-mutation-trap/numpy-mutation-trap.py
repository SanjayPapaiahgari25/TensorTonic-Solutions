import numpy as np

def original_and_clipped(data: list, row_idx: int, lo: float, hi: float) -> np.ndarray:
    """
    Returns a (2, n) float64 array: original row, then clipped row.
    """
    data = np.asarray(data)

    row = data[row_idx]
    clipped_row = np.clip(row, lo, hi)
    rows = [row, clipped_row]
    # rows.append(row)
            
    # rows.append(clipped_row)

    return rows
