import numpy as np

def original_and_clipped(data: list, row_idx: int, lo: float, hi: float) -> np.ndarray:
    """
    Returns a (2, n) float64 array: original row, then clipped row.
    """
    data = np.asarray(data)

    row = data[row_idx]
    rows = []
    clipped_row = []
    rows.append(row)
    
    for d in row:
        if d>=lo and d<=hi:
            clipped_row.append(d)
        elif d < lo:
            clipped_row.append(lo)
        else:
            clipped_row.append(hi)
            
    rows.append(clipped_row)

    return rows
