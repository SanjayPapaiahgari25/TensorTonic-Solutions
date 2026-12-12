import numpy as np

def select_by_index(arr: list, indices: list, axis: int) -> np.ndarray:
    """
    Returns a 2D float64 array of the selected rows or columns.
    """
    arr = np.asarray(arr).astype(np.float64)
    if axis==1:
        return arr[:,indices]
    return arr[indices,:]
