import numpy as np

def percentiles(x: list, q: list) -> np.ndarray:
    """
    Returns a NumPy array of percentiles.
    """
    # Write code here
    x = np.sort(x)
    q = np.array(q)
    n = x.shape[0]


    r = (q*(n-1))/100
    l, u = np.floor(r).astype(int), np.ceil(r).astype(int)
    w = r - l
    
    return (1-w)*x[l] + w*x[u]