import numpy as np

def percentiles(x: list, q: list) -> np.ndarray:
    """
    Returns a NumPy array of percentiles.
    """
    # Write code here
    x = np.array(sorted(x))
    n = x.shape[0]

    percentile_list = []

    for quantile in q:
        r = (quantile/100)*(n-1)
        l = int(np.floor(r))
        u = int(np.ceil(r))
        w = r - l
        p_q = (1 - w)*x[l] + (w*x[u])
        percentile_list.append(p_q)

    return np.asarray(percentile_list)