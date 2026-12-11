import numpy as np

def percentiles(x: list, q: list) -> np.ndarray:
    """
    Returns a NumPy array of percentiles.
    """
    # Write code here
    x = np.asarray(sorted(x))
    n = x.shape[0]

    percentile_list = []

    for quantile in q:
        r = (quantile/100)*(n-1)
        l = int(np.floor(r))
        w = r - l
        p_q = (1 - w)*x[l] + (w*x[int(np.ceil(r))])
        percentile_list.append(p_q)

    return np.asarray(percentile_list)