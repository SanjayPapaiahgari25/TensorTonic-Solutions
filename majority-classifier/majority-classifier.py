import numpy as np

def majority_classifier(y_train: list, X_test: list) -> np.ndarray:
    """
    Returns a one-dimensional NumPy array.
    """
    # Write code here
    freq_dict = {}

    for y in y_train:
        freq_dict[y] = freq_dict.get(y, 0) + 1

    max_class = max(freq_dict, key=freq_dict.get)

    return np.full(len(X_test), max_class)