import numpy as np

def majority_classifier(y_train: list, X_test: list) -> np.ndarray:
    """
    Returns a one-dimensional NumPy array.
    """
    # Write code here
    freq_dict = {}

    for y in y_train:
        if y in freq_dict:
            freq_dict[y] += 1
        else:
            freq_dict[y] = 1

    max_class = None
    for y in y_train:
        if max_class is None or freq_dict[max_class]<freq_dict[y]:
            max_class = y

    return np.array([max_class for i in range(len(X_test))])