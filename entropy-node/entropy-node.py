import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    class_wise_count = {}
    n = len(y)
    for class_label in y:
        if class_label in class_wise_count:
            class_wise_count[class_label] += 1
        else:
            class_wise_count[class_label] = 1

    entropy = 0
    for label, count in class_wise_count.items():
        entropy += (count/n)*np.log2(count/n)
    
    return -entropy