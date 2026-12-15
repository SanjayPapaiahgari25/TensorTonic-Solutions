import numpy as np

def row_summary(data: list, threshold: float) -> np.ndarray:
    """
    Returns a float64 array of shape (3, m, n): mask, any-row, all-row.
    """
    data = np.asarray(data)

    # greater_than_mask = np.where(data > threshold, 1.0, 0.0)
    filtered_data = [np.where(data > threshold, 1.0, 0.0)]
    
    any_row_filter = np.any(data > threshold, axis=1)
    all_row_filter = np.all(data > threshold, axis=1)
    
    any_row_filtered_data = []
    
    for i, row in enumerate(any_row_filter):
        if row == False:
            any_row_filtered_data.append([0 for _ in data[i]])
        else:
            any_row_filtered_data.append(data[i])

    all_row_filtered_data = []
    
    for i, row in enumerate(all_row_filter):
        if row == False:
            all_row_filtered_data.append([0 for _ in data[i]])
        else:
            all_row_filtered_data.append(data[i])
            
    # print(any_row_filter)
    filtered_data.append(any_row_filtered_data)
    filtered_data.append(all_row_filtered_data)
    return np.array(filtered_data)
    
