import numpy as np

def row_summary(data: list, threshold: float) -> np.ndarray:
    """
    Returns a float64 array of shape (3, m, n): mask, any-row, all-row.
    """
    data = np.asarray(data)

    # greater_than_mask = np.where(data > threshold, 1.0, 0.0)

    threshold_check = data > threshold
    mask_row = np.where(threshold_check, 1.0, 0.0)
    any_row = np.where(np.any(threshold_check, axis=1, keepdims=True), data, 0)
    all_row = np.where(np.all(threshold_check, axis=1, keepdims=True), data, 0)
                       
    
    # any_row_filtered_data = []
    
    # for i, row in enumerate(any_row_filter):
    #     if row == False:
    #         any_row_filtered_data.append([0 for _ in data[i]])
    #     else:
    #         any_row_filtered_data.append(data[i])

    # all_row_filtered_data = []
    
    # for i, row in enumerate(all_row_filter):
    #     if row == False:
    #         all_row_filtered_data.append([0 for _ in data[i]])
    #     else:
    #         all_row_filtered_data.append(data[i])
            
    # filtered_data.append(any_row_filtered_data)
    # filtered_data.append(all_row_filtered_data)
    # print(any_row)
    # print(all_row)
    # print(mask_row)
    # print(np.stack((mask_row, any_row, all_row), axis=0))
    
    return np.stack((mask_row, any_row, all_row), axis=0, dtype=np.float64)
    
