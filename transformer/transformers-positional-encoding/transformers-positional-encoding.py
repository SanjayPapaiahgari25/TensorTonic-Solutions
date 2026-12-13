import torch

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    pos_encodings = []
    for pos in range(seq_length):
        encodings = []
        i = 0
        while i < (d_model/2):
            
            pos_embedding = torch.tensor(pos/(10000**((2*i)/d_model)), dtype=torch.float32)
            
            encodings.append(torch.sin(pos_embedding).item())
            encodings.append(torch.cos(pos_embedding).item())
            
            i += 1

        pos_encodings.append(encodings)
    return torch.tensor(pos_encodings, dtype=torch.float32)