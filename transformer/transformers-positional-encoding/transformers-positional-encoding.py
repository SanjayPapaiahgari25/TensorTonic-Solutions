import torch

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    positions = torch.arange(seq_length).unsqueeze(-1)
    indices = torch.arange(d_model//2)
    pos_encodings = torch.zeros((seq_length,d_model))
        
    pos_embedding = torch.tensor(positions/(10000**((2*indices)/d_model)), dtype=torch.float32)
        
    pos_encodings[:,0::2] = torch.sin(pos_embedding)
    pos_encodings[:,1::2] = torch.cos(pos_embedding)
    
    return pos_encodings