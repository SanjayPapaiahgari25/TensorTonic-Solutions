import torch
import math

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    positions = torch.arange(seq_length, dtype=torch.float64).unsqueeze(1)
    
    indices = torch.arange(0, d_model, 2)
    
    pos_encodings = torch.zeros((seq_length,d_model))
        
    pos_embedding = positions*torch.exp(-indices*math.log(10000.0)/d_model)
        
    pos_encodings[:,0::2] = torch.sin(pos_embedding)
    pos_encodings[:,1::2] = torch.cos(pos_embedding)
    
    return pos_encodings