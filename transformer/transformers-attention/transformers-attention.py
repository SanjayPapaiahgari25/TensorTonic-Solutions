import torch

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns the scaled dot-product attention output.
    """
    dk = K.shape[-1]
    qk = torch.matmul(Q,K.transpose(-2, -1))/(dk**0.5)
    
    return torch.matmul(torch.softmax(qk, dim=-1), V)
    