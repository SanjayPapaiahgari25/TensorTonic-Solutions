import math
import torch


def attend_with_cache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cache_k: torch.Tensor, cache_v: torch.Tensor) -> dict:
    """
    Returns the attention output for the new token and the caches with its key and value added.
    """
    cache_k = torch.cat((cache_k, k.unsqueeze(0)), dim=0)
    cache_v = torch.cat((cache_v, v.unsqueeze(0)), dim=0)
    d = q.shape[0]
    W = torch.softmax((cache_k@q.unsqueeze(1))/math.sqrt(d), dim=0)
    output = (W.T@cache_v).squeeze(0)

    return {"output": output, "cache_k": cache_k, "cache_v": cache_v}
    
