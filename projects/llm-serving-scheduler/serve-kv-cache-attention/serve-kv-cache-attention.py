import torch


def attend_with_cache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cache_k: torch.Tensor, cache_v: torch.Tensor) -> dict:
    """
    Returns the attention output for the new token and the caches with its key and value added.
    """
    cache_k = torch.cat((cache_k, k.unsqueeze(0)), dim=0)
    cache_v = torch.cat((cache_v, v.unsqueeze(0)), dim=0)
    attention_scores = (cache_k@q)/(q.shape[0] ** 0.5)
    W = torch.softmax(attention_scores, dim=0)
    output = W @ cache_v

    return {"output": output, "cache_k": cache_k, "cache_v": cache_v}
    
