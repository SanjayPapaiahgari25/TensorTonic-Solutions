import math


def kv_cache_capacity(num_layers: int, num_kv_heads: int, head_dim: int, bytes_per_value: int,
                      memory_bytes: int, max_seq_len: int, block_size: int, request_lengths: list[int]) -> dict:
    """
    Returns the KV cache bytes per token and how many requests fit with reserved and with paged memory.
    """
    b = 2 * num_layers * num_kv_heads * head_dim * bytes_per_value
    reserved_fit = min(memory_bytes//(b*max_seq_len), len(request_lengths))
    paged_fit_requests = [-(-n//block_size)*block_size for n in request_lengths]
    paged_fit = 0
    used_tokens = 0
    max_tokens = memory_bytes/b
    for request in paged_fit_requests:
        if used_tokens + (request * b) <= memory_bytes:
            paged_fit += 1
            used_tokens += (request * b)
        else:
            break
    return {"bytes_per_token": b, "reserved_fit": reserved_fit, "paged_fit": paged_fit}
