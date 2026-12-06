import math

def get_pth_percentile(metric_list: list, p: int) -> float:
    m = len(metric_list)
    return float(metric_list[max(1, math.ceil((p*m)/100))-1])

def get_tbt_list(token_ms: list) -> list:
    tbt = []
    for i,j in zip(token_ms[:-1], token_ms[1:]):
        tbt.append(j-i)
    return tbt

def serving_metrics(requests: list[dict]) -> dict:
    """
    Returns latency percentiles and throughput for a finished serving run.
    """
    ttft_list = []
    tpot_list = []
    tbt_list = []
    e2e_list = []
    token_count = 0
    
    min_arrival_ms = float('inf')
    max_token_ms = -float('inf')

    for request in requests:
        first_token_ms = request["token_ms"][0]
        last_token_ms = request["token_ms"][-1]
        arrival_ms = request["arrival_ms"]
        n = len(request["token_ms"])
        token_count += n
        ttft = first_token_ms - arrival_ms
        ttft_list.append(ttft)
        e2e = last_token_ms - arrival_ms
        e2e_list.append(e2e)
        min_arrival_ms = min(min_arrival_ms, arrival_ms)
        max_token_ms = max(max_token_ms, last_token_ms)

        if n>=2:
            tpot = (last_token_ms - first_token_ms)/(n-1)
            tpot_list.append(tpot)

        tbt = get_tbt_list(request["token_ms"])
        tbt_list.extend(tbt)
    
    ttft_list.sort()
    ttft_p50 = get_pth_percentile(ttft_list,50)
    ttft_p99 = get_pth_percentile(ttft_list,99)

    tpot_p50 = None
    
    if tpot_list:
        tpot_list.sort()
        tpot_p50 = get_pth_percentile(tpot_list,50)

    tbt_p99 = None
    if tbt_list:
        tbt_list.sort()
        tbt_p99 = get_pth_percentile(tbt_list,99)

    e2e_list.sort()
    e2e_p99 = get_pth_percentile(e2e_list,99)

    throughput_tok_s = (token_count*1000)/(max_token_ms - min_arrival_ms)
    
    return {
        "ttft_p50": ttft_p50, 
        "ttft_p99": ttft_p99, 
        "tpot_p50": tpot_p50,
        "tbt_p99": tbt_p99,
        "e2e_p99": e2e_p99,
        "throughput_tok_s": throughput_tok_s
    }
