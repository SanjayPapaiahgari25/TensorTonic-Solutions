def plan_step(running: list[dict], waiting: list[dict], max_batch: int, token_budget: int, chunked: bool) -> dict:
    """
    Returns {request id: tokens to process} for one continuous batching step.
    """
    processed_batch = {}
    
    for running_job in running:
        
        prompt_left = running_job["prompt_left"]
        rid = running_job["id"]

        if prompt_left==0:
            processed_batch[rid] = 1
            token_budget -= 1
        
    for running_job in running:
        
        prompt_left = running_job["prompt_left"]
        rid = running_job["id"]

        if rid in processed_batch:
            continue
        
        if token_budget > 0:
            min_tokens = min(prompt_left, token_budget)
            processed_batch[rid] = min_tokens
            token_budget -= min_tokens
    
    for waiting_job in waiting:
        
        if len(processed_batch)==max_batch:
            break
        
        if token_budget>0:
            prompt_left = waiting_job["prompt_left"]
            rid = waiting_job["id"]

            if prompt_left <= token_budget:
                processed_batch[rid] = prompt_left
                token_budget -= prompt_left
            elif chunked and prompt_left > token_budget:
                processed_batch[rid] = token_budget
                token_budget = 0
            else:
                break

    return processed_batch
                
            
