def plan_step(running: list[dict], waiting: list[dict], max_batch: int, token_budget: int, chunked: bool) -> dict:
    """
    Returns {request id: tokens to process} for one continuous batching step.
    """
    processed_batch = {}
    
    for running_job in running:
        
        if len(processed_batch)==max_batch:
            break
        
        prompt_left = running_job["prompt_left"]
        id = running_job["id"]

        if prompt_left==0:
            processed_batch[id] = 1
            token_budget -= 1
        
    for running_job in running:
        
        if len(processed_batch)==max_batch:
            break

        prompt_left = running_job["prompt_left"]
        id = running_job["id"]

        if id in processed_batch:
            continue
        
        if token_budget > 0:
            if not chunked:
                if prompt_left <= token_budget:
                    processed_batch[id] = prompt_left
                    token_budget -= prompt_left
            else:
                min_tokens = min(prompt_left, token_budget)
                processed_batch[id] = min_tokens
                token_budget -= min_tokens
    
    for waiting_job in waiting:
        
        if len(processed_batch)==max_batch:
            break
        
        if token_budget>0:
            prompt_left = waiting_job["prompt_left"]
            id = waiting_job["id"]

            if prompt_left <= token_budget:
                processed_batch[id] = prompt_left
                token_budget -= prompt_left
            elif chunked and prompt_left > token_budget:
                processed_batch[id] = token_budget
                token_budget = 0
            else:
                break
            # if not chunked:
            #     if prompt_left <= token_budget:
            #         processed_batch[id] = prompt_left
            #         token_budget -= prompt_left
            #     else:
            #         break
            # else:
            #     if prompt_left <= token_budget:
            #         processed_batch[id] = prompt_left
            #         token_budget -= prompt_left
                
            #     else:
            #         processed_batch[id] = token_budget
            #         token_budget = 0

    return processed_batch
                
            
