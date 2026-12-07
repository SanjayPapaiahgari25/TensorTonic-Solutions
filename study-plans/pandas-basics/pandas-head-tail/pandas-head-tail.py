import pandas as pd

def head_tail(data: dict, n: int) -> dict:
    """
    Returns head and tail as dictionaries mapping columns to value lists.
    """
    df = pd.DataFrame(data)
    # print(type(df.head(n)))
    # print(type(df.head(n).to_dict(orient='list')))
    return {"head": df.head(n).to_dict(orient='list'), "tail": df.tail(n).to_dict(orient='list')}
