import numpy as np

def policy_value(df, actions):
    return float((df["outcome"] * actions).mean())
