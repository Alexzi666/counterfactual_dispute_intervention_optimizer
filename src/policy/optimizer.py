import numpy as np

def choose_action(score, threshold=0.5):
    return (score > threshold).astype(int)
