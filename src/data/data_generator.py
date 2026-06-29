import numpy as np
import pandas as pd

def generate(n=5000, seed=42):
    np.random.seed(seed)
    amount = np.random.gamma(2, 50, n)
    fraud_score = np.random.rand(n)
    evidence_strength = np.random.rand(n)

    treatment = np.random.choice([0,1,2], n)

    outcome = (
        0.4*fraud_score
        -0.25*evidence_strength
        +0.0004*amount
        + np.random.normal(0,0.05,n)
    )

    return pd.DataFrame({
        "amount": amount,
        "fraud_score": fraud_score,
        "evidence_strength": evidence_strength,
        "treatment": treatment,
        "outcome": outcome
    })
