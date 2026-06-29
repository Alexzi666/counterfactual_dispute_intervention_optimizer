import numpy as np

class RulePolicy:
    def predict(self, df):
        score = df["fraud_score"] - df["evidence_strength"]
        return (score > 0.15).astype(int)
