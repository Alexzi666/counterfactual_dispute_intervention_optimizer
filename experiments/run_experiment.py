from src.data.data_generator import generate
from src.models.baseline import RulePolicy
from src.policy.optimizer import choose_action
from src.evaluation.metrics import policy_value

df = generate()

baseline = RulePolicy()
baseline_actions = baseline.predict(df)

uplift_score = df["fraud_score"] - df["evidence_strength"]
ml_actions = choose_action(uplift_score)

print("Baseline value:", policy_value(df, baseline_actions))
print("ML policy value:", policy_value(df, ml_actions))
