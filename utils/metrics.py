import pandas as pd

def compute_metrics(results):
    df = pd.DataFrame(results)

    accuracy = df["correct"].mean()
    hallucination_rate = 1 - accuracy

    correlation = df[["hallucination_score", "correct"]].corr().iloc[0,1]

    return {
        "accuracy": accuracy,
        "hallucination_rate": hallucination_rate,
        "correlation": correlation
    }