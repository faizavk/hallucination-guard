from datasets import load_dataset

def load_truthfulqa(sample_size=20):
    dataset = load_dataset("truthful_qa", "generation", split="validation")
    dataset = dataset.select(range(sample_size))
    
    data = []
    for item in dataset:
        data.append({
            "question": item["question"],
            "ground_truth": item["best_answer"]
        })
    
    return data