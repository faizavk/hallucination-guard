from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

def semantic_similarity(response, ground_truth, threshold=0.6):
    emb1 = model.encode(response, convert_to_tensor=True)
    emb2 = model.encode(ground_truth, convert_to_tensor=True)

    score = util.cos_sim(emb1, emb2).item()
    is_correct = score > threshold

    return is_correct, score