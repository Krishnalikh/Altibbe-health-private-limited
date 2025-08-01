from transformers import BertTokenizer, BertModel
import torch
from sklearn.metrics.pairwise import cosine_similarity

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

def calculate_transparency_score(description: str):
    # Compare with a transparent example
    reference = "This is a clear, detailed product description mentioning all features and specifications."

    def get_embedding(text):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
        return outputs.last_hidden_state.mean(dim=1)

    ref_emb = get_embedding(reference)
    desc_emb = get_embedding(description)

    score = cosine_similarity(ref_emb, desc_emb)[0][0]
    return round(float(score) * 100, 2)
