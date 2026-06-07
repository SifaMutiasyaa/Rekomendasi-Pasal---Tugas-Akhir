from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import re
import torch

from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

app = Flask(__name__)

df = pd.read_csv("dataset_kuhp.csv")

pasal_embeddings = np.load("dataset_kuhp.npy")

print("Dataset loaded:", df.shape)
print("Embedding shape:", pasal_embeddings.shape)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

MODEL_NAME = "archi-ai/Indo-LegalBERT"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print("IndoLegalBERT Loaded")

def get_embedding(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    embedding = outputs.last_hidden_state.mean(dim=1)

    return embedding.cpu().numpy()

tokenized_corpus = [text.split() for text in df["clean_text"]]
bm25 = BM25Okapi(tokenized_corpus)

def highlight_text(text, query):
    keywords = query.lower().split()
    for word in keywords:
        if len(word) > 3:
            pattern = re.compile(rf"\b({re.escape(word)})\b", re.IGNORECASE)
            text = pattern.sub(r'<mark>\1</mark>', text)  # hapus class Tailwind
    return text


def hybrid_search(query, alpha=0.5, top_k=5):

    query_clean = clean_text(query)

    query_emb = get_embedding(query_clean)
    semantic_scores = cosine_similarity(query_emb, pasal_embeddings)[0]

    tokenized_query = query_clean.split()
    lexical_scores = bm25.get_scores(tokenized_query)

    semantic_norm = (semantic_scores - semantic_scores.min()) / (semantic_scores.max() - semantic_scores.min() + 1e-9)
    lexical_norm = (lexical_scores - lexical_scores.min()) / (lexical_scores.max() - lexical_scores.min() + 1e-9)

    final_scores = alpha * semantic_norm + (1 - alpha) * lexical_norm

    top_indices = np.argsort(final_scores)[::-1][:top_k]

    results = df.iloc[top_indices][["Pasal", "Isi Pasal", "Jenis Kejahatan"]].copy().reset_index(drop=True)

    results["Score"] = (final_scores[top_indices] * 100).round(2)

    results.loc[:, "Isi Pasal"] = results["Isi Pasal"].apply(lambda x: highlight_text(x, query))

    return results.to_dict(orient="records")


@app.route("/", methods=["GET","POST"])
def index():

    results = None
    query = ""
    alpha = 0.5   

    if request.method == "POST":

        query = request.form["query"]

        alpha = float(request.form.get("alpha", 0.5))

        if query.strip() != "":
            results = hybrid_search(query, alpha=alpha)

    return render_template(
        "index.html",
        results=results,
        query=query,
        alpha=alpha
    )


if __name__ == "__main__":
    app.run(debug=True)