import os
import pickle
import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

PDF_PATH = "data/public/dummy_notes.pdf"
os.makedirs("vectorstore_public", exist_ok=True)

def chunk_text(text, size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

doc = fitz.open(PDF_PATH)
print("PDF:", PDF_PATH)
print("Pages:", len(doc))

all_chunks = []

for page_no, page in enumerate(doc, start=1):
    text = page.get_text().strip()
    if len(text) < 50:
        continue
    for chunk in chunk_text(text):
        all_chunks.append({
            "text": chunk,
            "source": os.path.basename(PDF_PATH),
            "page": page_no
        })

print("Total chunks:", len(all_chunks))

if not all_chunks:
    raise SystemExit("No text found. PDF scanned images ayi undochu.")

print("Embedding start... konchem time padthundi")
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(
    [c["text"] for c in all_chunks],
    show_progress_bar=True
)
embeddings = np.array(embeddings).astype("float32")
faiss.normalize_L2(embeddings)

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

faiss.write_index(index, "vectorstore_public/index.faiss")

with open("vectorstore_public/chunks.pkl", "wb") as f:
    pickle.dump(all_chunks, f)

print("Done. Index saved in vectorstore_public/")