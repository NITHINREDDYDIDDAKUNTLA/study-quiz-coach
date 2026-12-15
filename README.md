# Study Quiz Coach - RAG PDF Q&A

Ask questions from PDF notes and get answers with page citations.

## How it works
1. PDF text is extracted with PyMuPDF (index.py)
2. Text is split into chunks and embedded with all-MiniLM-L6-v2
3. Embeddings are stored in a FAISS index
4. app.py retrieves the nearest chunks for a question
5. Groq LLM answers using only the retrieved context, with sources

## Public demo vs full version
This repo contains a 2-page dummy PDF (photosynthesis, gravity) for demo.
The full local version runs on 323 pages of institute notes, which are
not published here due to copyright. The code and architecture are the same.

## Run locally
pip install -r requirements.txt
python index.py
streamlit run app.py

Set GROQ_API_KEY in a .env file locally, or in Streamlit Secrets on cloud.
