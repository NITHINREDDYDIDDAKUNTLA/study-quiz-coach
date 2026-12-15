import os, pickle, json, tempfile, faiss, numpy as np, streamlit as st, pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq

load_dotenv()
load_dotenv("../.env")
client = Groq(api_key=(os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")))

st.set_page_config(page_title="Study & Quiz Coach using RAG", layout="wide")
st.title("Study & Quiz Coach using RAG")
st.caption("Public Demo | dummy_notes.pdf 2 pages | Answers only from your PDF")

@st.cache_resource
def load_all():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index("vectorstore_public/index.faiss")
    chunks = pickle.load(open("vectorstore_public/chunks.pkl", "rb"))
    return model, index, chunks

model, index, chunks = load_all()
st.sidebar.success(f"Loaded {len(chunks)} chunks")

def retrieve(query, k=4):
    q = model.encode([query]).astype("float32")
    faiss.normalize_L2(q)
    scores, ids = index.search(q, k)
    return [(chunks[i], float(scores[0][j])) for j, i in enumerate(ids[0]) if i != -1]

def make_context(results):
    ctx, sources = "", []
    for c, s in results:
        ctx += f"\n[{c['source']} Page {c['page']}]\n{c['text']}\n"
        sources.append(f"{c['source']} - Page {c['page']}")
    return ctx, sorted(set(sources))

def ask_llm(prompt):
    r = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return r.choices[0].message.content

tab1, tab2, tab3 = st.tabs(["Study Q&A", "Quiz Coach", "Performance"])

with tab1:
    q = st.text_input("Ask from your GenAI notes")
    mode = st.selectbox("Style", ["Normal", "Simple", "Telugu Mix"])
    if st.button("Get Answer") and q:
        results = retrieve(q)
        if not results or results[0][1] < 0.25:
            st.warning("This topic is not found in your PDF. Try a covered topic.")
        else:
            ctx, sources = make_context(results)
            ans = ask_llm(f"Answer only from context. If not in context, say not found. Style: {mode}. Give clear points.\nContext:{ctx}\nQuestion:{q}")
            st.write(ans)
            st.info("Sources: " + " | ".join(sources))

with tab2:
    topic = st.text_input("Quiz topic", value="RAG")
    if "quiz" not in st.session_state:
        st.session_state.quiz = []
        st.session_state.current = None
        st.session_state.audio_text = ""

    if st.button("Generate Quiz Question"):
        ctx, sources = make_context(retrieve(topic, k=5))
        raw = ask_llm(f'From context, create ONE short-answer question on {topic}. Return only JSON: {{"question":"..."}}\nContext:{ctx}')
        try:
            data = json.loads(raw[raw.find("{"):raw.rfind("}")+1])
        except:
            data = {"question": raw}
        data.update({"sources": sources, "context": ctx, "topic": topic})
        st.session_state.current = data
        st.session_state.audio_text = ""

    cur = st.session_state.current
    if cur:
        st.subheader(cur["question"])
        st.caption("Revise: " + " | ".join(cur["sources"]))
        text_ans = st.text_area("Answer by typing")
        audio = st.audio_input("Or answer by audio")

        if audio and st.button("Convert Audio to Text"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                f.write(audio.getvalue())
                path = f.name
            with open(path, "rb") as af:
                tr = client.audio.transcriptions.create(model="whisper-large-v3-turbo", file=af)
            st.session_state.audio_text = tr.text

        final_ans = st.session_state.audio_text or text_ans
        if st.session_state.audio_text:
            st.success("Audio answer: " + final_ans)

        if st.button("Evaluate My Answer") and final_ans:
            raw = ask_llm(f'''Evaluate only using context. Return only JSON:
{{"score":0,"correct":"...","missing":"...","ideal_answer":"..."}}
Score out of 10. Ignore basic English mistakes.
Context:{cur['context']}
Question:{cur['question']}
Student:{final_ans}''')
            try:
                ev = json.loads(raw[raw.find("{"):raw.rfind("}")+1])
            except:
                ev = {"score": 0, "correct": raw, "missing": "", "ideal_answer": ""}
            ev.update({"topic": cur["topic"], "question": cur["question"]})
            st.session_state.quiz.append(ev)
            st.metric("Score", f"{ev['score']}/10")
            st.write("**Correct:**", ev["correct"])
            st.write("**Missing:**", ev["missing"])
            st.write("**Ideal Answer:**", ev["ideal_answer"])
            st.info("Revise: " + " | ".join(cur["sources"]))

with tab3:
    quiz = st.session_state.get("quiz", [])
    if not quiz:
        st.info("Complete quiz questions first.")
    else:
        df = pd.DataFrame(quiz)
        st.metric("Average Score", f"{df['score'].mean():.1f}/10")
        st.metric("Attempted", len(df))
        st.bar_chart(df.groupby("topic")["score"].mean())
        st.dataframe(df[["topic", "question", "score", "missing"]])
        weak = df[df["score"] < 6]
        if not weak.empty:
            st.warning("Weak: " + ", ".join(sorted(set(weak["topic"]))))
        else:
            st.success("No weak topic below 6.")
