# (short note) this is your app's brain 🧠
# it shows a web page, makes quizzes, and can teach you with RAG.

import sys, subprocess, os, re, json, uuid
from typing import List, Tuple, Dict

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

def _pip_install(pkg: str) -> bool:
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg])
        return True
    except Exception:
        return False

for pkg in ['requests>=2.32.3','beautifulsoup4>=4.12.3','pypdf>=5.0.1','tiktoken>=0.7.0','numpy>=1.26.0']:
    try:
        __import__(pkg.split('>=')[0])
    except Exception:
        _pip_install(pkg)

try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except Exception:
    _pip_install('faiss-cpu>=1.8.0')
    try:
        import faiss  # type: ignore
        FAISS_AVAILABLE = True
    except Exception:
        FAISS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    ST_AVAILABLE = True
except Exception:
    _pip_install('sentence-transformers>=3.1.1')
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        ST_AVAILABLE = True
    except Exception:
        ST_AVAILABLE = False

try:
    import gradio as gr  # type: ignore
    GRADIO_AVAILABLE = True
except Exception:
    _pip_install('gradio>=4.44.0')
    try:
        import gradio as gr  # type: ignore
        GRADIO_AVAILABLE = True
    except Exception:
        GRADIO_AVAILABLE = False

import requests
from bs4 import BeautifulSoup
import numpy as np
from pypdf import PdfReader

DEFAULT_MODEL = 'meta-llama/llama-3.1-8b-instruct'
ALT_MODEL = 'mistralai/mixtral-8x7b-instruct'
OPENROUTER_URL = 'https://openrouter.ai/api/v1/chat/completions'

_embedder = None
_vector_index = None
_chunks: List[Dict] = []
_id_to_chunk: Dict[str, Dict] = {}

class _FallbackEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = int(dim)
    def _vec_for_text(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype='float32')
        for tok in re.findall(r"\w+", (text or '').lower()):
            h = 2166136261
            for ch in tok:
                h ^= ord(ch); h = (h * 16777619) & 0xFFFFFFFF
            v[h % self.dim] += 1.0
        n = float(np.linalg.norm(v) + 1e-12)
        return v / n
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        if isinstance(texts, str): texts = [texts]
        return np.stack([self._vec_for_text(t) for t in texts], axis=0)

class _FaissIndex:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)
        self.vecs = None
    def add(self, vectors: np.ndarray):
        v = vectors.astype('float32')
        self.index.add(v); self.vecs = v
    def search(self, q: np.ndarray, k: int):
        q = q.astype('float32')
        D, I = self.index.search(q[None, :], k)
        return I[0].tolist(), D[0].tolist()

class _NumpyIndex:
    def __init__(self): self.vecs=None
    def add(self, vectors: np.ndarray):
        v = vectors.astype('float32')
        self.vecs = v / (np.linalg.norm(v, axis=1, keepdims=True)+1e-12)
    def search(self, q: np.ndarray, k: int):
        q = q.astype('float32'); q = q/(np.linalg.norm(q)+1e-12)
        sims = (self.vecs @ q)
        k = int(max(1, min(k, sims.shape[0])))
        idx = np.argpartition(-sims, kth=min(k-1, sims.shape[0]-1))[:k]
        idx = idx[np.argsort(-sims[idx])]
        return idx.tolist(), sims[idx].tolist()

def set_openrouter_key(key: str):
    if key: os.environ['OPENROUTER_API_KEY'] = key.strip()
    return bool(os.environ.get('OPENROUTER_API_KEY'))

def call_llm(messages, model=DEFAULT_MODEL, max_tokens=1000, temperature=0.2):
    api_key = os.environ.get('OPENROUTER_API_KEY')
    if not api_key: raise RuntimeError("Missing OPENROUTER_API_KEY.")
    headers = {'Authorization': f'Bearer {api_key}','Content-Type':'application/json',
               'HTTP-Referer':'http://localhost/','X-Title':'EduQuizzPro VSCode'}
    payload = {'model': model,'messages': messages,'max_tokens': max_tokens,'temperature': temperature}
    r = requests.post('https://openrouter.ai/api/v1/chat/completions', headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()['choices'][0]['message']['content']

def clean_text(x: str)->str: return re.sub(r'\s+',' ',x or '').strip()

def fetch_url_text(url: str, max_chars: int = 20000) -> str:
    try:
        resp = requests.get(url, timeout=30, headers={'User-Agent':'Mozilla/5.0'})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text,'html.parser')
        for t in soup(['script','style','nav','header','footer']): t.decompose()
        return clean_text(soup.get_text(" "))[:max_chars]
    except Exception as e:
        return f"[ERROR fetching URL: {e}]"

def read_pdf_text(path: str, max_chars: int = 200000)->str:
    try:
        reader = PdfReader(path)
        pages = [clean_text(p.extract_text() or '') for p in reader.pages]
        return (' '.join(pages))[:max_chars]
    except Exception as e:
        return f"[ERROR reading PDF: {e}]"

def chunk_text(text: str, chunk_size:int=800, overlap:int=150)->List[str]:
    words = text.split(); chunks=[]; i=0
    while i < len(words):
        chunk = ' '.join(words[i:i+chunk_size])
        if len(chunk)>50: chunks.append(chunk)
        i += max(1, chunk_size - overlap)
    return chunks

def ensure_embedder():
    global _embedder
    if _embedder is not None: return _embedder
    force_fb = os.environ.get('EDUQUIZZPRO_FORCE_EMBED_FALLBACK','0')=='1'
    if ST_AVAILABLE and not force_fb:
        try:
            _embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); return _embedder
        except Exception: pass
    _embedder = _FallbackEmbedder(dim=384); return _embedder

def _build_index(vectors: np.ndarray):
    global _vector_index
    if os.environ.get('EDUQUIZZPRO_FORCE_FALLBACK','0')=='1':
        idx = _NumpyIndex(); idx.add(vectors); _vector_index = idx; return
    if FAISS_AVAILABLE:
        idx = _FaissIndex(vectors.shape[1]); idx.add(vectors); _vector_index = idx
    else:
        idx = _NumpyIndex(); idx.add(vectors); _vector_index = idx

def build_vector_index(items: List[Dict]):
    global _chunks, _id_to_chunk
    _chunks = items; _id_to_chunk = {c['id']: c for c in items}
    emb = ensure_embedder()
    vectors = emb.encode([c['text'] for c in items])
    _build_index(vectors)

def search(query: str, k: int = 5)->List[Dict]:
    if _vector_index is None or not _chunks: return []
    emb = ensure_embedder()
    qv = emb.encode([query])[0]
    idxs, _ = _vector_index.search(qv, k)
    return [_chunks[i] for i in idxs if i != -1]

def ingest_sources(urls: str, pdf_files: list, notes: str):
    items: List[Dict] = []
    for url in [u.strip() for u in (urls or '').splitlines() if u.strip()]:
        text = fetch_url_text(url)
        if not text.startswith('[ERROR'):
            for i,c in enumerate(chunk_text(text)):
                items.append({'id':str(uuid.uuid4()),'text':c,'source':url,'meta':{'type':'url','chunk':i}})
    for path in (pdf_files or []):
        text = read_pdf_text(path if isinstance(path,str) else str(path))
        if not text.startswith('[ERROR'):
            for i,c in enumerate(chunk_text(text)):
                items.append({'id':str(uuid.uuid4()),'text':c,'source':os.path.basename(str(path)),'meta':{'type':'pdf','chunk':i}})
    if notes and len(clean_text(notes))>30:
        for i,c in enumerate(chunk_text(notes)):
            items.append({'id':str(uuid.uuid4()),'text':c,'source':'user_notes','meta':{'type':'notes','chunk':i}})
    if not items:
        return False, "No valid content ingested. Provide a URL, PDF, or big note.", 0
    build_vector_index(items)
    return True, f"Ingested {len(items)} chunks.", len(items)

QUIZ_SYS = ("You are QuizGenie. Create exactly 5 MCQs (A–D). "
            "Each has 'question', 'choices'(4), 'answer'(A-D), 'explanation'. "
            "Return JSON with key 'quiz' list of 5.")
QUIZ_USER_TMPL = "Source excerpt:\n{text}\n\nMake concept-focused questions."

def generate_quiz_from_text(text: str, model: str):
    content = call_llm([{"role":"system","content":QUIZ_SYS},
                        {"role":"user","content":QUIZ_USER_TMPL.format(text=text[:3000])}],
                       model=model, max_tokens=1200, temperature=0.4)
    try:
        m = re.search(r"\{[\s\S]*\}$", content.strip())
        if m: content = m.group(0)
        data = json.loads(content)
        assert 'quiz' in data and len(data['quiz'])==5
        for q in data['quiz']: q['answer']=q.get('answer','').strip().upper()
        return True, data
    except Exception as e:
        return False, {"error": f"Quiz parsing failed: {e}", "raw": content[:800]}

def quiz_closed_book_ai_answers(quiz, model:str):
    qtext=[]
    for i,q in enumerate(quiz):
        opts='\n'.join([f"{chr(65+j)}. {q['choices'][j]}" for j in range(4)])
        qtext.append(f"Q{i+1}. {q['question']}\n{opts}")
    user = "Answer the 5 MCQs. Reply with JSON {\"answers\":[...letters...]}\n\n" + "\n\n".join(qtext)
    content = call_llm([{"role":"system","content":"Closed-book. No external info."},
                        {"role":"user","content":user}],
                       model=model, max_tokens=200, temperature=0.0)
    try:
        m=re.search(r"\{[\s\S]*\}$", content.strip())
        if m: content=m.group(0)
        data=json.loads(content)
        return data.get('answers',[])
    except Exception:
        return re.findall(r"[A-D]", content.upper())[:5]

APP_DESC = "<h2>EduQuizzPro</h2><p>Make quizzes and lessons.</p>"

def build_ui():
    with gr.Blocks(theme=gr.themes.Soft(), title="EduQuizzPro") as demo:
        gr.Markdown(APP_DESC)

        with gr.Accordion("Settings", open=False):
            api_in = gr.Textbox(label="OpenRouter API Key", type="password")
            model_dd = gr.Dropdown(choices=[DEFAULT_MODEL, ALT_MODEL], value=DEFAULT_MODEL, label="LLM Model")
            set_btn = gr.Button("Save API Key")
            set_stat = gr.Markdown("Enter your key and click Save.")
            def _save_key(k): return "✅ Key saved." if set_openrouter_key(k) else "❌ Missing key."
            set_btn.click(_save_key, inputs=api_in, outputs=set_stat)

        with gr.Tabs():
            with gr.TabItem("QuizGenie"):
                url_in = gr.Textbox(label="Web URL")
                fetch_btn = gr.Button("Fetch & Preview Text")
                preview = gr.Textbox(label="Preview", lines=6)
                gen_btn = gr.Button("Generate 5 MCQs")
                quiz_state = gr.State({})
                q1=q2=q3=q4=q5=None
                with gr.Row():
                    q1=gr.Radio(label="Q1", choices=["A","B","C","D"])
                    q2=gr.Radio(label="Q2", choices=["A","B","C","D"])
                    q3=gr.Radio(label="Q3", choices=["A","B","C","D"])
                    q4=gr.Radio(label="Q4", choices=["A","B","C","D"])
                    q5=gr.Radio(label="Q5", choices=["A","B","C","D"])
                questions_md = gr.Markdown("(Questions appear here)")
                grade_btn = gr.Button("Grade My Answers")
                autopilot_btn = gr.Button("Let the AI Play")
                results_md = gr.Markdown()

                def _fetch(url): return fetch_url_text(url)[:1500]
                fetch_btn.click(_fetch, inputs=url_in, outputs=preview)

                def _gen(url, model):
                    text = fetch_url_text(url)
                    ok, data = generate_quiz_from_text(text, model)
                    if not ok: return "Quiz generation failed.", {}, "", "", "", "", ""
                    quiz = data['quiz']
                    md=[]
                    for i,q in enumerate(quiz):
                        opts = '\n'.join([f"{chr(65+j)}. {q['choices'][j]}" for j in range(4)])
                        md.append(f"**Q{i+1}. {q['question']}**\n{opts}")
                    return '\n\n'.join(md), data, "", "", "", "", ""
                gen_btn.click(_gen, inputs=[url_in, model_dd], outputs=[questions_md, quiz_state, q1, q2, q3, q4, q5])

                def _grade(state, a1,a2,a3,a4,a5):
                    if not state or 'quiz' not in state: return "No quiz yet."
                    answers=[a1,a2,a3,a4,a5]; quiz=state['quiz']; score=0; lines=[]
                    for i,q in enumerate(quiz):
                        correct=q['answer']; user=(answers[i] or "?").upper(); ok=(user==correct)
                        if ok: score+=1
                        lines.append(f"Q{i+1}: You {user} | Correct {correct} — {'✅' if ok else '❌'}\nExplanation: {q['explanation']}")
                    return f"**Score: {score}/5**\n\n" + '\n\n'.join(lines)
                grade_btn.click(_grade, inputs=[quiz_state, q1,q2,q3,q4,q5], outputs=results_md)

                def _auto(state, model):
                    if not state or 'quiz' not in state: return "No quiz yet."
                    quiz=state['quiz']; ai=quiz_closed_book_ai_answers(quiz, model); score=0; lines=[]
                    for i,q in enumerate(quiz):
                        a = (ai[i] if i<len(ai) else '?').upper()
                        ok=(a==q['answer']); 
                        if ok: score+=1
                        lines.append(f"Q{i+1}: AI {a} | Correct {q['answer']} — {'✅' if ok else '❌'}")
                    return f"**AI Score: {score}/5**\n\n" + '\n'.join(lines)
                autopilot_btn.click(_auto, inputs=[quiz_state, model_dd], outputs=results_md)

            with gr.TabItem("TeachMe (Tutor)"):
                with gr.Accordion("Ingest Sources (for RAG)", open=True):
                    urls_in = gr.Textbox(label="One URL per line", lines=3)
                    pdf_in = gr.File(label="Upload PDFs", file_count="multiple", file_types=[".pdf"], type="filepath")
                    notes_in = gr.Textbox(label="Add notes (optional)", lines=4)
                    ingest_btn = gr.Button("Build Knowledge Base")
                    ingest_stat = gr.Markdown("No sources yet.")
                    def _ingest(urls, pdfs, notes):
                        ok, msg, _ = ingest_sources(urls, pdfs, notes)
                        return msg
                    ingest_btn.click(_ingest, inputs=[urls_in, pdf_in, notes_in], outputs=ingest_stat)

                topic = gr.Textbox(label="Topic/Subject", value="Linear Regression basics")
                level = gr.Dropdown(label="Level", choices=["Beginner","Intermediate","Advanced"], value="Beginner")
                pace = gr.Dropdown(label="Pace", choices=["Slow","Medium","Fast"], value="Medium")
                goals = gr.Textbox(label="Goals", value="Explain and implement from scratch")
                strengths = gr.Textbox(label="Strengths", value="Good with algebra")
                weaknesses = gr.Textbox(label="Weaknesses", value="Struggle with stats notation")
                mode = gr.Radio(label="Mode", choices=["Baseline","RAG"], value="Baseline")
                k_refs = gr.Slider(label="# citations (RAG)", minimum=3, maximum=8, step=1, value=4)
                tutor_btn = gr.Button("Generate Lesson")
                tutor_out = gr.Markdown()

                def tutor_go(mode, topic, level, pace, goals, strengths, weaknesses, k_refs, model):
                    if mode=='Baseline':
                        return call_llm(
                            [{"role":"system","content":"You are TeachMe, a concise tutor. Make a 60–90 min plan, a short lesson, 3 practice items, and 3 self-check tips."},
                             {"role":"user","content":f"Topic:{topic}\nLevel:{level}\nPace:{pace}\nGoals:{goals}\nStrengths:{strengths}\nWeaknesses:{weaknesses}"}],
                            model=model, max_tokens=1000, temperature=0.3
                        )
                    hits = search(f"{topic} {goals} {strengths} {weaknesses}", k=max(3,int(k_refs)))
                    if not hits: return "No RAG sources. Ingest URLs/PDFs/notes first."
                    ctx = '\n\n'.join([f"[{i+1}] {h['text']}" for i,h in enumerate(hits[:int(k_refs)])])
                    refs = '\n'.join([f"[{i+1}] {h['source']}" for i,h in enumerate(hits[:int(k_refs)])])
                    ans = call_llm(
                        [{"role":"system","content":"You are TeachMe with RAG. ONLY use the context; cite [1], [2], ..."},
                         {"role":"user","content":f"Topic:{topic}\nLevel:{level}\nPace:{pace}\nGoals:{goals}\nStrengths:{strengths}\nWeaknesses:{weaknesses}\n\nContext:\n{ctx}"}],
                        model=model, max_tokens=1100, temperature=0.2
                    )
                    return ans + "\n\nReferences:\n" + refs

                tutor_btn.click(tutor_go, inputs=[mode, topic, level, pace, goals, strengths, weaknesses, k_refs], outputs=tutor_out)

        gr.Markdown("<sub>Built with ❤️ using Gradio, OpenRouter, FAISS/NumPy, and Sentence-Transformers (fallbacks included).</sub>")
    return demo

def _console_help():
    print("\nGradio not installed. Install with: pip install gradio\nThen: python src/app.py\n")

if __name__ == '__main__':
    if 'gr' in globals() and GRADIO_AVAILABLE:
        app = build_ui()
        app.queue(max_size=40).launch(inbrowser=True, share=False)
    else:
        _console_help()
