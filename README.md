# EduQuizzPro (VS Code)

RAG Tutor & Quiz generator with robust fallbacks:
- If FAISS is missing → NumPy cosine index
- If sentence-transformers missing → hashing embedder
- If Gradio missing → CLI notice

## Run
```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/app.py
