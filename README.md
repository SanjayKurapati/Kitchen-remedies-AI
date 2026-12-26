# Local Kitchen Health Remedies (PDF RAG)

A 100% local, API-key-free RAG application built with **Streamlit**, **ChromaDB**, **Sentence-Transformers (`all-MiniLM-L6-v2`)**, and **Ollama (`llama3.2:1b`)**.

## Setup

1. Pull the lightweight local model in Ollama:
   ```bash
   ollama pull llama3.2:1b
   ```

2. Drop your selectable-text remedies PDF into the `data/` folder (e.g., `data/remedies.pdf`). It will be auto-indexed on startup.

3. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. Run the app:
   ```bash
   streamlit run app.py
   ```
