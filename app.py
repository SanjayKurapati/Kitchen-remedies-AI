import logging
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st

from rag_engine import DEFAULT_MODEL, RemedyRAG, find_allergens

DATA_DIR = Path("data")
RED_FLAGS = re.compile(
    r"chest pain|can'?t breathe|difficulty breathing|shortness of breath|unconscious|faint(ed|ing)?\b|"
    r"seizure|(vomiting|coughing|passing) blood|blood in|stiff neck|severe pain",
    re.IGNORECASE,
)

st.set_page_config(page_title="Kitchen Remedies", page_icon="🌿", layout="centered")
st.markdown(
    """<style>
    [data-testid="stStatusWidget"], [data-testid="stToolbarActions"], [data-testid="stMainMenu"],
    [data-testid="stAppDeployButton"], .stAppDeployButton, [data-testid="stDecoration"],
    #MainMenu, footer {display: none !important;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_rag() -> RemedyRAG:
    return RemedyRAG()


@st.cache_resource(show_spinner=False)
def sync_data(manifest: tuple) -> None:
    """Runs only when the files in data/ change."""
    get_rag().sync_folder(DATA_DIR)


DATA_DIR.mkdir(exist_ok=True)
rag = get_rag()
sync_data(tuple((p.name, p.stat().st_mtime) for p in sorted(DATA_DIR.glob("*.pdf"))))
st.session_state.setdefault("messages", [])

with st.sidebar:
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.subheader("Health profile")
    age = st.number_input("Age", min_value=1, max_value=120, value=28)
    allergies = st.text_input("Allergies", placeholder="dairy, honey")
    conditions = st.text_input("Conditions", placeholder="diabetes, asthma")
    diet = st.selectbox("Diet", ["None", "Vegetarian", "Vegan", "Gluten-Free"])

    with st.expander("Add a PDF"):
        upload = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed")
        if upload and st.button("Add"):
            try:
                if rag.ingest_pdf(upload.getvalue(), upload.name):
                    st.success("Added.")
                else:
                    st.warning("No text found. This looks like a scanned PDF.")
            except Exception:
                logging.exception("Upload failed")
                st.error("Could not read this PDF.")

profile = {
    "age": age,
    "allergies": [x.strip() for x in allergies.split(",") if x.strip()],
    "conditions": [x.strip() for x in conditions.split(",") if x.strip()],
    "diet": diet,
}

st.title("🌿 Kitchen Remedies")
if not st.session_state.messages:
    st.caption("Describe your symptoms, then ask follow-up questions.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if query := st.chat_input("e.g. I have a sore throat"):
    history = list(st.session_state.messages)
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        if RED_FLAGS.search(query):
            st.error("These symptoms can be serious. Please see a doctor or call 108/112 now.")
        box = st.empty()
        box.markdown("…")
        answer = ""
        try:
            queries = rag.expand_query(query, history, DEFAULT_MODEL)
            docs = rag.retrieve(queries)
            if not docs:
                answer = "No remedy book is loaded yet. Add a PDF from the sidebar."
            else:
                for token in rag.stream_answer(query, history, profile, docs, DEFAULT_MODEL):
                    answer += token
                    box.markdown(answer)
                flagged = find_allergens(answer, profile["allergies"])
                if flagged:
                    answer += f"\n\n⚠️ This reply mentions something related to your allergy ({', '.join(flagged)}). Check ingredients before using."
        except Exception:
            logging.exception("Chat failed")
            answer = "Sorry, I couldn't answer. Please check that Ollama is running and try again."
        box.markdown(answer)

    st.session_state.messages += [
        {"role": "user", "content": query},
        {"role": "assistant", "content": answer},
    ]