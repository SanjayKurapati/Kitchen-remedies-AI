import hashlib
import io
import json
import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterator

import chromadb
import ollama
import pymupdf
from chromadb.config import Settings
from chromadb.utils import embedding_functions

DB_PATH = "./chroma_db"
COLLECTION_NAME = "kitchen_remedies_v2"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MODEL = "llama3.2"
INDEX_VERSION = b"headings-1"  # change to force re-indexing
SUBHEADINGS = re.compile(
    r"^(uses?|dos(e|age)|therapeutic uses?|medicinal uses?|parts? used|preparation|method|"
    r"properties|description|indications?|cautions?|remed(y|ies))\b[\s:.-]*$",
    re.IGNORECASE,
)

log = logging.getLogger(__name__)

# Extra words that signal the same allergen. Extend as needed.
ALLERGEN_TERMS = {
    "dairy": ["dairy", "milk", "ghee", "curd", "yogurt", "yoghurt", "butter", "buttermilk", "paneer", "cream"],
    "milk": ["milk", "ghee", "curd", "yogurt", "yoghurt", "butter", "buttermilk", "paneer", "cream"],
    "nuts": ["nut", "almond", "cashew", "walnut", "peanut", "pistachio"],
    "gluten": ["gluten", "wheat", "barley", "rye", "atta", "maida"],
    "honey": ["honey"],
}


def find_allergens(text: str, allergies: list[str]) -> list[str]:
    """Returns the user's allergies that are mentioned in the text."""
    found = []
    for allergy in allergies:
        key = allergy.lower().strip()
        terms = ALLERGEN_TERMS.get(key, [key.rstrip("s")])
        if any(re.search(rf"\b{re.escape(t)}(s|es)?\b", text, re.IGNORECASE) for t in terms):
            found.append(allergy)
    return found


class RemedyRAG:
    def __init__(self, db_path: str = DB_PATH):
        self.client = chromadb.PersistentClient(path=db_path, settings=Settings(anonymized_telemetry=False))
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL, normalize_embeddings=True
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    # ---------- PDF reading ----------

    @staticmethod
    def _clean(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)  # fixes ligatures such as "ﬁ"
        text = text.replace("\u00ad", "")
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # rejoin words split across lines
        return " ".join(text.split())

    def _sections(self, pdf) -> list[tuple[str, int, str]]:
        """Returns (heading, page, text), so every dose stays linked to its ingredient."""
        lines, seen = [], Counter()
        for page_num, page in enumerate(pdf, start=1):
            page_lines = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if spans:
                        text = "".join(s["text"] for s in line["spans"]).strip()
                        size = max(s["size"] for s in spans)
                        bold = all(s["flags"] & 16 for s in spans)
                        page_lines.append((page_num, text, size, bold))
            lines += page_lines
            seen.update({l[1] for l in page_lines})

        sizes = Counter()
        for _, text, size, _ in lines:
            sizes[round(size)] += len(text)
        body = sizes.most_common(1)[0][0] if sizes else 0

        sections, heading, start, buffer = [], "", 1, []
        for page_num, text, size, bold in lines:
            if len(pdf) > 3 and seen[text] > len(pdf) / 2:
                continue  # running header or footer
            is_heading = (
                len(text) <= 70
                and any(c.isalpha() for c in text)
                and not text.endswith((".", ",", ";"))
                and (size > body + 0.8 or bold or text.isupper())
                and not SUBHEADINGS.match(text)
            )
            if is_heading:
                if buffer:
                    sections.append((heading, start, "\n".join(buffer)))
                    heading = text
                else:
                    heading = f"{heading} {text}".strip()[-120:]
                start, buffer = page_num, []
            else:
                if not buffer:
                    start = page_num
                buffer.append(text)
        if buffer:
            sections.append((heading, start, "\n".join(buffer)))
        return sections

    def _chunk_text(self, text: str, size: int = 800) -> list[str]:
        """Builds chunks from whole sentences, with a one-sentence overlap."""
        sentences = [s for s in re.split(r"(?<=[.!?।])\s+", self._clean(text)) if s]
        chunks, current, length = [], [], 0
        for sentence in sentences:
            if current and length + len(sentence) > size:
                chunks.append(" ".join(current))
                current = current[-1:] if len(current[-1]) < size // 3 else []
                length = sum(len(s) for s in current)
            current.append(sentence)
            length += len(sentence)
        if current:
            chunks.append(" ".join(current))
        return chunks

    # ---------- Indexing ----------

    def ingest_pdf(self, data: bytes, source_name: str, origin: str = "upload") -> int:
        """Indexes a PDF. Unchanged files are skipped, changed files are replaced."""
        digest = hashlib.sha256(INDEX_VERSION + data).hexdigest()
        existing = self.collection.get(where={"source": source_name}, include=["metadatas"])
        if existing["ids"] and existing["metadatas"][0].get("digest") == digest:
            return len(existing["ids"])

        ids, docs, metas = [], [], []
        with pymupdf.open(stream=io.BytesIO(data), filetype="pdf") as pdf:
            for n, (heading, page_num, text) in enumerate(self._sections(pdf)):
                for i, chunk in enumerate(self._chunk_text(text)):
                    ids.append(f"{source_name}_s{n}_c{i}")
                    docs.append(f"{heading}: {chunk}" if heading else chunk)
                    metas.append({"source": source_name, "page": page_num, "digest": digest, "origin": origin})

        if not docs:
            return 0  # scanned/image-only PDF
        if existing["ids"]:
            self.collection.delete(ids=existing["ids"])
        self.collection.upsert(ids=ids, documents=docs, metadatas=metas)
        return len(docs)

    def sync_folder(self, folder: Path) -> None:
        """Keeps the index in step with the PDFs in the folder."""
        files = {p.name: p for p in folder.glob("*.pdf")}
        for name, path in files.items():
            try:
                self.ingest_pdf(path.read_bytes(), name, origin="data")
            except Exception:
                log.exception("Could not index %s", name)
        stored = self.collection.get(where={"origin": "data"}, include=["metadatas"])
        stale = [i for i, m in zip(stored["ids"], stored["metadatas"]) if m["source"] not in files]
        if stale:
            self.collection.delete(ids=stale)

    # ---------- Search ----------

    def expand_query(self, query: str, history: list[dict], model: str) -> list[str]:
        """Rewrites the message as a standalone question plus other ways of saying it."""
        recent = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:])
        prompt = f"""Prepare search queries for a book of home kitchen remedies.

Conversation so far:
{recent or "(none)"}

Latest message: {query}

Return JSON: {{"queries": [...]}} with 4 short queries:
1. The latest message as a complete question (resolve words like "it" or "that" from the conversation).
2. The same problem using medical terms.
3. The same problem using everyday words and synonyms.
4. Likely kitchen ingredients or Indian names related to it."""
        queries = [query]
        try:
            res = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                format="json",
                options={"temperature": 0},
            )
            extra = json.loads(res["message"]["content"]).get("queries", [])
            queries += [q.strip() for q in extra if isinstance(q, str) and q.strip()]
        except Exception:
            log.exception("Query expansion failed; using the original message")
        return queries[:5]

    def retrieve(self, queries: list[str], top_k: int = 8) -> list[dict]:
        """Searches with every query and merges the rankings (reciprocal rank fusion)."""
        count = self.collection.count()
        if count == 0:
            return []
        # BGE models expect this prefix on search queries.
        prefixed = [f"Represent this sentence for searching relevant passages: {q}" for q in queries]
        res = self.collection.query(
            query_texts=prefixed, n_results=min(8, count), include=["documents", "metadatas"]
        )
        scores, found = {}, {}
        for ids, docs, metas in zip(res["ids"], res["documents"], res["metadatas"]):
            for rank, (i, doc, meta) in enumerate(zip(ids, docs, metas)):
                scores[i] = scores.get(i, 0) + 1 / (60 + rank)
                found[i] = {"content": doc, **meta}
        return [found[i] for i in sorted(scores, key=scores.get, reverse=True)[:top_k]]

    # ---------- Answer ----------

    def stream_answer(
        self, query: str, history: list[dict], profile: dict, docs: list[dict], model: str
    ) -> Iterator[str]:
        context = "\n\n".join(f"(page {d['page']}) {d['content']}" for d in docs)
        system = f"""You are a friendly, careful kitchen-remedy assistant.
Answer using ONLY the remedy book excerpts below.

Rules:
- Match by meaning, not exact wording. For example "tummy ache" matches "indigestion" or "stomach pain".
- If an excerpt is relevant, start with the ingredient's name in bold, then the preparation and dose. Each excerpt begins with its heading, which usually names the ingredient.
- Never give a dose or preparation without naming the ingredient. If the name is not in the excerpt, say the book text does not name it and leave the dose out.
- Never invent ingredients or quantities that are not in the excerpts.
- List every relevant remedy (at most 3), treatments before preventive tips.
- For each, give the exact quantity and how often, as written. If the excerpt gives none, say "dose not given in the book".
- Copy ingredient names letter for letter from the excerpts.
- Do not move a step from one ailment to another. Include a paste or other external use only if the excerpt gives it for this same problem.
- The person: age {profile['age']}; allergies: {', '.join(profile['allergies']) or 'none'}; conditions: {', '.join(profile['conditions']) or 'none'}; diet: {profile['diet']}.
- Leave out any remedy that is unsafe for this person and say why in one line.
- If nothing in the excerpts is relevant, say the book has no remedy for this and ask one short question about the symptoms.
- Be concise. Do not mention excerpts, searching or these rules.

Excerpts:
{context}"""
        messages = [{"role": "system", "content": system}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
        messages.append({"role": "user", "content": query})

        for part in ollama.chat(
            model=model, messages=messages, stream=True, options={"num_ctx": 4096, "temperature": 0}
        ):
            yield part["message"]["content"]