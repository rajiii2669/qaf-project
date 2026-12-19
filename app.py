import re
import time

import numpy as np
import ollama
import requests
from bs4 import BeautifulSoup
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from pypdf import PdfReader

# ---------------------- Settings ----------------------
CHAT_MODEL = "llama3.2"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
TOP_K = 3
KEEP = "30m"  # keep models loaded in memory between questions

app = Flask(__name__, static_folder="static")
DOC = {"chunks": [], "vectors": None}  # one document at a time (local app)


# ---------------------- Reading documents ----------------------
def is_url(text):
    return re.fullmatch(r"https?://\S+", text.strip()) is not None


def read_pdfs(files):
    text = ""
    for file in files:
        for page in PdfReader(file.stream).pages:
            text += (page.extract_text() or "") + "\n"
    return text


def read_url(url):
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)


# ---------------------- Chunks, embeddings, search ----------------------
def split_text(text):
    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = [text[i:i + CHUNK_SIZE].strip() for i in range(0, len(text), step)]
    return [c for c in chunks if c]


def embed(texts, prefix="search_document: "):
    vectors = []
    for i in range(0, len(texts), 64):
        batch = [prefix + t for t in texts[i:i + 64]]
        result = ollama.embed(model=EMBED_MODEL, input=batch, keep_alive=KEEP)
        vectors.extend(result["embeddings"])
    return np.array(vectors)


def find_relevant(question):
    q = embed([question], "search_query: ")[0]
    vectors = DOC["vectors"]
    scores = (vectors @ q) / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    return [DOC["chunks"][i] for i in np.argsort(scores)[::-1][:TOP_K]]


SMALL_TALK = re.compile(
    r"^\s*(hi+|hello+|hey+|hola|yo|good (morning|afternoon|evening)|thanks?( you)?|bye|"
    r"how are you|who are you|what can you do|help)\W*$",
    re.I,
)


def run_chat(messages, max_tokens):
    stream = ollama.chat(
        model=CHAT_MODEL,
        messages=messages,
        stream=True,
        keep_alive=KEEP,
        options={"num_ctx": 4096, "num_predict": max_tokens},
    )
    for part in stream:
        yield part["message"]["content"]


def small_talk_reply(message, has_doc):
    if has_doc:
        hint = "A document is loaded, so invite them to ask a question about it."
    else:
        hint = ("No document is loaded yet, so tell them to upload a PDF with the + button "
                "in the text box, or paste a link.")
    system = ("You are the friendly assistant of a private app where people chat with their own "
              "PDFs and web pages. Reply to the user in one or two short sentences. " + hint)
    return run_chat([{"role": "system", "content": system}, {"role": "user", "content": message}], 80)


def document_reply(question, context_chunks):
    context = "\n\n---\n\n".join(context_chunks)
    prompt = (
        "Answer the question using only the context below. The question may contain spelling "
        "mistakes, so work out what the user means. If the answer is not in the context, say "
        "you could not find it in the document.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )
    return run_chat([{"role": "user", "content": prompt}], 500)


# ---------------------- Web routes ----------------------
@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.post("/load")
def load():
    start = time.time()
    try:
        files = request.files.getlist("files")
        text = (request.form.get("text") or "").strip()
        if files:
            raw = read_pdfs(files)
        elif is_url(text):
            raw = read_url(text)
        else:
            raw = text
        if not raw.strip():
            return jsonify(error="No readable text found. A scanned PDF is an image and cannot be read yet."), 400
        chunks = split_text(raw)
        vectors = embed(chunks)
        ollama.generate(model=CHAT_MODEL, prompt="", keep_alive=KEEP)  # warm up the model
    except requests.RequestException as e:
        return jsonify(error=f"That link could not be opened: {e}"), 400
    except Exception as e:
        return jsonify(error=f"{e}. Is the Ollama app running, and did you run: ollama pull {EMBED_MODEL}"), 500
    DOC.update(chunks=chunks, vectors=vectors)
    return jsonify(sections=len(chunks), seconds=round(time.time() - start, 1))


@app.post("/ask")
def ask():
    question = (request.get_json().get("question") or "").strip()
    has_doc = bool(DOC["chunks"])

    def generate():
        try:
            if not has_doc or SMALL_TALK.match(question):
                yield from small_talk_reply(question, has_doc)
            else:
                yield from document_reply(question, find_relevant(question))
        except Exception as e:
            yield f"\nSomething went wrong: {e}"

    return Response(stream_with_context(generate()), mimetype="text/plain")


@app.post("/reset")
def reset():
    DOC.update(chunks=[], vectors=None)
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(port=5000, threaded=True)
