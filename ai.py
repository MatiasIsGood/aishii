import os
import requests
import time
import chromadb

# --- config ---
DOCS_PATH = "/home/mate/VM/TERON AI/hamk/"  # folder with .md files
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "gemma4"
EMBED_MODEL = "nomic-embed-text-v2-moe"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MAX_RETRIES = 3
TIMEOUT = 30

# --- validation ---
def check_environment():
    if not os.path.exists(DOCS_PATH):
        raise FileNotFoundError(f"Docs path not found: {DOCS_PATH}")

    try:
        requests.get(OLLAMA_URL, timeout=5)
    except requests.exceptions.RequestException:
        raise ConnectionError("Ollama is not running or unreachable")


# --- helpers ---
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap

    return chunks


def safe_request(url, payload):
    for attempt in range(MAX_RETRIES):
        try:
            res = requests.post(url, json=payload, timeout=TIMEOUT)
            res.raise_for_status()
            return res.json()
        except requests.exceptions.RequestException as e:
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(f"Request failed: {e}")
            time.sleep(1)


def embed(text):
    if not text.strip():
        raise ValueError("Cannot embed empty text")

    data = safe_request(f"{OLLAMA_URL}/api/embeddings", {
        "model": EMBED_MODEL,
        "prompt": text
    })

    if "embedding" not in data:
        raise ValueError("Invalid embedding response")

    return data["embedding"]


def generate(prompt):
    if not prompt.strip():
        raise ValueError("Empty prompt")

    data = safe_request(f"{OLLAMA_URL}/api/generate", {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False
    })

    if "response" not in data:
        raise ValueError("Invalid generate response")

    return data["response"]


# --- DB ---
client = chromadb.Client()
collection = client.get_or_create_collection("docs")


# --- indexing ---
def index_docs():
    print("Indexing docs...")

    total_chunks = 0

    processedIndex = 0

    for root, _, files in os.walk(DOCS_PATH):
        for file in files:
            if not file.endswith(".md"):
                continue

            path = os.path.join(root, file)

            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
            except Exception as e:
                print(f"[WARN] Failed to read {file}: {e}")
                continue

            chunks = chunk_text(text)
            if not chunks:
                print(f"[WARN] No usable content in {file}")
                continue

            for i, chunk in enumerate(chunks):
                try:
                    emb = embed(chunk)
                    collection.add(
                        documents=[chunk],
                        embeddings=[emb],
                        ids=[f"{file}-{i}"]
                    )
                    total_chunks += 1
                except Exception as e:
                    print(f"[WARN] Skipping chunk {file}-{i}: {e}")
            print(processedIndex,  " Processed : ", file)
            processedIndex += 1
    if total_chunks == 0:
        raise RuntimeError("No documents were indexed")

    print(f"Done. Indexed {total_chunks} chunks.")


# --- query ---
def ask(question):
    if not question.strip():
        return "Please enter a valid question."

    try:
        q_emb = embed(question)
    except Exception as e:
        return f"[Error embedding question] {e}"

    try:
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=5
        )
    except Exception as e:
        return f"[Search error] {e}"

    docs = results.get("documents", [[]])[0]

    if not docs:
        return "No relevant documentation found."

    context = "\n\n".join(docs)

    print(docs)

    prompt = f"""
Olet hämeen ammattikorkeakoulun chatbot, vastaat vain koulututen materiaalin perusteella".

Context:
{context}

Question:
{question}
"""

    try:
        return generate(prompt)
    except Exception as e:
        return f"[LLM error] {e}"


# --- main ---
if __name__ == "__main__":
    try:
        check_environment()
    except Exception as e:
        print(f"Startup error: {e}")
        exit(1)

    try:
        if collection.count() == 0:
            index_docs()
    except Exception as e:
        print(f"Indexing failed: {e}")
        exit(1)

    print("Chatbot ready. Type 'exit' to quit.\n")

    while True:
        try:
            q = input("> ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if q.lower().strip() == "exit":
            break

        answer = ask(q)
        print("\n" + answer + "\n")
