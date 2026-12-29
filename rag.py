
import os
import uuid
import requests
import chromadb

from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
)

CHROMA_DB_PATH = os.getenv(
    "CHROMA_DB_PATH",
    "database/chroma_db"
)

CHROMA_COLLECTION = os.getenv(
    "CHROMA_COLLECTION",
    "verified_ai_documents_local"
)

TIMEOUT = 30
MIN_DOCUMENT_SIMILARITY = float(os.getenv("MIN_DOCUMENT_SIMILARITY", "0.30"))

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

DB_PATH = BASE_DIR / CHROMA_DB_PATH
DB_PATH.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD LOCAL EMBEDDING MODEL
# ============================================================

print("Loading local embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    local_files_only=True
)

print("Local embedding model loaded.")


# ============================================================
# 3. CHROMADB INITIALIZATION
# ============================================================

chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_client.get_or_create_collection(
    name=CHROMA_COLLECTION,
    metadata={"hnsw:space": "cosine"}
)


# ============================================================
# 4. CREATE EMBEDDINGS
# ============================================================

def create_embedding(text):

    embedding = embedding_model.encode(
        text,
        convert_to_numpy=True
    )

    return embedding.tolist()


# ============================================================
# 5. EXTRACT PDF AND TXT CONTENT
# ============================================================

def extract_text(file_path):

    file_path = Path(file_path)

    extension = file_path.suffix.lower()

    if extension == ".txt":

        return file_path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

    elif extension == ".pdf":

        reader = PdfReader(str(file_path))

        pages = []

        for page in reader.pages:

            page_text = page.extract_text() or ""

            if page_text.strip():
                pages.append(page_text)

        return "\n".join(pages)

    else:

        raise ValueError(
            "Only PDF and TXT files are supported."
        )


# ============================================================
# 6. SPLIT TEXT INTO CHUNKS
# ============================================================

def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    text = " ".join(text.split())

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# ============================================================
# 7. INGEST UPLOADED DOCUMENT
# ============================================================

def ingest_document(
    file_path,
    original_filename=None,
    document_id=None
):

    file_path = Path(file_path)

    if not file_path.exists():

        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    filename = original_filename or file_path.name

    document_id = str(
        document_id or uuid.uuid4()
    )

    text = extract_text(file_path)

    if not text.strip():

        raise ValueError(
            "No readable text found. "
            "Scanned PDFs require OCR."
        )

    chunks = split_text(text)

    if not chunks:

        raise ValueError(
            "No text chunks were created."
        )

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for index, chunk in enumerate(chunks):

        chunk_id = f"{document_id}_{index}"

        ids.append(chunk_id)

        documents.append(chunk)

        metadatas.append({
            "document_id": document_id,
            "filename": str(filename),
            "chunk_index": index,
            "source_type": "uploaded_document"
        })

        embeddings.append(
            create_embedding(chunk)
        )

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print(
        f"[DOCUMENT INGESTED] {filename}: "
        f"{len(chunks)} chunks"
    )

    return {
        "document_id": document_id,
        "filename": str(filename),
        "chunks": len(chunks),
        "status": "success"
    }


# ============================================================
# 8. RETRIEVE UPLOADED DOCUMENTS
# ============================================================

def retrieve_documents(query, document_ids=None, top_k=8):
    """Retrieve relevant uploaded-document chunks without deleting stored data."""
    total = collection.count()
    if total == 0:
        print("[DOCUMENT RETRIEVAL] No stored document chunks.")
        return []

    search_arguments = {
        "query_embeddings": [create_embedding(query)],
        "n_results": min(top_k, total),
        "include": ["documents", "metadatas", "distances"]
    }
    if document_ids:
        search_arguments["where"] = {
            "document_id": {"$in": [str(item) for item in document_ids]}
        }

    try:
        results = collection.query(**search_arguments)
    except Exception as error:
        print("[DOCUMENT RETRIEVAL ERROR]", str(error))
        return []

    output = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for index, content in enumerate(documents):
        if not content:
            continue
        metadata = metadatas[index] or {}
        distance = distances[index] if index < len(distances) else None
        score = None if distance is None else max(0.0, min(1.0, 1.0 - float(distance)))
        if score is not None and score < MIN_DOCUMENT_SIMILARITY:
            continue
        output.append({
            "source": metadata.get("filename", "Uploaded document"),
            "source_type": "document",
            "content": content,
            "document_id": metadata.get("document_id"),
            "chunk_index": metadata.get("chunk_index"),
            "score": score
        })

    output.sort(key=lambda item: item["score"] if item["score"] is not None else 0, reverse=True)
    print(f"[DOCUMENT RETRIEVAL] Relevant chunks: {len(output)} "
          f"(minimum similarity: {MIN_DOCUMENT_SIMILARITY:.2f})")
    return output


# ============================================================
# 9. TAVILY INTERNET SEARCH
# ============================================================

def is_freshness_query(query):
    terms = (
        "latest", "current", "currently", "today", "now", "recent",
        "recently", "this week", "this month", "this year",
        "new update", "breaking", "newest", "upcoming"
    )
    q = query.lower()
    return any(term in q for term in terms)


def search_tavily(query, max_results=5):
    if not TAVILY_API_KEY:
        print("[TAVILY ERROR] API key missing from .env")
        return []

    payload = {
        "query": query,
        "search_depth": "advanced",
        "max_results": max_results,
        "include_answer": False,
        "include_raw_content": False
    }
    # Apply a date range only for questions that explicitly request freshness.
    if is_freshness_query(query):
        payload["time_range"] = os.getenv("TAVILY_TIME_RANGE", "month")
        print("[TAVILY] Freshness filter:", payload["time_range"])

    try:
        response = requests.post(
            "https://api.tavily.com/search",
            headers={
                "Authorization": f"Bearer {TAVILY_API_KEY}",
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=TIMEOUT
        )
        if not response.ok:
            print("[TAVILY ERROR]", response.status_code)
            print("[TAVILY DETAILS]", response.text[:1000])
            return []

        data = response.json()
        results = data.get("results", [])
        print("[TAVILY SUCCESS] Search completed!")
        print("[TAVILY RESULTS]", len(results))

        output = []
        for item in results:
            url = item.get("url")
            content = item.get("content") or item.get("snippet") or ""
            if url and content.strip():
                output.append({
                    "source": item.get("title") or url,
                    "source_type": "internet",
                    "content": content,
                    "url": url,
                    "score": item.get("score"),
                    "published_date": item.get("published_date")
                })
        output.sort(
            key=lambda item: item["score"] if isinstance(item["score"], (int, float)) else 0,
            reverse=True
        )
        return output
    except requests.RequestException as error:
        print("[TAVILY CONNECTION ERROR]", str(error))
        return []
    except ValueError as error:
        print("[TAVILY RESPONSE ERROR]", str(error))
        return []


# ============================================================
# 10. WIKIPEDIA FALLBACK
# ============================================================

def search_wikipedia(query, max_results=5):

    try:

        response = requests.get(
            "https://en.wikipedia.org/w/api.php",

            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": max_results
            },

            headers={
                "User-Agent": "VerifiedAIResearchBot/1.0"
            },

            timeout=TIMEOUT
        )

        response.raise_for_status()

        results = response.json().get(
            "query", {}
        ).get("search", [])

        output = []

        for item in results:

            title = item.get("title", "")

            content = item.get("snippet", "")

            if title and content:

                output.append({
                    "source": "Wikipedia: " + title,
                    "source_type": "internet",
                    "content": content,
                    "url": (
                        "https://en.wikipedia.org/wiki/"
                        + title.replace(" ", "_")
                    ),
                    "score": None
                })

        return output

    except (
        requests.RequestException,
        ValueError
    ) as error:

        print(
            "[WIKIPEDIA ERROR]",
            str(error)
        )

        return []


# ============================================================
# 11. INTERNET RETRIEVAL
# ============================================================

def retrieve_internet(query, max_results=5):

    results = search_tavily(
        query,
        max_results
    )

    if results:

        return results

    if is_freshness_query(query):
        print("[INFO] No recent Tavily results. Skipping Wikipedia fallback to avoid stale information.")
        return []

    print("[INFO] Tavily returned no results. Trying Wikipedia fallback for general knowledge.")
    return search_wikipedia(query, max_results)


# ============================================================
# 12. COMBINED EVIDENCE RETRIEVAL
# ============================================================

def retrieve_evidence(
    query,
    document_ids=None,
    top_k=5,
    internet_results=5
):

    document_evidence = retrieve_documents(
        query,
        document_ids=document_ids,
        top_k=top_k
    )

    internet_evidence = retrieve_internet(
        query,
        max_results=internet_results
    )

    all_evidence = document_evidence + internet_evidence

    if is_freshness_query(query) and not internet_evidence:
        print("[WARNING] No recent internet evidence found. Do not present an answer as current.")

    print(
        "[RETRIEVAL SUMMARY]",
        "Documents:", len(document_evidence),
        "| Internet:", len(internet_evidence),
        "| Total:", len(all_evidence)
    )

    return {
        "query": query,
        "document_evidence": document_evidence,
        "internet_evidence": internet_evidence,
        "all_evidence": all_evidence,
        "total_sources": len(all_evidence)
    }


# ============================================================
# 13. DELETE UPLOADED DOCUMENT
# ============================================================

def delete_document(document_id):

    document_id = str(document_id)

    try:

        collection.delete(
            where={
                "document_id": document_id
            }
        )

        print(
            "[DOCUMENT DELETED]",
            document_id
        )

        return {
            "document_id": document_id,
            "status": "deleted"
        }

    except Exception as error:

        print(
            "[DOCUMENT DELETE ERROR]",
            str(error)
        )

        return {
            "document_id": document_id,
            "status": "error",
            "message": str(error)
        }


# ============================================================
# 14. TERMINAL TEST
# ============================================================

if __name__ == "__main__":

    print("\n====================================")
    print("       VERIFIED AI RAG SYSTEM")
    print("====================================")

    print(
        "Stored document chunks:",
        collection.count()
    )

    print(
        "Tavily API configured:",
        bool(TAVILY_API_KEY)
    )

    while True:

        query = input(
            "\nEnter a question (or type exit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        evidence = retrieve_evidence(query)

        print("\nDOCUMENT EVIDENCE:")

        for item in evidence["document_evidence"]:

            print("\nSource:", item["source"])
            print("Content:", item["content"])

        print("\nINTERNET EVIDENCE:")

        for item in evidence["internet_evidence"]:

            print("\nSource:", item["source"])
            print("URL:", item.get("url"))
            print("Content:", item["content"])

        print(
            "\nTOTAL EVIDENCE:",
            evidence["total_sources"]
        )
