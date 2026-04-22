import os
import array
import oracledb
import pdfplumber
from sentence_transformers import SentenceTransformer
from config import (
    DB_USER, DB_PASSWORD, DB_HOST, DB_PORT, DB_SERVICE,
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, DOCUMENTS_FOLDER
)

def get_connection():
    dsn = f"{DB_HOST}:{DB_PORT}/{DB_SERVICE}"
    return oracledb.connect(user=DB_USER, password=DB_PASSWORD, dsn=dsn)

def read_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                content = page.extract_text()
                if content:
                    text += content + "\n"
        return text.strip()
    elif ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    else:
        raise ValueError(f"Unsupported format: {ext}")

def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def to_oracle_vector(vec):
    return array.array("f", vec.tolist())

def index_document(file_path, model, conn):
    filename = os.path.basename(file_path)
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM documents WHERE filename = :fn", fn=filename)
        if cur.fetchone()[0] > 0:
            print(f"  [SKIP] '{filename}' already indexed.")
            return
    print(f"  [OK]   Indexing '{filename}'...")
    text = read_file(file_path)
    chunks = split_into_chunks(text)
    embeddings = model.encode(chunks, show_progress_bar=False)
    with conn.cursor() as cur:
        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            cur.execute(
                """INSERT INTO documents (filename, continut, chunk_index, embedding)
                   VALUES (:fn, :content, :ci, :emb)""",
                fn=filename, content=chunk, ci=idx, emb=to_oracle_vector(emb)
            )
    conn.commit()
    print(f"         -> {len(chunks)} chunk(s) inserted.")

def main():
    print("=" * 50)
    print("  DOCUMENT INDEXING")
    print("=" * 50)
    model = SentenceTransformer(EMBEDDING_MODEL)
    conn = get_connection()
    print("Connected to Oracle.\n")
    files = [
        os.path.join(DOCUMENTS_FOLDER, f)
        for f in os.listdir(DOCUMENTS_FOLDER)
        if f.lower().endswith((".pdf", ".txt", ".md"))
    ]
    if not files:
        print(f"No files found in '{DOCUMENTS_FOLDER}/'.")
        conn.close()
        return
    print(f"Found {len(files)} file(s).\n")
    for file_path in sorted(files):
        index_document(file_path, model, conn)
    conn.close()
    print("\nIndexing complete!")

if __name__ == "__main__":
    main()
