import array
import oracledb
from config import (
    DB_USER, DB_PASSWORD, DB_HOST, DB_PORT, DB_SERVICE,
    THRESHOLD_DUPLICATE, THRESHOLD_VERY_SIMILAR, THRESHOLD_SIMILAR
)

def get_connection():
    dsn = f"{DB_HOST}:{DB_PORT}/{DB_SERVICE}"
    return oracledb.connect(user=DB_USER, password=DB_PASSWORD, dsn=dsn)

def get_label(score):
    if score >= THRESHOLD_DUPLICATE:
        return "DUPLICATE"
    elif score >= THRESHOLD_VERY_SIMILAR:
        return "VERY SIMILAR"
    elif score >= THRESHOLD_SIMILAR:
        return "SIMILAR"
    else:
        return "DIFFERENT"

def to_oracle_vector(vec):
    return array.array("f", vec.tolist())

def search_similar(query_text, model, conn, top_k=10):
    emb = model.encode([query_text])[0]
    vec = to_oracle_vector(emb)
    sql = """
        SELECT id, filename, chunk_index,
               SUBSTR(continut, 1, 200) AS preview,
               ROUND(1 - VECTOR_DISTANCE(embedding, :qvec, COSINE), 4) AS similarity
        FROM documents
        ORDER BY similarity DESC
        FETCH FIRST :topk ROWS ONLY
    """
    with conn.cursor() as cur:
        cur.execute(sql, qvec=vec, topk=top_k)
        rows = cur.fetchall()
    return [
        {"id": r[0], "filename": r[1], "chunk_index": r[2],
         "preview": r[3], "similarity": float(r[4]), "label": get_label(float(r[4]))}
        for r in rows
    ]

def compare_documents(filename1, filename2, conn):
    sql = """SELECT embedding FROM documents
             WHERE filename = :fn AND chunk_index = 0
             FETCH FIRST 1 ROW ONLY"""
    with conn.cursor() as cur:
        cur.execute(sql, fn=filename1)
        row1 = cur.fetchone()
        cur.execute(sql, fn=filename2)
        row2 = cur.fetchone()
    if not row1 or not row2:
        raise ValueError("One or both documents not found.")
    with conn.cursor() as cur:
        cur.execute("SELECT ROUND(1 - VECTOR_DISTANCE(:v1, :v2, COSINE), 4) FROM DUAL",
                    v1=row1[0], v2=row2[0])
        sim = float(cur.fetchone()[0])
    return {"file1": filename1, "file2": filename2, "similarity": sim, "label": get_label(sim)}

def get_all_similar_pairs(conn, min_threshold=0.50):
    sql = """
        SELECT d1.filename, d2.filename,
               ROUND(1 - VECTOR_DISTANCE(d1.embedding, d2.embedding, COSINE), 4) AS similarity
        FROM documents d1
        JOIN documents d2 ON d1.id < d2.id
        WHERE d1.chunk_index = 0 AND d2.chunk_index = 0
        AND (1 - VECTOR_DISTANCE(d1.embedding, d2.embedding, COSINE)) >= :thresh
        ORDER BY similarity DESC
    """
    with conn.cursor() as cur:
        cur.execute(sql, thresh=min_threshold)
        rows = cur.fetchall()
    return [
        {"file1": r[0], "file2": r[1], "similarity": float(r[2]), "label": get_label(float(r[2]))}
        for r in rows
    ]

def list_documents(conn):
    sql = """SELECT DISTINCT filename, COUNT(*) AS num_chunks, MIN(data_adaugare) AS added_at
             FROM documents GROUP BY filename ORDER BY added_at DESC"""
    with conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()
    return [{"filename": r[0], "chunks": r[1], "added": str(r[2])} for r in rows]

def delete_document(filename, conn):
    with conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE filename = :fn", fn=filename)
    conn.commit()
