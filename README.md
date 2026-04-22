# Topic 6 — Document Duplicate & Similarity Detection
**TSBD Master · Oracle AI Vector Search**

---

## Overview

This application automatically detects similar or duplicate documents using **Oracle AI Vector Search** and **sentence embeddings**. Unlike classical keyword-based search, the vector approach understands the **semantic meaning** of texts — identifying similarities even when documents use different words to express the same idea.

---

## Architecture

```
┌─────────────────────────────────────────┐
│         User (Browser)                  │
│         Streamlit UI  (app.py)          │
└────────────────┬────────────────────────┘
                 │
   ┌─────────────▼─────────────┐
   │      Python Backend       │
   │  indexing.py / detection.py│
   └─────────────┬─────────────┘
                 │
   ┌─────────────▼─────────────┐
   │   Sentence Transformers   │
   │   all-MiniLM-L6-v2        │
   │   (384-dim embeddings)    │
   └─────────────┬─────────────┘
                 │  VECTOR(384)
   ┌─────────────▼─────────────┐
   │  Oracle Database 23ai     │
   │  AI Vector Search         │
   │  VECTOR_DISTANCE(COSINE)  │
   │  HNSW Index               │
   └───────────────────────────┘
```

### How it works

1. **Indexing**: document text is extracted → split into chunks → embeddings generated → stored as `VECTOR(384)` in Oracle
2. **Detection**: at query time, Oracle computes cosine distance between vectors → documents with small distance are similar/duplicate
3. **Visualization**: Streamlit displays results with similarity scores, labels, gauge charts, and a heatmap

---

## Data Model

```sql
CREATE TABLE documents (
    id            NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename      VARCHAR2(500)  NOT NULL,
    continut      CLOB           NOT NULL,
    chunk_index   NUMBER         DEFAULT 0,
    embedding     VECTOR(384)    NOT NULL,
    data_adaugare TIMESTAMP      DEFAULT SYSTIMESTAMP
);
```

**Vector Index (HNSW — Hierarchical Navigable Small World):**
```sql
CREATE VECTOR INDEX idx_doc_embedding
    ON documents(embedding)
    ORGANIZATION INMEMORY NEIGHBOR GRAPH
    DISTANCE COSINE
    WITH TARGET ACCURACY 95;
```

**Similarity thresholds:**

| Score | Category |
|---|---|
| ≥ 95% | 🔴 DUPLICATE |
| ≥ 80% | 🟠 VERY SIMILAR |
| ≥ 60% | 🟡 SIMILAR |
| < 60% | 🟢 DIFFERENT |

---

## Software & Hardware Configuration

### Requirements
- macOS / Linux
- Python 3.9+
- Docker Desktop
- 4 GB RAM minimum (for embedding model)

### Tool versions

| Tool | Version |
|---|---|
| Oracle Database 23ai Free | 23.26.1.0.0 |
| Python | 3.9 |
| oracledb | 3.4.2 |
| sentence-transformers | 5.1.2 |
| Streamlit | 1.50.0 |
| Plotly | 6.7.0 |
| Docker | latest |

---

## Installation & Setup

### 1. Start Oracle 23ai with Docker

```bash
docker volume create oracle-data

docker run -d \
  --name oracle23ai \
  -p 1521:1521 \
  -e ORACLE_PASSWORD=Parola123 \
  -v oracle-data:/opt/oracle/oradata \
  gvenzl/oracle-free:23-slim
```

Wait ~90 seconds, then verify:
```bash
docker logs oracle23ai | grep -i "ready"
# Expected: DATABASE IS READY TO USE!
```

### 2. Create Oracle schema

```bash
docker exec -it oracle23ai sqlplus system/Parola123@FREEPDB1
```

In SQL*Plus:
```sql
CREATE TABLESPACE vec_ts
  DATAFILE '/opt/oracle/oradata/FREE/vec_ts01.dbf'
  SIZE 200M AUTOEXTEND ON;

CREATE USER vecuser IDENTIFIED BY Parola123
  DEFAULT TABLESPACE vec_ts
  QUOTA UNLIMITED ON vec_ts;

GRANT CONNECT, RESOURCE, DB_DEVELOPER_ROLE TO vecuser;

CONNECT vecuser/Parola123@FREEPDB1

CREATE TABLE documents (
    id            NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename      VARCHAR2(500)  NOT NULL,
    continut      CLOB           NOT NULL,
    chunk_index   NUMBER         DEFAULT 0,
    embedding     VECTOR(384)    NOT NULL,
    data_adaugare TIMESTAMP      DEFAULT SYSTIMESTAMP
);

CREATE VECTOR INDEX idx_doc_embedding
    ON documents(embedding)
    ORGANIZATION INMEMORY NEIGHBOR GRAPH
    DISTANCE COSINE
    WITH TARGET ACCURACY 95;

EXIT;
```

### 3. Install Python dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install oracledb sentence-transformers pdfplumber streamlit plotly pandas "numpy<2"
```

### 4. Configure connection

Edit `src/config.py`:
```python
DB_USER     = "vecuser"
DB_PASSWORD = "Parola123"
DB_HOST     = "localhost"
DB_PORT     = 1521
DB_SERVICE  = "FREEPDB1"
```

### 5. Index documents

Place PDF or TXT files in the `documents/` folder, then run:
```bash
python3 src/indexing.py
```

### 6. Start the application

```bash
streamlit run src/app.py
```

Open the browser at `http://localhost:8501`

---

## How to restart

```bash
docker start oracle23ai
cd ~/proiect-tema6
source venv/bin/activate
streamlit run src/app.py
```

---

## Repository structure

```
proiect-tema6/
├── README.md
├── src/
│   ├── config.py        ← DB credentials and parameters
│   ├── indexing.py      ← reads files, generates embeddings, inserts into Oracle
│   ├── detection.py     ← similarity queries using VECTOR_DISTANCE
│   └── app.py           ← Streamlit UI (5 pages)
├── documente/           ← test corpus
│   ├── doc1_ai_original.txt
│   ├── doc2_ai_paraphrased.txt    ← similar to doc1
│   ├── doc3_machine_learning.txt  ← partially similar
│   ├── doc4_cooking_recipe.txt    ← completely different
│   └── doc5_ai_duplicate.txt      ← exact duplicate of doc1
└── screenshots/
```

---

## Key code snippets

### Generate embedding and insert into Oracle
```python
from sentence_transformers import SentenceTransformer
import array

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embedding = model.encode(["document text"])[0]
oracle_vector = array.array("f", embedding.tolist())

cursor.execute(
    "INSERT INTO documents (filename, continut, chunk_index, embedding) VALUES (:fn, :c, :ci, :e)",
    fn="doc.txt", c="text...", ci=0, e=oracle_vector
)
```

### Vector similarity query in Oracle
```sql
SELECT filename,
       ROUND(1 - VECTOR_DISTANCE(embedding, :query_vec, COSINE), 4) AS similarity
FROM documents
ORDER BY similarity DESC
FETCH FIRST 10 ROWS ONLY;
```

### Compare two indexed documents
```sql
SELECT ROUND(1 - VECTOR_DISTANCE(:v1, :v2, COSINE), 4) FROM DUAL;
```

---

## Results

Tests on the 5-document corpus demonstrated:

| Pair | Similarity | Category |
|---|---|---|
| doc1 ↔ doc5 (exact duplicate) | ~100% | 🔴 DUPLICATE |
| doc1 ↔ doc2 (paraphrased) | ~89% | 🟠 VERY SIMILAR |
| doc1 ↔ doc3 (same domain) | ~70% | 🟡 SIMILAR |
| doc1 ↔ doc4 (different topic) | ~20% | 🟢 DIFFERENT |

Oracle correctly identified the duplicate and all similarity levels without any keyword matching — purely based on semantic vector distance.

---

## References

1. Oracle. *Oracle AI Vector Search User's Guide — Oracle Database 23ai*. https://docs.oracle.com/en/database/oracle/oracle-database/23/vecse/
