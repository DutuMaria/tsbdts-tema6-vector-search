-- Tablespace
CREATE TABLESPACE vec_ts
  DATAFILE '/opt/oracle/oradata/FREE/vec_ts01.dbf'
  SIZE 200M AUTOEXTEND ON;

-- User
CREATE USER vecuser IDENTIFIED BY Parola123
  DEFAULT TABLESPACE vec_ts
  QUOTA UNLIMITED ON vec_ts;

GRANT CONNECT, RESOURCE, DB_DEVELOPER_ROLE TO vecuser;

CONNECT vecuser/Parola123@FREEPDB1

-- Table
CREATE TABLE documents (
    id            NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename      VARCHAR2(500)  NOT NULL,
    continut      CLOB           NOT NULL,
    chunk_index   NUMBER         DEFAULT 0,
    embedding     VECTOR(384)    NOT NULL,
    data_adaugare TIMESTAMP      DEFAULT SYSTIMESTAMP
);

-- HNSW Vector Index
CREATE VECTOR INDEX idx_doc_embedding
    ON documents(embedding)
    ORGANIZATION INMEMORY NEIGHBOR GRAPH
    DISTANCE COSINE
    WITH TARGET ACCURACY 95;
