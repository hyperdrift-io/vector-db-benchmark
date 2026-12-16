"""
pgvector backend: HNSW over halfvec for dense, Postgres full-text for lexical,
reciprocal rank fusion in one SQL statement.

halfvec stores 16-bit floats: half the space of `vector`, HNSW up to 4000
dimensions (vector stops at 2000), with no measurable recall loss at our size.
"""
from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from vecbench.core import TIMELESS_KINDS, Chunk, Filters, Hit


class PgVectorStore:
    def __init__(self, dsn: str, dims: int, table: str = "knowledge_chunks",
                 halfvec: bool = True, hnsw: bool = True):
        self.name = "pgvector"
        self.dsn, self.dims, self.table = dsn, dims, table
        self.vtype = "halfvec" if halfvec else "vector"
        self.ops = "halfvec_cosine_ops" if halfvec else "vector_cosine_ops"
        self.hnsw = hnsw
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self._create()

    def _create(self) -> None:
        t = self.table
        self.conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {t} (
                id text PRIMARY KEY,
                text text NOT NULL,
                protocol text NOT NULL,
                kind text NOT NULL,
                observed_at bigint NOT NULL,
                source text,
                status text NOT NULL DEFAULT '',
                embedding {self.vtype}({self.dims}) NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
            )""")
        self.conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_tsv ON {t} USING gin (tsv)")
        self.conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_meta ON {t} (protocol, kind, observed_at)")
        if self.hnsw:
            self.conn.execute(
                f"CREATE INDEX IF NOT EXISTS {t}_hnsw ON {t} USING hnsw (embedding {self.ops})")

    def reset(self) -> None:
        self.conn.execute(f"DROP TABLE IF EXISTS {self.table}")
        self._create()

    def upsert(self, chunks: list[Chunk]) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                f"""INSERT INTO {self.table} (id, text, protocol, kind, observed_at, source, status, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::{self.vtype})
                    ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text, protocol = EXCLUDED.protocol,
                      kind = EXCLUDED.kind, observed_at = EXCLUDED.observed_at,
                      source = EXCLUDED.source, status = EXCLUDED.status, embedding = EXCLUDED.embedding""",
                [(c.id, c.text, c.protocol, c.kind, c.observed_at, c.source, c.status, str(c.vector)) for c in chunks],
            )

    def count(self) -> int:
        return self.conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]

    @staticmethod
    def _where(f: Filters | None) -> tuple[str, list]:
        if not f:
            return "TRUE", []
        sql, args = [], []
        if f.protocols:
            sql.append("protocol = ANY(%s)"); args.append(f.protocols)
        if f.kinds:
            sql.append("kind = ANY(%s)"); args.append(f.kinds)
        if f.source:
            sql.append("source = %s")
            args.append(f.source)
        if f.status:
            sql.append("status = %s"); args.append(f.status)
        if f.fresh_since:
            sql.append("(kind = ANY(%s) OR observed_at >= %s)")
            args += [list(TIMELESS_KINDS), f.fresh_since]
        return (" AND ".join(sql) or "TRUE"), args

    @staticmethod
    def _hits(rows) -> list[Hit]:
        return [Hit(id=r[0], text=r[1], score=float(r[7]),
                    metadata={"protocol": r[2], "kind": r[3], "observed_at": r[4], "source": r[5], "status": r[6]})
                for r in rows]

    def dense(self, vector, k, filters=None):
        where, args = self._where(filters)
        # iterative scans keep HNSW returning k rows when a filter is selective (pgvector >= 0.8)
        self.conn.execute("SET hnsw.iterative_scan = relaxed_order")
        rows = self.conn.execute(
            f"""SELECT id, text, protocol, kind, observed_at, source, status,
                       1 - (embedding <=> %s::{self.vtype}) AS score
                FROM {self.table} WHERE {where}
                ORDER BY embedding <=> %s::{self.vtype} LIMIT %s""",
            [str(vector), *args, str(vector), k]).fetchall()
        return self._hits(rows)

    def lexical(self, text, k, filters=None):
        where, args = self._where(filters)
        # OR the query terms: plainto_tsquery ANDs them, which is too strict for questions
        rows = self.conn.execute(
            f"""WITH q AS (SELECT NULLIF(replace(plainto_tsquery('english', %s)::text, '&', '|'), '')::tsquery AS q)
                SELECT id, text, protocol, kind, observed_at, source, status, ts_rank_cd(tsv, q.q) AS score
                FROM {self.table}, q WHERE tsv @@ q.q AND {where}
                ORDER BY score DESC LIMIT %s""",
            [text, *args, k]).fetchall()
        return self._hits(rows)

    def hybrid(self, text, vector, k, filters=None, rrf_k: int = 60, depth: int = 50):
        where, args = self._where(filters)
        self.conn.execute("SET hnsw.iterative_scan = relaxed_order")
        rows = self.conn.execute(
            f"""WITH q AS (SELECT NULLIF(replace(plainto_tsquery('english', %s)::text, '&', '|'), '')::tsquery AS q),
                dense AS (
                    SELECT id, row_number() OVER (ORDER BY embedding <=> %s::{self.vtype}) AS r
                    FROM (SELECT id, embedding FROM {self.table} WHERE {where}
                          ORDER BY embedding <=> %s::{self.vtype} LIMIT %s) d),
                lex AS (
                    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q.q) DESC) AS r
                    FROM {self.table}, q WHERE tsv @@ q.q AND {where} LIMIT %s),
                fused AS (
                    SELECT id, sum(1.0 / (%s + r)) AS score
                    FROM (SELECT * FROM dense UNION ALL SELECT * FROM lex) u GROUP BY id)
                SELECT c.id, c.text, c.protocol, c.kind, c.observed_at, c.source, c.status, f.score
                FROM fused f JOIN {self.table} c USING (id)
                ORDER BY f.score DESC LIMIT %s""",
            [text, str(vector), *args, str(vector), depth, *args, depth, rrf_k, k]).fetchall()
        return self._hits(rows)
