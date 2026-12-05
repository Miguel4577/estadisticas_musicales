"""Conexión a PostgreSQL (Neon o local) y ejecución de los scripts de db/."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import psycopg2
from pgvector.psycopg2 import register_vector

from .config import Config, cargar_config

ORDEN_INIT = [
    "01_extensiones.sql", "02_esquema.sql", "03_indices.sql",
    "04_funciones.sql", "05_triggers.sql", "06_semillas.sql",
]


def conectar(cfg: Config | None = None):
    """Abre una conexión con pgvector registrado. Si la extensión aún no existe, se crea primero."""
    cfg = cfg or cargar_config()
    if not cfg.database_url:
        raise RuntimeError("Falta DATABASE_URL (ver .env.example).")
    conn = psycopg2.connect(cfg.database_url)
    try:
        register_vector(conn)
    except psycopg2.ProgrammingError:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
        register_vector(conn)
    return conn


@contextmanager
def transaccion(conn):
    """Confirma al salir sin errores; revierte si hay una excepción."""
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def ejecutar_archivo(conn, ruta: Path) -> None:
    sql = Path(ruta).read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def inicializar_bd(conn, cfg: Config | None = None, reset: bool = False) -> list[str]:
    """Ejecuta los scripts db/init en orden. Con reset=True borra antes todo el esquema public."""
    cfg = cfg or cargar_config()
    hechos = []
    if reset:
        ejecutar_archivo(conn, cfg.db_dir / "reset.sql")
        hechos.append("reset.sql")
    for nombre in ORDEN_INIT:
        ejecutar_archivo(conn, cfg.db_dir / "init" / nombre)
        hechos.append(nombre)
    register_vector(conn)
    return hechos


def consultar(conn, sql: str, params=None) -> list[tuple]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall() if cur.description else []


def escalar(conn, sql: str, params=None):
    filas = consultar(conn, sql, params)
    return filas[0][0] if filas else None


def ajustar_secuencias(conn) -> None:
    """Tras insertar con ids explícitos, alinea cada secuencia IDENTITY con el máximo existente."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT c.table_name, c.column_name
                 FROM information_schema.columns c
                WHERE c.table_schema = 'public' AND c.is_identity = 'YES'"""
        )
        for tabla, columna in cur.fetchall():
            cur.execute(
                f"SELECT setval(pg_get_serial_sequence(%s, %s), "
                f"COALESCE((SELECT max({columna}) FROM {tabla}), 0) + 1, false)",
                (tabla, columna),
            )
    conn.commit()
