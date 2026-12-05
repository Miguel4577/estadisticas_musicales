"""Fixtures de pruebas. Requieren un PostgreSQL con pgvector accesible en TEST_DATABASE_URL
(por defecto, postgresql://postgres:postgres@localhost/music_test). ¡Las pruebas BORRAN el esquema public!"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_stats import corpus, db, ingesta  # noqa: E402
from music_stats.config import Config  # noqa: E402
from music_stats.embeddings import crear_embedders  # noqa: E402

URL = os.getenv("TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost/music_test")


@pytest.fixture(scope="session")
def cfg():
    return Config(database_url=URL)


@pytest.fixture(scope="session")
def emb():
    return crear_embedders("sintetico")


@pytest.fixture(scope="session")
def base(tmp_path_factory):
    destino = tmp_path_factory.mktemp("corpus") / "tiny"
    corpus.generar("tiny", destino, semilla=7)
    return destino


@pytest.fixture(scope="session")
def conn(cfg, emb, base):
    c = db.conectar(cfg)
    db.inicializar_bd(c, cfg, reset=True)
    ingesta.ingestar(c, base, emb)
    yield c
    c.close()


@pytest.fixture()
def tx(conn):
    """Conexión con rollback automático al terminar la prueba."""
    conn.rollback()
    yield conn
    conn.rollback()
