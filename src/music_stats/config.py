"""Configuración leída de variables de entorno (.env). Nunca se guardan credenciales en el código."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv es opcional: si no está, se usan solo las variables del entorno
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

RAIZ = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    # 'real' usa MiniLM + CLIP + CLAP · 'sintetico' usa embeddings deterministas sin descargar modelos
    embedding_backend: str = field(default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "real"))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", str(RAIZ / "data"))))
    db_dir: Path = field(default_factory=lambda: RAIZ / "db")

    def corpus_dir(self, perfil: str) -> Path:
        return self.data_dir / "corpus" / perfil


def cargar_config() -> Config:
    return Config()
