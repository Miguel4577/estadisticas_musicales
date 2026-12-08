"""Agente ReAct (LangGraph + Gemini) para consultas ambiguas, como en el proyecto original.

El router de reglas resuelve los casos claros; el agente decide qué herramientas combinar en los demás.
Requiere: GEMINI_API_KEY, langgraph y langchain-google-genai (requirements-ml.txt).
"""
from .rag import _texto
from __future__ import annotations

import json
from datetime import date

from . import busqueda, recomendar as rec, router
from .config import Config, cargar_config
from .db import consultar
from .embeddings import Embedders


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _compactar(resultados, max_txt: int = 160) -> list[dict]:
    return [dict(pos=r.posicion, cancion=r.titulo, artistas=r.artistas, similitud=None if r.similitud is None else round(r.similitud, 3),
                 texto=(r.texto or "").replace("\n", " / ")[:max_txt]) for r in resultados]


def crear_agente(conn, emb: Embedders, cfg: Config | None = None):
    from langchain_core.tools import tool
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langgraph.prebuilt import create_react_agent

    cfg = cfg or cargar_config()
    if not cfg.gemini_api_key:
        raise RuntimeError("El agente necesita GEMINI_API_KEY.")
    cat = router.cargar_catalogos(conn)

    @tool
    def buscar_letras(consulta: str, idioma_iso: str = "", genero: str = "", excluir_genero: bool = False, k: int = 5) -> str:
        """Búsqueda semántica en letras de canciones. idioma_iso: es/en/pt/fr. genero: nombre del género (opcional)."""
        id_g = cat["generos"].get(router.normalizar(genero)) if genero else None
        r = busqueda.buscar_letras(conn, emb, consulta, k, "verse_aware", idioma_iso or None, id_g, None, excluir_genero)
        return _json(_compactar(r["resultados"]))

    @tool
    def buscar_portadas(descripcion: str, k: int = 5) -> str:
        """Busca portadas de álbum por descripción (por ejemplo, un color)."""
        r = busqueda.buscar_portadas(conn, emb, descripcion, k)
        return _json(_compactar(r["resultados"]))

    @tool
    def canciones_por_idioma_y_fechas(idioma_iso: str, anio_desde: int = 0, anio_hasta: int = 0) -> str:
        """Canciones con letra en un idioma y lanzadas entre dos años (0 = sin límite)."""
        d = date(anio_desde, 1, 1) if anio_desde else None
        h = date(anio_hasta, 12, 31) if anio_hasta else None
        r = busqueda.canciones_por_idioma_y_fechas(conn, idioma_iso, d, h, 10)
        return _json(_compactar(r["resultados"]))

    @tool
    def recomendar_canciones(id_usuario: int, k: int = 5) -> str:
        """Recomienda canciones a un usuario según sus preferencias, historial y similitud de audio."""
        return _json(rec.recomendar(conn, id_usuario, k))

    @tool
    def estadisticas(tipo: str, anio_desde: int = 0, anio_hasta: int = 0) -> str:
        """Estadísticas de escucha. tipo: 'canciones', 'artistas' o 'generos'. Años 0 = histórico."""
        d = f"{anio_desde}-01-01" if anio_desde else None
        h = f"{anio_hasta}-12-31 23:59:59" if anio_hasta else None
        fn = {"canciones": "fn_top_canciones(%s, %s, 5)", "artistas": "fn_top_artistas(%s, %s, 5)",
              "generos": "fn_estadisticas_genero(%s, %s)"}.get(tipo)
        if not fn:
            return _json({"error": "tipo debe ser canciones, artistas o generos"})
        return _json(consultar(conn, f"SELECT * FROM {fn}", (d, h)))

    llm = ChatGoogleGenerativeAI(model=cfg.gemini_model, google_api_key=cfg.gemini_api_key, temperature=0)
    sistema = ("Eres un asistente de estadísticas y búsqueda musical. Usa las herramientas para responder; "
               "no inventes canciones ni cifras. Responde en el idioma del usuario, breve.")
    return create_react_agent(llm, [buscar_letras, buscar_portadas, canciones_por_idioma_y_fechas,
                                    recomendar_canciones, estadisticas], prompt=sistema)


def preguntar_al_agente(agente, pregunta: str, limite_recursion: int = 8) -> str:
    estado = agente.invoke({"messages": [("user", pregunta)]}, {"recursion_limit": limite_recursion})
    return _texto(estado["messages"][-1].content)
