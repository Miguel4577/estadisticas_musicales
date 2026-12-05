"""Punto de entrada de alto nivel: router → búsqueda → respuesta RAG."""
from __future__ import annotations

from pathlib import Path

from . import busqueda, rag, router
from .embeddings import Embedders


def preguntar(conn, emb: Embedders, texto: str, ruta_archivo: str | Path | None = None, k: int = 5,
              estrategia: str = "verse_aware", id_usuario: int | None = None, llm=None, cfg=None) -> dict:
    ruta = router.enrutar(conn, texto, ruta_archivo)
    p = ruta.params
    if ruta.tipo == "audio":
        res = busqueda.buscar_audio_similar(conn, emb, p["ruta"], k, id_usuario)
    elif ruta.tipo == "imagen":
        res = busqueda.buscar_portadas_por_imagen(conn, emb, p["ruta"], k, id_usuario)
    elif ruta.tipo == "portadas":
        res = busqueda.buscar_portadas(conn, emb, texto, k, id_usuario)
    elif ruta.tipo == "idioma_fechas":
        res = busqueda.canciones_por_idioma_y_fechas(conn, p["codigo_iso"], p["desde"], p["hasta"], k, id_usuario, texto)
    else:
        res = busqueda.buscar_letras(conn, emb, texto, k, estrategia, p.get("codigo_iso"), p.get("id_genero"),
                                     p.get("id_artista"), p.get("excluir_genero", False), id_usuario)
    respuesta = rag.responder(conn, res["id_consulta"], texto, res["resultados"], llm, cfg)
    return {"ruta": ruta, "consulta": res, "respuesta": respuesta}
