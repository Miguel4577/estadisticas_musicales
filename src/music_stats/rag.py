"""Generación de la respuesta RAG con trazabilidad.

Se guarda la respuesta (respuesta_rag) y el contexto exacto que recibió el LLM
(respuesta_contexto → resultado_busqueda), de modo que la faithfulness sea auditable.

LLM: Gemini si hay GEMINI_API_KEY (como en el proyecto original); si no, una plantilla determinista
que NO usa LLM y queda registrada como 'plantilla-sin-llm'.
"""
from __future__ import annotations

import time

from .busqueda import Resultado
from .config import Config, cargar_config
from .db import escalar


class PlantillaSinLLM:
    nombre = "plantilla-sin-llm"

    def generar(self, pregunta: str, resultados: list[Resultado]) -> str:
        if not resultados:
            return "No encontré canciones relacionadas con tu consulta."
        lineas = [f"Encontré {len(resultados)} resultado(s) para «{pregunta}»:"]
        for r in resultados:
            sim = f" (similitud {r.similitud:.2f})" if r.similitud is not None else ""
            extra = f": «{(r.texto or '').splitlines()[0][:90]}»" if r.texto else ""
            if r.tipo == "imagen":
                lineas.append(f"{r.posicion}. {r.texto or 'portada'}{sim}")
            else:
                lineas.append(f"{r.posicion}. {r.titulo} — {r.artistas or 'artista desconocido'}{sim}{extra}")
        return "\n".join(lineas)

def _texto(contenido) -> str:
    """Gemini puede devolver un str o una lista de bloques [{'type': 'text', 'text': ...}]."""
    if isinstance(contenido, str):
        return contenido
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in contenido)

class GeminiLLM:
    def __init__(self, cfg: Config):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.nombre = cfg.gemini_model
        self._llm = ChatGoogleGenerativeAI(model=cfg.gemini_model, google_api_key=cfg.gemini_api_key, temperature=0.2)

    def generar(self, pregunta: str, resultados: list[Resultado]) -> str:
        contexto = construir_contexto(resultados)
        prompt = (
            "Eres un asistente musical. Responde SOLO con la información del contexto, en el mismo idioma de la "
            "pregunta y de forma breve. Si el contexto no alcanza para responder, dilo.\n\n"
            f"Contexto:\n{contexto}\n\nPregunta: {pregunta}\nRespuesta:"
        )
        return _texto(self._llm.invoke(prompt).content).strip()


def construir_contexto(resultados: list[Resultado], max_chars: int = 400) -> str:
    bloques = []
    for r in resultados:
        cuerpo = (r.texto or "").replace("\n", " / ")[:max_chars]
        if r.tipo == "imagen":
            bloques.append(f"[{r.posicion}] Portada: {cuerpo} (álbumes: {r.titulo or 'n/d'})")
        else:
            bloques.append(f"[{r.posicion}] «{r.titulo}» de {r.artistas or 'n/d'} — {cuerpo}")
    return "\n".join(bloques)


def crear_llm(cfg: Config | None = None):
    cfg = cfg or cargar_config()
    return GeminiLLM(cfg) if cfg.gemini_api_key else PlantillaSinLLM()


def responder(conn, id_consulta: int, pregunta: str, resultados: list[Resultado], llm=None, cfg: Config | None = None) -> dict:
    llm = llm or crear_llm(cfg)
    t0 = time.perf_counter()
    texto = llm.generar(pregunta, resultados)
    ms = int((time.perf_counter() - t0) * 1000)
    id_resp = escalar(conn, """INSERT INTO respuesta_rag (id_consulta, texto_respuesta, modelo_llm, tiempo_respuesta_ms)
                               VALUES (%s, %s, %s, %s) RETURNING id_respuesta""", (id_consulta, texto, llm.nombre, ms))
    with conn.cursor() as cur:
        for orden, r in enumerate(resultados, 1):
            cur.execute("INSERT INTO respuesta_contexto (id_respuesta, id_resultado, orden) VALUES (%s, %s, %s)",
                        (id_resp, r.id_resultado, orden))
    conn.commit()
    return {"id_respuesta": id_resp, "texto": texto, "modelo_llm": llm.nombre, "tiempo_ms": ms}
