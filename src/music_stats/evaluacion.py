"""Evaluación de la recuperación y experimento de chunking.

Métricas (calculadas contra pregunta_evaluacion_cancion, a nivel de canción, top-k):
  · precision@k = relevantes recuperadas / k                     → context_precision
  · recall@k    = relevantes recuperadas / min(|relevantes|, k)  → context_recall
  · MRR         = 1 / posición de la primera relevante
  · nDCG@k      = ganancia con relevancia graduada (1..3)
faithfulness y answer_relevancy requieren un LLM juez: quedan en NULL salvo que se calculen aparte.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from . import busqueda, chunking, rag
from .db import consultar, escalar
from .embeddings import Embedders

MODELO_EVALUACION = "metricas-recuperacion-v1"


def metricas(recuperadas: list[int], relevantes: dict[int, int], k: int) -> dict[str, float]:
    top = recuperadas[:k]
    aciertos = [c for c in top if c in relevantes]
    precision = len(aciertos) / k if k else 0.0
    recall = len(aciertos) / min(len(relevantes), k) if relevantes and k else 0.0
    mrr = next((1.0 / (i + 1) for i, c in enumerate(top) if c in relevantes), 0.0)
    dcg = sum((2 ** relevantes.get(c, 0) - 1) / math.log2(i + 2) for i, c in enumerate(top))
    ideal = sorted(relevantes.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return {"precision": precision, "recall": recall, "mrr": mrr, "ndcg": dcg / idcg if idcg else 0.0}


def _preguntas(conn) -> list[tuple[int, str, dict[int, int]]]:
    rel: dict[int, dict[int, int]] = {}
    for p, c, r in consultar(conn, "SELECT id_pregunta, id_cancion, relevancia FROM pregunta_evaluacion_cancion"):
        rel.setdefault(p, {})[c] = r
    return [(i, t, rel.get(i, {})) for i, t in consultar(
        conn, "SELECT id_pregunta, texto_pregunta FROM pregunta_evaluacion WHERE tipo_consulta = 'texto' ORDER BY id_pregunta")]


def _promedio(filas: list[dict]) -> dict:
    return {k: round(float(np.mean([f[k] for f in filas])), 4) for k in ("precision", "recall", "mrr", "ndcg")} if filas else {}


def evaluar_estrategia(conn, emb: Embedders, estrategia: str, k: int = 5, con_respuesta: bool = True, llm=None) -> dict:
    """Ejecuta todas las preguntas de evaluación contra una estrategia y guarda el rastro (consulta, resultados,
    respuesta, contexto y evaluacion_rag con context_precision/context_recall)."""
    filas = []
    for id_p, texto, relevantes in _preguntas(conn):
        res = busqueda.buscar_letras(conn, emb, texto, k, estrategia, id_pregunta=id_p)
        m = metricas([r.id_cancion for r in res["resultados"]], relevantes, k)
        filas.append(m)
        if con_respuesta:
            resp = rag.responder(conn, res["id_consulta"], texto, res["resultados"], llm)
            conn.cursor().execute(
                """INSERT INTO evaluacion_rag (id_respuesta, context_recall, context_precision, modelo_evaluacion)
                   VALUES (%s, %s, %s, %s) ON CONFLICT (id_respuesta) DO NOTHING""",
                (resp["id_respuesta"], round(m["recall"], 3), round(m["precision"], 3), MODELO_EVALUACION))
            conn.commit()
    return {"estrategia": estrategia, "k": k, "preguntas": len(filas), **_promedio(filas)}


def comparar_estrategias(conn, emb: Embedders, k: int = 5, con_respuesta: bool = False) -> list[dict]:
    nombres = [n for (n,) in consultar(conn, "SELECT nombre FROM estrategia_chunking ORDER BY id_estrategia")]
    return [evaluar_estrategia(conn, emb, n, k, con_respuesta) for n in nombres]


# ----------------------------------------------------------------------
# Experimento de chunking EN MEMORIA (no escribe en la BD), con barrido del umbral semántico
# ----------------------------------------------------------------------
def _ranking_por_cancion(M: np.ndarray, canciones: np.ndarray, q: np.ndarray, k: int) -> list[int]:
    puntajes = M @ q
    orden = np.argsort(canciones, kind="stable")
    cs, ps = canciones[orden], puntajes[orden]
    inicios = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]
    mejor = np.maximum.reduceat(ps, inicios)
    ids = cs[inicios]
    top = np.argsort(-mejor)[:k]
    return [int(ids[i]) for i in top]


def experimento_chunking(conn, emb: Embedders, umbrales: list[float] | None = None, k: int = 5,
                         limite_letras: int | None = None, salida: Path | None = None) -> list[dict]:
    """Compara fixed_size, verse_aware y semantic (con cada umbral) sobre las mismas preguntas.
    Sirve para elegir el umbral del chunking semántico con los modelos reales."""
    umbrales = umbrales or [0.70, 0.74, 0.78, 0.82, 0.85]
    params = {n: p for n, p in consultar(conn, "SELECT nombre, parametros FROM estrategia_chunking")}
    sql = "SELECT id_cancion, texto FROM letra ORDER BY id_letra" + (f" LIMIT {int(limite_letras)}" if limite_letras else "")
    letras = consultar(conn, sql)
    preguntas = _preguntas(conn)
    memo: dict[str, np.ndarray] = {}

    def embed(textos):
        faltan = [t for t in dict.fromkeys(textos) if t not in memo]
        for i in range(0, len(faltan), 256):
            for t, v in zip(faltan[i:i + 256], emb.texto.embed_texts(faltan[i:i + 256])):
                memo[t] = v
        return np.stack([memo[t] for t in textos])

    Q = embed([t for _, t, _ in preguntas])
    configuraciones = [("fixed_size", "fixed_size", None), ("verse_aware", "verse_aware", None)]
    configuraciones += [(f"semantic@{u:.2f}", "semantic", u) for u in umbrales]
    filas = []
    for etiqueta, nombre, umbral in configuraciones:
        p = dict(params[nombre])
        if umbral is not None:
            p["umbral_coseno"] = umbral
        textos, cancs = [], []
        for id_c, texto in letras:
            for f in chunking.fragmentar(nombre, texto, p, embed):
                textos.append(f.texto)
                cancs.append(id_c)
        M, canciones = embed(textos), np.asarray(cancs)
        ms = [metricas(_ranking_por_cancion(M, canciones, Q[i], k), rel, k) for i, (_, _, rel) in enumerate(preguntas)]
        filas.append({"configuracion": etiqueta, "fragmentos": len(textos), **_promedio(ms)})
    if salida:
        salida.parent.mkdir(parents=True, exist_ok=True)
        with open(salida, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
    return filas
