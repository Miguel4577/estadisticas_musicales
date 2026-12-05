"""Búsquedas que registran su trazabilidad completa:
consulta → vector de la consulta → resultados (con el embedding que los produjo) → (luego) respuesta.

Cada función devuelve un dict con id_consulta y la lista de resultados. La lógica de ranking vive en las
funciones SQL (db/init/04_funciones.sql); aquí solo se arma el vector, se llama la función y se guarda el rastro.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from psycopg2.extras import execute_values

from .db import consultar, escalar
from .embeddings import Embedders, id_modelo


@dataclass
class Resultado:
    id_resultado: int
    posicion: int
    tipo: str                    # 'fragmento' | 'imagen' | 'cancion'
    id_cancion: int | None
    titulo: str | None
    artistas: str | None
    texto: str | None            # fragmento de letra, descripción de portada o similar
    similitud: float | None
    extra: dict = field(default_factory=dict)


def id_estrategia(conn, nombre: str | None) -> int | None:
    if not nombre:
        return None
    v = escalar(conn, "SELECT id_estrategia FROM estrategia_chunking WHERE nombre = %s", (nombre,))
    if v is None:
        raise ValueError(f"Estrategia de chunking desconocida: {nombre}")
    return v


def _nueva_consulta(conn, texto, tipo, id_usuario=None, ruta=None, id_estr=None, id_pregunta=None) -> int:
    return escalar(conn, """INSERT INTO consulta (id_usuario, texto_pregunta, tipo_consulta, ruta_archivo_consulta,
                                                   id_estrategia, id_pregunta)
                            VALUES (%s, %s, %s, %s, %s, %s) RETURNING id_consulta""",
                   (id_usuario, texto, tipo, ruta, id_estr, id_pregunta))


def _guardar_vector(conn, tabla: str, id_consulta: int, id_mod: int, vec: np.ndarray) -> None:
    with conn.cursor() as cur:
        cur.execute(f"INSERT INTO {tabla} (id_consulta, id_modelo, vector_embedding) VALUES (%s, %s, %s)",
                    (id_consulta, id_mod, np.asarray(vec, dtype=np.float32)))


def _guardar_resultados(conn, id_consulta: int, filas: list[dict]) -> list[int]:
    """filas: dicts con id_fragmento/id_imagen/id_cancion, id_embedding_*, tipo_recuperacion, score."""
    cols = ["id_consulta", "id_fragmento", "id_imagen", "id_cancion", "id_embedding_texto",
            "id_embedding_imagen", "id_embedding_audio", "tipo_recuperacion", "score_similitud", "posicion"]
    vals = [(id_consulta, *[f.get(c) for c in cols[1:9]], pos) for pos, f in enumerate(filas, 1)]
    if not vals:
        return []
    with conn.cursor() as cur:
        ids = execute_values(cur, f"INSERT INTO resultado_busqueda ({', '.join(cols)}) VALUES %s RETURNING id_resultado",
                             vals, fetch=True)
    return [i[0] for i in ids]


def _acotar(s: float | None) -> float | None:
    return None if s is None else max(-1.0, min(1.0, float(s)))


# ---------------------------------------------------------------- RF-02 / RF-04
def buscar_letras(conn, emb: Embedders, texto: str, k: int = 5, estrategia: str | None = "verse_aware",
                  codigo_iso: str | None = None, id_genero: int | None = None, id_artista: int | None = None,
                  excluir_genero: bool = False, id_usuario: int | None = None, id_pregunta: int | None = None) -> dict:
    """Búsqueda semántica en letras; con filtros relacionales es híbrida (RF-04)."""
    hibrida = any(x is not None for x in (codigo_iso, id_genero, id_artista))
    id_est = id_estrategia(conn, estrategia)
    id_c = _nueva_consulta(conn, texto, "hibrida" if hibrida else "texto", id_usuario, None, id_est, id_pregunta)
    m = id_modelo(conn, emb.texto.info)
    vec = emb.texto.embed_texts([texto])[0]
    _guardar_vector(conn, "embedding_consulta_texto", id_c, m, vec)
    filas = consultar(conn, """SELECT * FROM fn_buscar_fragmentos(%s::vector, %s::smallint, %s::smallint, %s,
                                      %s, %s, %s, %s)""",
                      (np.asarray(vec, dtype=np.float32), m, id_est, k, codigo_iso, id_genero, id_artista, excluir_genero))
    tipo = "hibrida" if hibrida else "vectorial"
    ids = _guardar_resultados(conn, id_c, [dict(id_fragmento=f[1], id_embedding_texto=f[0], tipo_recuperacion=tipo,
                                                score_similitud=_acotar(f[6])) for f in filas])
    conn.commit()
    res = [Resultado(ids[i], i + 1, "fragmento", f[2], f[3], f[4], f[5], f[6]) for i, f in enumerate(filas)]
    return {"id_consulta": id_c, "tipo": tipo, "resultados": res}


# ---------------------------------------------------------------- RF-03
def _portadas(conn, id_c, m, vec, k):
    filas = consultar(conn, "SELECT * FROM fn_buscar_portadas(%s::vector, %s::smallint, %s)",
                      (np.asarray(vec, dtype=np.float32), m, k))
    ids = _guardar_resultados(conn, id_c, [dict(id_imagen=f[1], id_embedding_imagen=f[0], tipo_recuperacion="vectorial",
                                                score_similitud=_acotar(f[5])) for f in filas])
    conn.commit()
    res = [Resultado(ids[i], i + 1, "imagen", None, f[4], None, f[3], f[5], {"id_imagen": f[1], "ruta": f[2]})
           for i, f in enumerate(filas)]
    return {"id_consulta": id_c, "tipo": "vectorial", "resultados": res}


def buscar_portadas(conn, emb: Embedders, texto: str, k: int = 5, id_usuario: int | None = None,
                    id_pregunta: int | None = None) -> dict:
    """Texto → portadas (vector CLIP del texto)."""
    id_c = _nueva_consulta(conn, texto, "texto", id_usuario, None, None, id_pregunta)
    m = id_modelo(conn, emb.clip.info)
    vec = emb.clip.embed_texts([texto])[0]
    _guardar_vector(conn, "embedding_consulta_clip", id_c, m, vec)
    return _portadas(conn, id_c, m, vec, k)


def buscar_portadas_por_imagen(conn, emb: Embedders, ruta: str | Path, k: int = 5, id_usuario: int | None = None) -> dict:
    """Imagen → portadas parecidas (vector CLIP de la imagen)."""
    id_c = _nueva_consulta(conn, f"imagen: {Path(ruta).name}", "imagen", id_usuario, str(ruta))
    m = id_modelo(conn, emb.clip.info)
    vec = emb.clip.embed_images([ruta])[0]
    _guardar_vector(conn, "embedding_consulta_clip", id_c, m, vec)
    return _portadas(conn, id_c, m, vec, k)


# ---------------------------------------------------------------- RF-07
def buscar_audio_similar(conn, emb: Embedders, ruta: str | Path, k: int = 5, id_usuario: int | None = None) -> dict:
    id_c = _nueva_consulta(conn, f"audio: {Path(ruta).name}", "audio", id_usuario, str(ruta))
    m = id_modelo(conn, emb.audio.info)
    vec = emb.audio.embed_audios([ruta])[0]
    _guardar_vector(conn, "embedding_consulta_audio", id_c, m, vec)
    filas = consultar(conn, "SELECT * FROM fn_buscar_audio_similar(%s::vector, %s::smallint, %s)",
                      (np.asarray(vec, dtype=np.float32), m, k))
    ids = _guardar_resultados(conn, id_c, [dict(id_cancion=f[2], id_embedding_audio=f[0], tipo_recuperacion="vectorial",
                                                score_similitud=_acotar(f[5])) for f in filas])
    conn.commit()
    res = [Resultado(ids[i], i + 1, "cancion", f[2], f[3], f[4], None, f[5], {"id_audio": f[1]}) for i, f in enumerate(filas)]
    return {"id_consulta": id_c, "tipo": "vectorial", "resultados": res}


# ---------------------------------------------------------------- RF-01 (SQL clásico, sin vectores)
def canciones_por_idioma_y_fechas(conn, codigo_iso: str, desde: date | None = None, hasta: date | None = None,
                                  limite: int = 50, id_usuario: int | None = None, texto: str | None = None) -> dict:
    texto = texto or f"canciones en {codigo_iso} entre {desde or '…'} y {hasta or '…'}"
    id_c = _nueva_consulta(conn, texto, "texto", id_usuario)
    filas = consultar(conn, "SELECT * FROM fn_canciones_por_idioma_y_fechas(%s, %s, %s, %s)", (codigo_iso, desde, hasta, limite))
    ids = _guardar_resultados(conn, id_c, [dict(id_cancion=f[0], tipo_recuperacion="sql") for f in filas])
    conn.commit()
    res = [Resultado(ids[i], i + 1, "cancion", f[0], f[1], f[2], f"{f[3]} ({f[4]})", None, {"idioma": f[5]})
           for i, f in enumerate(filas)]
    return {"id_consulta": id_c, "tipo": "sql", "resultados": res}


def registrar_interaccion(conn, id_usuario: int, id_cancion: int, tipo: str, id_resultado: int | None = None,
                          duracion: int | None = None, completada: bool | None = None, origen: str | None = None) -> int:
    """Registra una escucha o acción del usuario; si viene de un resultado, queda enlazada a él."""
    return escalar(conn, """INSERT INTO interaccion_usuario (id_usuario, id_cancion, tipo_interaccion,
                                   duracion_escuchada_segundos, completada, origen, id_resultado)
                            VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id_interaccion""",
                   (id_usuario, id_cancion, tipo, duracion, completada, origen, id_resultado))
