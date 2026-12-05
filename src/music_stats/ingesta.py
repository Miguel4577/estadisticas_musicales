"""Ingesta en dos etapas, igual que el flujo original (archivos → parser → embedding → inserción):

  1. Relacional: carga el catálogo (CSV), las letras (.txt con cabecera) y genera los fragmentos.
  2. Vectorial : calcula los embeddings que faltan (texto, portadas, audio). Es idempotente y sirve
                 también para regenerar lo que un trigger invalidó (letra, imagen o audio modificados).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from psycopg2.extras import execute_values

from . import chunking
from .db import ajustar_secuencias, consultar, escalar
from .embeddings import Embedders, id_modelo

# (tabla, archivo csv, columnas) en orden de dependencias
TABLAS_CATALOGO = [
    ("idioma", "idioma", ["id_idioma", "nombre", "codigo_iso"]),
    ("pais", "pais", ["id_pais", "nombre"]),
    ("sello_discografico", "sello_discografico", ["id_sello", "nombre"]),
    ("genero", "genero", ["id_genero", "nombre"]),
    ("tema", "tema", ["id_tema", "nombre", "descripcion"]),
    ("artista", "artista", ["id_artista", "nombre_artistico", "tipo_artista", "id_pais", "fecha_inicio"]),
    ("album", "album", ["id_album", "titulo", "fecha_lanzamiento", "tipo_lanzamiento", "id_sello"]),
    ("imagen", "imagen", ["id_imagen", "ruta_archivo", "descripcion", "texto_alternativo", "fuente", "licencia"]),
    ("cancion", "cancion", ["id_cancion", "titulo", "duracion_segundos", "es_explicita", "fecha_lanzamiento"]),
    ("album_imagen", "album_imagen", ["id_album", "id_imagen", "es_portada_principal"]),
    ("album_cancion", "album_cancion", ["id_album", "id_cancion", "numero_pista"]),
    ("cancion_artista", "cancion_artista", ["id_cancion", "id_artista", "rol"]),
    ("cancion_genero", "cancion_genero", ["id_cancion", "id_genero"]),
    ("cancion_tema", "cancion_tema", ["id_cancion", "id_tema", "metodo_asignacion"]),
    ("archivo_audio", "archivo_audio", ["id_audio", "id_cancion", "ubicacion_archivo", "formato", "duracion_segundos", "frecuencia_muestreo"]),
    ("usuario", "usuario", ["id_usuario", "nombre", "email", "fecha_registro", "zona_horaria", "idioma_preferido"]),
    ("preferencia_genero", "preferencia_genero", ["id_usuario", "id_genero", "peso", "origen_preferencia"]),
    ("preferencia_artista", "preferencia_artista", ["id_usuario", "id_artista", "peso", "origen_preferencia"]),
    ("preferencia_tema", "preferencia_tema", ["id_usuario", "id_tema", "peso", "origen_preferencia"]),
    ("lista_reproduccion", "lista_reproduccion", ["id_lista", "id_usuario", "nombre", "descripcion", "es_publica"]),
    ("lista_cancion", "lista_cancion", ["id_lista", "id_cancion", "posicion"]),
    ("pregunta_evaluacion", "pregunta_evaluacion", ["id_pregunta", "texto_pregunta", "tipo_consulta", "ground_truth", "id_idioma"]),
    ("pregunta_evaluacion_cancion", "pregunta_evaluacion_cancion", ["id_pregunta", "id_cancion", "relevancia"]),
]


# lista_cancion tiene un UNIQUE diferible: ON CONFLICT exige indicar la clave primaria como árbitro
CONFLICTOS = {"lista_cancion": "ON CONFLICT (id_lista, id_cancion) DO NOTHING"}


def _leer_csv(ruta: Path) -> list[dict]:
    with open(ruta, newline="", encoding="utf-8") as f:
        return [{k: (v if v != "" else None) for k, v in fila.items()} for fila in csv.DictReader(f)]


def _insertar(conn, tabla: str, columnas: list[str], filas: list[dict], conflicto: str = "ON CONFLICT DO NOTHING") -> int:
    if not filas:
        return 0
    cols = ", ".join(columnas)
    valores = [tuple(f[c] for c in columnas) for f in filas]
    with conn.cursor() as cur:
        execute_values(cur, f"INSERT INTO {tabla} ({cols}) VALUES %s {conflicto}", valores, page_size=2000)
    return len(valores)


def cargar_catalogo(conn, base: Path) -> dict[str, int]:
    """Carga catálogo, usuarios, listas, preguntas de evaluación e interacciones desde los CSV."""
    cat = base / "catalogo"
    n = {}
    for tabla, archivo, cols in TABLAS_CATALOGO:
        n[tabla] = _insertar(conn, tabla, cols, _leer_csv(cat / f"{archivo}.csv"),
                             CONFLICTOS.get(tabla, "ON CONFLICT DO NOTHING"))
    # Las interacciones no tienen clave natural: solo se cargan si la tabla está vacía (idempotencia)
    if (escalar(conn, "SELECT count(*) FROM interaccion_usuario") or 0) == 0:
        cols = ["id_usuario", "id_cancion", "tipo_interaccion", "fecha_hora",
                "duracion_escuchada_segundos", "completada", "origen"]
        n["interaccion_usuario"] = _insertar(conn, "interaccion_usuario", cols, _leer_csv(cat / "interaccion_usuario.csv"), "")
    conn.commit()
    ajustar_secuencias(conn)
    return n


def parsear_letra(ruta: Path) -> tuple[dict, str]:
    """Archivo .txt con cabecera 'CLAVE: valor' hasta una línea '---'; el resto es la letra."""
    cab, cuerpo, en_cuerpo = {}, [], False
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if not en_cuerpo:
            if linea.strip() == "---":
                en_cuerpo = True
            elif ":" in linea:
                k, v = linea.split(":", 1)
                cab[k.strip().upper()] = v.strip()
        else:
            cuerpo.append(linea)
    return cab, "\n".join(cuerpo).strip()


def cargar_letras(conn, base: Path) -> int:
    filas = []
    for f in _leer_csv(base / "catalogo" / "letra.csv"):
        cab, texto = parsear_letra(base / f["archivo"])
        filas.append(dict(id_letra=f["id_letra"], id_cancion=f["id_cancion"], id_idioma=f["id_idioma"], texto=texto,
                          fuente=cab.get("FUENTE"), licencia=cab.get("LICENCIA", "sintetica"), version=f["version"]))
    cols = ["id_letra", "id_cancion", "id_idioma", "texto", "fuente", "licencia", "version"]
    # Si el texto cambió, el trigger trg_letra_modificada borra sus fragmentos para regenerarlos
    _insertar(conn, "letra", cols, filas,
              "ON CONFLICT (id_letra) DO UPDATE SET texto = EXCLUDED.texto WHERE letra.texto IS DISTINCT FROM EXCLUDED.texto")
    conn.commit()
    ajustar_secuencias(conn)
    return len(filas)


def fragmentar_letras(conn, emb: Embedders, estrategias: list[str] | None = None) -> dict[str, int]:
    """Crea los fragmentos de las letras que aún no los tienen para cada estrategia registrada."""
    out = {}
    for id_est, nombre, params in consultar(conn, "SELECT id_estrategia, nombre, parametros FROM estrategia_chunking ORDER BY id_estrategia"):
        if estrategias and nombre not in estrategias:
            continue
        if nombre == "semantic" and emb.texto is None:
            raise RuntimeError("La estrategia semantic necesita el embedder de texto")
        pendientes = consultar(conn, """SELECT l.id_letra, l.texto FROM letra l
                                         WHERE NOT EXISTS (SELECT 1 FROM fragmento_letra f
                                                            WHERE f.id_letra = l.id_letra AND f.id_estrategia = %s)
                                         ORDER BY l.id_letra""", (id_est,))
        total, lote = 0, []
        for id_letra, texto in pendientes:
            frags = chunking.fragmentar(nombre, texto, params, emb.texto.embed_texts if emb.texto else None)
            lote += [(id_letra, id_est, f.numero, f.texto, f.token_inicio, f.token_fin) for f in frags]
            if len(lote) >= 2000:
                _vaciar_fragmentos(conn, lote)
                total += len(lote)
                lote = []
        if lote:
            _vaciar_fragmentos(conn, lote)
            total += len(lote)
        conn.commit()
        out[nombre] = total
    return out


def _vaciar_fragmentos(conn, lote):
    with conn.cursor() as cur:
        execute_values(cur, """INSERT INTO fragmento_letra
            (id_letra, id_estrategia, numero_fragmento, texto_fragmento, token_inicio, token_fin)
            VALUES %s ON CONFLICT DO NOTHING""", lote, page_size=2000)


# ---------------------------------------------------------------- vectorización (solo lo que falta)
def vectorizar_texto(conn, emb: Embedders, lote: int = 256) -> int:
    m = id_modelo(conn, emb.texto.info)
    total = 0
    while True:
        filas = consultar(conn, """SELECT f.id_fragmento, f.texto_fragmento FROM fragmento_letra f
                                    WHERE NOT EXISTS (SELECT 1 FROM embedding_texto e
                                                       WHERE e.id_fragmento = f.id_fragmento AND e.id_modelo = %s)
                                    ORDER BY f.id_fragmento LIMIT %s""", (m, lote))
        if not filas:
            break
        vecs = emb.texto.embed_texts([t for _, t in filas])
        with conn.cursor() as cur:
            execute_values(cur, """INSERT INTO embedding_texto (id_fragmento, id_modelo, vector_embedding) VALUES %s
                                   ON CONFLICT (id_fragmento, id_modelo) DO UPDATE
                                   SET vector_embedding = EXCLUDED.vector_embedding, fecha_generacion = CURRENT_TIMESTAMP""",
                           [(i, m, np.asarray(v, dtype=np.float32)) for (i, _), v in zip(filas, vecs)])
        conn.commit()
        total += len(filas)
    return total


def vectorizar_imagenes(conn, emb: Embedders, base: Path, lote: int = 32) -> int:
    m = id_modelo(conn, emb.clip.info)
    total = 0
    while True:
        filas = consultar(conn, """SELECT i.id_imagen, i.ruta_archivo FROM imagen i
                                    WHERE NOT EXISTS (SELECT 1 FROM embedding_imagen e
                                                       WHERE e.id_imagen = i.id_imagen AND e.id_modelo = %s)
                                    ORDER BY i.id_imagen LIMIT %s""", (m, lote))
        if not filas:
            break
        vecs = emb.clip.embed_images([base / r for _, r in filas])
        with conn.cursor() as cur:
            execute_values(cur, """INSERT INTO embedding_imagen (id_imagen, id_modelo, vector_embedding) VALUES %s
                                   ON CONFLICT (id_imagen, id_modelo) DO UPDATE
                                   SET vector_embedding = EXCLUDED.vector_embedding, fecha_generacion = CURRENT_TIMESTAMP""",
                           [(i, m, np.asarray(v, dtype=np.float32)) for (i, _), v in zip(filas, vecs)])
        conn.commit()
        total += len(filas)
    return total


def vectorizar_audios(conn, emb: Embedders, base: Path, lote: int = 16) -> int:
    m = id_modelo(conn, emb.audio.info)
    total = 0
    while True:
        filas = consultar(conn, """SELECT a.id_audio, a.ubicacion_archivo FROM archivo_audio a
                                    WHERE NOT EXISTS (SELECT 1 FROM embedding_audio e
                                                       WHERE e.id_audio = a.id_audio AND e.id_modelo = %s)
                                    ORDER BY a.id_audio LIMIT %s""", (m, lote))
        if not filas:
            break
        vecs = emb.audio.embed_audios([base / r for _, r in filas])
        with conn.cursor() as cur:
            execute_values(cur, """INSERT INTO embedding_audio (id_audio, id_modelo, vector_embedding) VALUES %s
                                   ON CONFLICT (id_audio, id_modelo) DO UPDATE
                                   SET vector_embedding = EXCLUDED.vector_embedding, fecha_generacion = CURRENT_TIMESTAMP""",
                           [(i, m, np.asarray(v, dtype=np.float32)) for (i, _), v in zip(filas, vecs)])
        conn.commit()
        total += len(filas)
    return total


def vectorizar_todo(conn, emb: Embedders, base: Path) -> dict[str, int]:
    out = {}
    if emb.texto is not None:
        out["texto"] = vectorizar_texto(conn, emb)
    if emb.clip is not None:
        out["imagen"] = vectorizar_imagenes(conn, emb, base)
    if emb.audio is not None:
        out["audio"] = vectorizar_audios(conn, emb, base)
    return out


def ingestar(conn, base: Path, emb: Embedders, solo_relacional: bool = False) -> dict:
    """Pipeline completo: catálogo → letras → fragmentos → embeddings pendientes."""
    res = {"catalogo": cargar_catalogo(conn, base), "letras": cargar_letras(conn, base)}
    res["fragmentos"] = fragmentar_letras(conn, emb)
    if not solo_relacional:
        res["embeddings"] = vectorizar_todo(conn, emb, base)
    return res
