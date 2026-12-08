"""Interfaz web de Music Statistics (Streamlit).

Reutiliza exactamente los mismos módulos que la CLI (asistente, busqueda, recomendar, db),
así que cualquier corrección en src/music_stats se refleja aquí sin tocar este archivo.
Ejecutar:  streamlit run app/app.py
"""
from __future__ import annotations

import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import psycopg2
import streamlit as st

from music_stats import asistente, busqueda, corpus, db, recomendar as rec
from music_stats.config import cargar_config
from music_stats.embeddings import crear_embedders

st.set_page_config(page_title="Music Statistics", layout="wide")
cfg = cargar_config()


# ---------------------------------------------------------------- recursos compartidos
@st.cache_resource(show_spinner="Cargando modelos (solo la primera vez)…")
def cargar_embedders(backend: str):
    return crear_embedders(backend)


@st.cache_data(ttl=600, show_spinner=False)
def catalogos() -> dict:
    """Listas para los selectores. Usa su propia conexión corta."""
    c = db.conectar(cfg)
    try:
        return {
            "estrategias": [n for (n,) in db.consultar(c, "SELECT nombre FROM estrategia_chunking ORDER BY id_estrategia")],
            "generos": {n: i for i, n in db.consultar(c, "SELECT id_genero, nombre FROM genero ORDER BY nombre")},
            "idiomas": {n: iso for iso, n in db.consultar(c, "SELECT codigo_iso, nombre FROM idioma ORDER BY nombre")},
        }
    finally:
        c.close()


def conexion():
    """Una conexión por sesión. Si Neon la cerró por inactividad, se reconecta."""
    conn = st.session_state.get("conn")
    if conn is not None and not conn.closed:
        try:
            conn.rollback()
            return conn
        except psycopg2.Error:
            pass
    conn = db.conectar(cfg)
    st.session_state["conn"] = conn
    return conn


def ejecutar(fn, *args, **kwargs):
    """Ejecuta una acción y muestra el error sin tumbar la página."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        try:
            st.session_state["conn"].rollback()
        except Exception:  # noqa: BLE001
            pass
        st.error(f"No se pudo completar la acción: {e}")
        return None


def sql_df(conn, sql: str, params=None) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [c.name for c in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def guardar_temporal(archivo) -> Path | None:
    if archivo is None:
        return None
    destino = Path(tempfile.mkdtemp()) / Path(archivo.name).name
    destino.write_bytes(archivo.getbuffer())
    return destino


def mostrar_resultados(resultados, base: Path) -> None:
    if not resultados:
        st.info("La búsqueda no devolvió resultados.")
        return
    if resultados[0].tipo == "imagen":
        columnas = st.columns(min(len(resultados), 5))
        for col, r in zip(columnas, resultados):
            ruta = base / r.extra.get("ruta", "")
            with col:
                if ruta.is_file():
                    st.image(str(ruta), width=160)
                else:
                    st.caption("Imagen no disponible en este equipo")
                sim = "" if r.similitud is None else f"similitud {r.similitud:.3f}"
                st.caption(f"{r.texto or ''} {sim}".strip())
        return
    st.dataframe(
        pd.DataFrame([{
            "#": r.posicion,
            "canción": r.titulo,
            "artistas": r.artistas,
            "similitud": None if r.similitud is None else round(r.similitud, 3),
            "texto": (r.texto or "").replace("\n", " / ")[:140],
        } for r in resultados]),
        hide_index=True,
    )


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("Music Statistics")
    perfil = st.selectbox("Perfil del corpus local", list(corpus.PERFILES), index=list(corpus.PERFILES).index("medio"))
    base = cfg.corpus_dir(perfil)
    st.caption(f"Embeddings: {cfg.embedding_backend}")
    st.caption("Gemini activo" if cfg.gemini_api_key else "Sin clave de Gemini: respuestas con plantilla")
    if not base.exists():
        st.warning("No hay corpus local: las portadas no se podrán mostrar como imagen.")
    st.caption("Cada búsqueda queda registrada en la base de datos (consulta, resultados y respuesta).")

if not cfg.database_url:
    st.error("Falta DATABASE_URL en el archivo .env.")
    st.stop()

emb = cargar_embedders(cfg.embedding_backend)
conn = ejecutar(conexion)
if conn is None:
    st.stop()
cat = ejecutar(catalogos) or {"estrategias": [], "generos": {}, "idiomas": {}}

tab_preguntar, tab_letras, tab_rec, tab_stats, tab_metricas = st.tabs(
    ["Preguntar", "Buscar en letras", "Recomendar", "Estadísticas", "Calidad del RAG"]
)

# ---------------------------------------------------------------- Preguntar (router + RAG)
with tab_preguntar:
    st.caption("Escribe una pregunta o adjunta un audio o una portada. El sistema elige la búsqueda adecuada.")
    texto = st.text_input("Pregunta", placeholder="canciones sobre el mar y las olas, sin rock")
    archivo = st.file_uploader("Archivo opcional (audio o imagen)",
                               type=["wav", "mp3", "flac", "ogg", "m4a", "png", "jpg", "jpeg", "webp"])
    c1, c2 = st.columns(2)
    k = c1.slider("Resultados", 1, 10, 5, key="k_ask")
    usuario = c2.number_input("Usuario (0 = anónimo)", min_value=0, value=0, step=1)
    if st.button("Preguntar", type="primary"):
        if not texto and archivo is None:
            st.warning("Escribe una pregunta o adjunta un archivo.")
        else:
            with st.spinner("Buscando…"):
                r = ejecutar(asistente.preguntar, conn, emb, texto or "consulta con archivo",
                             guardar_temporal(archivo), k, id_usuario=int(usuario) or None, cfg=cfg)
            if r:
                st.caption(f"Búsqueda elegida: {r['ruta'].tipo}")
                for nota in r["ruta"].notas:
                    st.warning(nota)
                st.markdown(r["respuesta"]["texto"])
                st.caption(f"Modelo: {r['respuesta']['modelo_llm']} · {r['respuesta']['tiempo_ms']} ms")
                mostrar_resultados(r["consulta"]["resultados"], base)

# ---------------------------------------------------------------- Letras con filtros
with tab_letras:
    st.caption("Búsqueda semántica en letras. Con filtros se vuelve híbrida (semántica + relacional).")
    q = st.text_input("Tema o frase", key="q_letras", placeholder="amor y besos")
    f1, f2, f3, f4 = st.columns(4)
    idioma = f1.selectbox("Idioma", ["Cualquiera"] + list(cat["idiomas"]))
    genero = f2.selectbox("Género", ["Cualquiera"] + list(cat["generos"]))
    excluir = f3.checkbox("Excluir ese género")
    estrategia = f4.selectbox("Chunking", cat["estrategias"] or ["verse_aware"])
    k2 = st.slider("Resultados", 1, 20, 5, key="k_letras")
    if st.button("Buscar", type="primary", key="b_letras") and q:
        with st.spinner("Buscando…"):
            r = ejecutar(busqueda.buscar_letras, conn, emb, q, k2, estrategia,
                         cat["idiomas"].get(idioma), cat["generos"].get(genero), None, excluir)
        if r:
            st.caption(f"Consulta #{r['id_consulta']} · recuperación {r['tipo']}")
            mostrar_resultados(r["resultados"], base)

# ---------------------------------------------------------------- Recomendaciones
with tab_rec:
    u = st.number_input("Número de usuario", min_value=1, value=1, step=1)
    k3 = st.slider("Cantidad", 1, 20, 10, key="k_rec")
    if st.button("Recomendar", type="primary"):
        filas = ejecutar(rec.recomendar, conn, int(u), k3)
        if filas:
            st.dataframe(pd.DataFrame(filas), hide_index=True)
        elif filas is not None:
            st.info("No hay recomendaciones para ese usuario.")

# ---------------------------------------------------------------- Estadísticas
with tab_stats:
    tipo = st.radio("Qué medir", ["canciones", "artistas", "generos"], horizontal=True)
    usar_fechas = st.checkbox("Filtrar por fechas")
    desde = hasta = None
    if usar_fechas:
        d1, d2 = st.columns(2)
        desde = datetime.combine(d1.date_input("Desde", date.today() - timedelta(days=365)), time.min)
        hasta = datetime.combine(d2.date_input("Hasta", date.today()), time.max)
    limite = st.slider("Máximo de filas", 3, 30, 10, key="k_stats")
    if st.button("Consultar", type="primary", key="b_stats"):
        fn = {"canciones": "fn_top_canciones(%s, %s, %s)", "artistas": "fn_top_artistas(%s, %s, %s)",
              "generos": "fn_estadisticas_genero(%s, %s)"}[tipo]
        params = (desde, hasta) + ((limite,) if tipo != "generos" else ())
        df = ejecutar(sql_df, conn, f"SELECT * FROM {fn}", params)
        if df is not None and not df.empty:
            etiqueta = {"canciones": "titulo", "artistas": "artista", "generos": "genero"}[tipo]
            st.bar_chart(df.set_index(etiqueta)["reproducciones"])
            st.dataframe(df, hide_index=True)
        elif df is not None:
            st.info("Sin datos para ese periodo.")

# ---------------------------------------------------------------- Métricas del RAG
with tab_metricas:
    st.caption("Resumen de las respuestas guardadas, por modelo. Faithfulness y answer relevancy quedan vacías sin un LLM juez.")
    if st.button("Ver métricas", type="primary"):
        df = ejecutar(sql_df, conn, "SELECT * FROM fn_metricas_rag(NULL, NULL, NULL)")
        if df is not None and not df.empty:
            st.dataframe(df, hide_index=True)
        elif df is not None:
            st.info("Todavía no hay respuestas registradas.")
