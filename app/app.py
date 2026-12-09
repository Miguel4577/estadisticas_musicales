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


def buscar_catalogo_relacional(conn, tipo: str, texto: str, codigo_iso: str | None,
                                id_genero: int | None, desde: date | None, hasta: date | None,
                                limite: int, tipo_artista: str | None = None) -> dict:
    patron = f"%{texto.strip()}%" if texto.strip() else None

    if tipo == "Canciones":
        sql = """
            SELECT c.id_cancion, c.titulo,
                   COALESCE((SELECT string_agg(DISTINCT a.nombre_artistico, ', ' ORDER BY a.nombre_artistico)
                             FROM cancion_artista ca JOIN artista a USING (id_artista)
                             WHERE ca.id_cancion = c.id_cancion AND ca.rol = 'principal'), 'Sin artista') AS artistas,
                   COALESCE((SELECT string_agg(DISTINCT g.nombre, ', ' ORDER BY g.nombre)
                             FROM cancion_genero cg JOIN genero g USING (id_genero)
                             WHERE cg.id_cancion = c.id_cancion), 'Sin género') AS generos,
                   COALESCE((SELECT string_agg(DISTINCT i.nombre, ', ' ORDER BY i.nombre)
                             FROM letra l JOIN idioma i USING (id_idioma)
                             WHERE l.id_cancion = c.id_cancion), 'Sin idioma') AS idiomas,
                   c.fecha_lanzamiento, c.duracion_segundos
              FROM cancion c
             WHERE (%s::text IS NULL OR c.titulo ILIKE %s OR EXISTS (
                       SELECT 1 FROM cancion_artista ca JOIN artista a USING (id_artista)
                        WHERE ca.id_cancion = c.id_cancion AND a.nombre_artistico ILIKE %s))
               AND (%s::text IS NULL OR EXISTS (
                       SELECT 1 FROM letra l JOIN idioma i USING (id_idioma)
                        WHERE l.id_cancion = c.id_cancion AND i.codigo_iso = %s))
               AND (%s::integer IS NULL OR EXISTS (
                       SELECT 1 FROM cancion_genero cg
                        WHERE cg.id_cancion = c.id_cancion AND cg.id_genero = %s))
               AND (%s::date IS NULL OR c.fecha_lanzamiento >= %s)
               AND (%s::date IS NULL OR c.fecha_lanzamiento <= %s)
             ORDER BY c.fecha_lanzamiento DESC NULLS LAST, c.titulo
             LIMIT %s
        """
        params = (patron, patron, patron, codigo_iso, codigo_iso, id_genero, id_genero,
                  desde, desde, hasta, hasta, limite)
    elif tipo == "Álbumes":
        sql = """
            SELECT al.id_album, al.titulo, al.fecha_lanzamiento, al.tipo_lanzamiento,
                   COALESCE((SELECT string_agg(DISTINCT a.nombre_artistico, ', ' ORDER BY a.nombre_artistico)
                             FROM album_cancion ac JOIN cancion_artista ca USING (id_cancion)
                             JOIN artista a USING (id_artista)
                             WHERE ac.id_album = al.id_album AND ca.rol = 'principal'), 'Sin artista') AS artistas,
                   (SELECT count(*) FROM album_cancion ac WHERE ac.id_album = al.id_album) AS canciones,
                   COALESCE((SELECT string_agg(DISTINCT g.nombre, ', ' ORDER BY g.nombre)
                             FROM album_cancion ac JOIN cancion_genero cg USING (id_cancion)
                             JOIN genero g USING (id_genero)
                             WHERE ac.id_album = al.id_album), 'Sin género') AS generos,
                   (SELECT i.ruta_archivo FROM album_imagen ai JOIN imagen i USING (id_imagen)
                     WHERE ai.id_album = al.id_album
                     ORDER BY ai.es_portada_principal DESC, i.id_imagen LIMIT 1) AS portada
              FROM album al
             WHERE (%s::text IS NULL OR al.titulo ILIKE %s OR EXISTS (
                       SELECT 1 FROM album_cancion ac JOIN cancion_artista ca USING (id_cancion)
                       JOIN artista a USING (id_artista)
                        WHERE ac.id_album = al.id_album AND a.nombre_artistico ILIKE %s))
               AND (%s::integer IS NULL OR EXISTS (
                       SELECT 1 FROM album_cancion ac JOIN cancion_genero cg USING (id_cancion)
                        WHERE ac.id_album = al.id_album AND cg.id_genero = %s))
               AND (%s::text IS NULL OR EXISTS (
                       SELECT 1 FROM album_cancion ac JOIN letra l USING (id_cancion)
                       JOIN idioma i USING (id_idioma)
                        WHERE ac.id_album = al.id_album AND i.codigo_iso = %s))
               AND (%s::date IS NULL OR al.fecha_lanzamiento >= %s)
               AND (%s::date IS NULL OR al.fecha_lanzamiento <= %s)
             ORDER BY al.fecha_lanzamiento DESC NULLS LAST, al.titulo
             LIMIT %s
        """
        params = (patron, patron, patron, id_genero, id_genero, codigo_iso, codigo_iso,
                  desde, desde, hasta, hasta, limite)
    elif tipo == "Portadas":
        sql = """
            SELECT i.id_imagen, i.ruta_archivo, i.descripcion, i.texto_alternativo,
                   i.fuente, i.licencia,
                   COALESCE(string_agg(DISTINCT al.titulo, ', ' ORDER BY al.titulo), 'Sin álbum') AS albumes
              FROM imagen i
              LEFT JOIN album_imagen ai USING (id_imagen)
              LEFT JOIN album al USING (id_album)
             WHERE (%s::text IS NULL OR i.descripcion ILIKE %s OR i.texto_alternativo ILIKE %s
                    OR al.titulo ILIKE %s OR EXISTS (
                       SELECT 1 FROM album_cancion ac JOIN cancion_artista ca USING (id_cancion)
                       JOIN artista a USING (id_artista)
                        WHERE ac.id_album = al.id_album AND a.nombre_artistico ILIKE %s))
               AND (%s::integer IS NULL OR EXISTS (
                       SELECT 1 FROM album_cancion ac JOIN cancion_genero cg USING (id_cancion)
                        WHERE ac.id_album = al.id_album AND cg.id_genero = %s))
               AND (%s::text IS NULL OR EXISTS (
                       SELECT 1 FROM album_cancion ac JOIN letra l USING (id_cancion)
                       JOIN idioma lang USING (id_idioma)
                        WHERE ac.id_album = al.id_album AND lang.codigo_iso = %s))
               AND (%s::date IS NULL OR al.fecha_lanzamiento >= %s)
               AND (%s::date IS NULL OR al.fecha_lanzamiento <= %s)
             GROUP BY i.id_imagen
             ORDER BY i.id_imagen
             LIMIT %s
        """
        params = (patron, patron, patron, patron, patron, id_genero, id_genero,
                  codigo_iso, codigo_iso, desde, desde, hasta, hasta, limite)
    elif tipo == "Artistas":
        sql = """
            SELECT a.id_artista, a.nombre_artistico AS artista, a.tipo_artista,
                   p.nombre AS pais,
                   (SELECT count(DISTINCT ca.id_cancion) FROM cancion_artista ca
                     WHERE ca.id_artista = a.id_artista) AS canciones,
                   (SELECT count(DISTINCT ac.id_album) FROM cancion_artista ca
                     JOIN album_cancion ac USING (id_cancion)
                     WHERE ca.id_artista = a.id_artista) AS albumes
              FROM artista a
              LEFT JOIN pais p USING (id_pais)
             WHERE (%s::text IS NULL OR a.nombre_artistico ILIKE %s)
               AND (%s::text IS NULL OR a.tipo_artista = %s)
               AND (%s::integer IS NULL OR EXISTS (
                       SELECT 1 FROM cancion_artista ca JOIN cancion_genero cg USING (id_cancion)
                        WHERE ca.id_artista = a.id_artista AND cg.id_genero = %s))
               AND (%s::text IS NULL OR EXISTS (
                       SELECT 1 FROM cancion_artista ca JOIN letra l USING (id_cancion)
                       JOIN idioma i USING (id_idioma)
                        WHERE ca.id_artista = a.id_artista AND i.codigo_iso = %s))
               AND (%s::date IS NULL OR EXISTS (
                       SELECT 1 FROM cancion_artista ca JOIN cancion c USING (id_cancion)
                        WHERE ca.id_artista = a.id_artista AND c.fecha_lanzamiento >= %s))
               AND (%s::date IS NULL OR EXISTS (
                       SELECT 1 FROM cancion_artista ca JOIN cancion c USING (id_cancion)
                        WHERE ca.id_artista = a.id_artista AND c.fecha_lanzamiento <= %s))
             ORDER BY a.nombre_artistico
             LIMIT %s
        """
        params = (patron, patron, tipo_artista, tipo_artista, id_genero, id_genero,
                  codigo_iso, codigo_iso, desde, desde, hasta, hasta, limite)
    else:
        raise ValueError(f"Tipo de búsqueda relacional desconocido: {tipo}")

    resultados = sql_df(conn, sql, params)
    texto_consulta = f"Catálogo relacional · {tipo}: {texto.strip() or 'todos'}"
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO consulta (texto_pregunta, tipo_consulta) VALUES (%s, 'texto') RETURNING id_consulta",
            (texto_consulta,),
        )
        id_consulta = cur.fetchone()[0]
        entidad = {"Canciones": "id_cancion", "Portadas": "id_imagen"}.get(tipo)
        if entidad:
            for posicion, valor in enumerate(resultados[entidad].tolist(), start=1):
                cur.execute(
                    f"""INSERT INTO resultado_busqueda
                        (id_consulta, {entidad}, tipo_recuperacion, posicion)
                        VALUES (%s, %s, 'sql', %s)""",
                    (id_consulta, int(valor), posicion),
                )
    conn.commit()
    return {"id_consulta": id_consulta, "resultados": resultados}


def guardar_temporal(archivo) -> Path | None:
    if archivo is None:
        return None
    destino = Path(tempfile.mkdtemp()) / Path(archivo.name).name
    destino.write_bytes(archivo.getbuffer())
    return destino


def audios_por_cancion(conn, resultados) -> dict[int, list[str]]:
    ids_cancion = sorted({r.id_cancion for r in resultados if r.id_cancion is not None})
    if not ids_cancion:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """SELECT id_cancion, ubicacion_archivo
                 FROM archivo_audio
                WHERE id_cancion = ANY(%s)
                ORDER BY id_cancion, id_audio""",
            (ids_cancion,),
        )
        filas = cur.fetchall()
    audios: dict[int, list[str]] = {}
    for id_cancion, ubicacion in filas:
        audios.setdefault(id_cancion, []).append(ubicacion)
    return audios


def mostrar_resultados(resultados, base: Path, conn) -> None:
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
    audios = ejecutar(audios_por_cancion, conn, resultados)
    for r in resultados:
        with st.container(border=True):
            st.subheader(f"{r.posicion}. {r.titulo or 'Canción sin título'}")
            st.caption(r.artistas or "Artista desconocido")
            if r.texto:
                st.text(" ".join(r.texto.split())[:220])
            if r.similitud is not None:
                st.caption(f"Similitud semántica · {r.similitud:.1%}")
            if audios is None:
                st.warning("No se pudieron consultar los audios asociados.")
                continue
            rutas = audios.get(r.id_cancion, []) if r.id_cancion is not None else []
            if not rutas:
                st.caption("No hay audio asociado a esta canción.")
                continue
            for numero, ruta_relativa in enumerate(rutas, start=1):
                ruta = base / ruta_relativa
                if ruta.is_file():
                    st.caption(f"Audio {numero}")
                    formato = {
                        ".wav": "audio/wav",
                        ".mp3": "audio/mpeg",
                        ".ogg": "audio/ogg",
                        ".flac": "audio/flac",
                        ".m4a": "audio/mp4",
                    }.get(ruta.suffix.lower())
                    st.audio(str(ruta), format=formato)
                else:
                    st.warning(f"El archivo de audio no está disponible localmente: {ruta_relativa}")


def mostrar_catalogo_relacional(tipo: str, resultados: pd.DataFrame, base: Path) -> None:
    if resultados.empty:
        st.info("No se encontraron coincidencias con esos filtros.")
        return
    if tipo in {"Álbumes", "Portadas"}:
        columnas = st.columns(min(len(resultados), 4))
        for col, (_, fila) in zip(columnas, resultados.iterrows()):
            ruta_relativa = fila.get("portada") if tipo == "Álbumes" else fila.get("ruta_archivo")
            ruta = base / str(ruta_relativa) if ruta_relativa else None
            with col:
                with st.container(border=True):
                    if ruta and ruta.is_file():
                        st.image(str(ruta), use_container_width=True)
                    else:
                        st.caption("Portada no disponible en este equipo")
                    if tipo == "Álbumes":
                        st.markdown(f"**{fila['titulo']}**")
                        st.caption(fila["artistas"])
                        st.caption(f"{fila['fecha_lanzamiento'] or 'Fecha desconocida'} · {fila['canciones']} canciones")
                        st.caption(fila["generos"])
                    else:
                        st.markdown(f"**{fila['albumes']}**")
                        st.caption(fila["descripcion"] or fila["texto_alternativo"] or "Sin descripción")
                        st.caption(f"{fila['licencia']} · {fila['fuente'] or 'Fuente no especificada'}")
        return
    ocultar = {"id_cancion", "id_artista"}
    columnas = [col for col in resultados.columns if col not in ocultar]
    st.dataframe(resultados[columnas], hide_index=True, use_container_width=True)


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

conn = ejecutar(conexion)
if conn is None:
    st.stop()
cat = ejecutar(catalogos) or {"estrategias": [], "generos": {}, "idiomas": {}}

tab_preguntar, tab_letras, tab_relacional, tab_rec, tab_stats, tab_metricas = st.tabs(
    ["Preguntar", "Buscar en letras", "Solo relacional", "Recomendar", "Estadísticas", "Calidad del RAG"]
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
                emb = cargar_embedders(cfg.embedding_backend)
                r = ejecutar(asistente.preguntar, conn, emb, texto or "consulta con archivo",
                             guardar_temporal(archivo), k, id_usuario=int(usuario) or None, cfg=cfg)
            if r:
                st.caption(f"Búsqueda elegida: {r['ruta'].tipo}")
                for nota in r["ruta"].notas:
                    st.warning(nota)
                st.markdown(r["respuesta"]["texto"])
                st.caption(f"Modelo: {r['respuesta']['modelo_llm']} · {r['respuesta']['tiempo_ms']} ms")
                mostrar_resultados(r["consulta"]["resultados"], base, conn)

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
            emb = cargar_embedders(cfg.embedding_backend)
            r = ejecutar(busqueda.buscar_letras, conn, emb, q, k2, estrategia,
                         cat["idiomas"].get(idioma), cat["generos"].get(genero), None, excluir)
        if r:
            st.caption(f"Consulta #{r['id_consulta']} · recuperación {r['tipo']}")
            mostrar_resultados(r["resultados"], base, conn)

# ---------------------------------------------------------------- Búsqueda solo relacional (SQL clásico)
with tab_relacional:
    st.subheader("Búsqueda solo relacional")
    st.caption("Explora canciones, álbumes, portadas o artistas con consultas SQL sobre el catálogo. No se generan embeddings ni se calcula similitud vectorial.")
    tipo_relacional = st.selectbox(
        "¿Qué quieres buscar?",
        ["Canciones", "Álbumes", "Portadas", "Artistas"],
        key="tipo_relacional",
    )
    texto_relacional = st.text_input(
        "Nombre, artista o descripción",
        placeholder={
            "Canciones": "Ej. nombre de canción o artista",
            "Álbumes": "Ej. nombre de álbum o artista",
            "Portadas": "Ej. descripción, álbum o artista",
            "Artistas": "Ej. nombre del artista",
        }[tipo_relacional],
        key="texto_relacional",
    )
    f_idioma, f_genero, f_tipo_artista = st.columns(3)
    idioma_relacional = f_idioma.selectbox(
        "Idioma",
        ["Cualquiera"] + list(cat["idiomas"]),
        key="idioma_relacional",
    )
    genero_relacional = f_genero.selectbox(
        "Género",
        ["Cualquiera"] + list(cat["generos"]),
        key="genero_relacional",
    )
    tipo_artista_relacional = None
    if tipo_relacional == "Artistas":
        tipo_artista_seleccionado = f_tipo_artista.selectbox(
            "Tipo de artista",
            ["Cualquiera", "solista", "banda", "otro"],
            key="tipo_artista_relacional",
        )
        tipo_artista_relacional = (
            None if tipo_artista_seleccionado == "Cualquiera" else tipo_artista_seleccionado
        )
    else:
        f_tipo_artista.caption("Combina filtros para afinar los resultados")

    filtrar_fechas = st.checkbox("Limitar por fecha de lanzamiento", key="filtrar_fechas_relacional")
    desde_relacional = hasta_relacional = None
    if filtrar_fechas:
        col_desde, col_hasta = st.columns(2)
        desde_relacional = col_desde.date_input(
            "Desde", value=date.today() - timedelta(days=365), key="desde_relacional"
        )
        hasta_relacional = col_hasta.date_input(
            "Hasta", value=date.today(), key="hasta_relacional"
        )
    limite_relacional = st.slider(
        "Máximo de resultados", 1, 50, 10, key="limite_relacional"
    )

    if st.button("Consultar catálogo", type="primary", key="buscar_relacional"):
        if desde_relacional and hasta_relacional and desde_relacional > hasta_relacional:
            st.warning("La fecha inicial debe ser anterior o igual a la fecha final.")
        else:
            with st.spinner("Consultando el catálogo relacional…"):
                r = ejecutar(
                    buscar_catalogo_relacional,
                    conn,
                    tipo_relacional,
                    texto_relacional,
                    cat["idiomas"].get(idioma_relacional),
                    cat["generos"].get(genero_relacional),
                    desde_relacional,
                    hasta_relacional,
                    limite_relacional,
                    tipo_artista_relacional,
                )
            if r:
                st.caption(
                    f"Consulta SQL #{r['id_consulta']} · sin vectores · "
                    f"{len(r['resultados'])} {tipo_relacional.lower()}"
                )
                mostrar_catalogo_relacional(tipo_relacional, r["resultados"], base)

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
