"""Pruebas del esquema: restricciones, triggers y funciones SQL (con rollback entre pruebas)."""
import numpy as np
import psycopg2
import pytest
from psycopg2 import errors

from music_stats.db import consultar, escalar


def vec(n, semilla=0):
    v = np.random.default_rng(semilla).standard_normal(n).astype(np.float32)
    return v / np.linalg.norm(v)


def ejecutar(c, sql, params=None):
    with c.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall() if cur.description else None


def modelo(c, modalidad, sintetico=True):
    return escalar(c, "SELECT id_modelo FROM modelo_embedding WHERE modalidad=%s AND es_sintetico=%s", (modalidad, sintetico))


# ---------------------------------------------------------------- estructura
def test_estructura_general(conn):
    assert escalar(conn, "SELECT count(*) FROM information_schema.tables WHERE table_schema='public' AND table_type='BASE TABLE'") == 39
    assert escalar(conn, "SELECT count(*) FROM pg_indexes WHERE schemaname='public' AND indexdef ILIKE '%hnsw%'") == 3
    assert escalar(conn, "SELECT count(*) FROM pg_trigger WHERE NOT tgisinternal") == 12
    for t in ("recomendacion", "reproduccion", "preferencia_usuario"):
        assert escalar(conn, "SELECT to_regclass(%s)", (t,)) is None, f"{t} ya no debe existir"
    for t in ("preferencia_genero", "preferencia_artista", "preferencia_tema", "respuesta_contexto", "interaccion_usuario"):
        assert escalar(conn, "SELECT to_regclass(%s)", (t,)) is not None


def test_todas_las_fk_tienen_indice_o_pk_que_las_cubre(conn):
    sin = consultar(conn, """
      SELECT c.conrelid::regclass, c.conname FROM pg_constraint c
       WHERE c.contype='f' AND c.connamespace='public'::regnamespace
         AND NOT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid=c.conrelid
                          AND (i.indkey::int2[])[0:array_length(c.conkey,1)-1] = c.conkey)""")
    assert sin == [], f"FK sin índice líder: {sin}"


# ---------------------------------------------------------------- restricciones
def test_resultado_exactamente_una_entidad(tx):
    ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta) VALUES ('q','texto')")
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    f, i = escalar(tx, "SELECT min(id_fragmento) FROM fragmento_letra"), escalar(tx, "SELECT min(id_imagen) FROM imagen")
    with pytest.raises(errors.CheckViolation):  # dos entidades
        ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_fragmento,id_imagen,tipo_recuperacion,posicion) VALUES (%s,%s,%s,'vectorial',1)", (idc, f, i))
    tx.rollback()
    ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta) VALUES ('q','texto')")
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    with pytest.raises(errors.CheckViolation):  # ninguna
        ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,tipo_recuperacion,posicion) VALUES (%s,'sql',1)", (idc,))


def test_resultado_embedding_debe_pertenecer_al_fragmento(tx):
    ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta) VALUES ('q','texto')")
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    (e1, f1), (e2, f2) = consultar(tx, "SELECT id_embedding_texto, id_fragmento FROM embedding_texto ORDER BY 1 LIMIT 2")
    ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_fragmento,id_embedding_texto,tipo_recuperacion,posicion) VALUES (%s,%s,%s,'vectorial',1)", (idc, f1, e1))
    with pytest.raises(errors.ForeignKeyViolation):
        ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_fragmento,id_embedding_texto,tipo_recuperacion,posicion) VALUES (%s,%s,%s,'vectorial',2)", (idc, f1, e2))


def test_resultado_sql_no_lleva_embedding_y_score_acotado(tx):
    ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta) VALUES ('q','texto')")
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    e, f = consultar(tx, "SELECT id_embedding_texto, id_fragmento FROM embedding_texto LIMIT 1")[0]
    with pytest.raises(errors.CheckViolation):
        ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_fragmento,id_embedding_texto,tipo_recuperacion,posicion) VALUES (%s,%s,%s,'sql',1)", (idc, f, e))
    tx.rollback()
    ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta) VALUES ('q','texto')")
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    c = escalar(tx, "SELECT min(id_cancion) FROM cancion")
    with pytest.raises(errors.CheckViolation):
        ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_cancion,tipo_recuperacion,score_similitud,posicion) VALUES (%s,%s,'sql',1.5,1)", (idc, c))


def test_consulta_de_imagen_o_audio_exige_archivo(tx):
    with pytest.raises(errors.CheckViolation):
        ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta) VALUES ('x','audio')")


def test_interaccion_reproduccion_exige_duracion_y_otros_tipos_no(tx):
    u, c = escalar(tx, "SELECT min(id_usuario) FROM usuario"), escalar(tx, "SELECT min(id_cancion) FROM cancion")
    with pytest.raises(errors.CheckViolation):
        ejecutar(tx, "INSERT INTO interaccion_usuario (id_usuario,id_cancion,tipo_interaccion) VALUES (%s,%s,'reproduccion')", (u, c))
    tx.rollback()
    with pytest.raises(errors.CheckViolation):
        ejecutar(tx, "INSERT INTO interaccion_usuario (id_usuario,id_cancion,tipo_interaccion,duracion_escuchada_segundos,completada) VALUES (%s,%s,'me_gusta',10,true)", (u, c))


def test_fragmentos_identicos_en_misma_letra_y_estrategia_se_rechazan(tx):
    idl, ide = consultar(tx, "SELECT id_letra, id_estrategia FROM fragmento_letra LIMIT 1")[0]
    ejecutar(tx, "INSERT INTO fragmento_letra (id_letra,id_estrategia,numero_fragmento,texto_fragmento) VALUES (%s,%s,9001,'Texto   Repetido')", (idl, ide))
    with pytest.raises(errors.UniqueViolation):
        ejecutar(tx, "INSERT INTO fragmento_letra (id_letra,id_estrategia,numero_fragmento,texto_fragmento) VALUES (%s,%s,9002,'texto repetido ')", (idl, ide))


def test_una_sola_portada_principal_por_album(tx):
    a = escalar(tx, "SELECT id_album FROM album_imagen WHERE es_portada_principal LIMIT 1")
    ejecutar(tx, "INSERT INTO imagen (ruta_archivo) VALUES ('x.png')")
    i = escalar(tx, "SELECT max(id_imagen) FROM imagen")
    with pytest.raises(errors.UniqueViolation):
        ejecutar(tx, "INSERT INTO album_imagen (id_album,id_imagen,es_portada_principal) VALUES (%s,%s,true)", (a, i))


# ---------------------------------------------------------------- triggers
def test_trigger_modelo_modalidad_incorrecta(tx):
    f = escalar(tx, "SELECT min(id_fragmento) FROM fragmento_letra")
    clip = modelo(tx, "clip", sintetico=False)
    with pytest.raises(psycopg2.errors.RaiseException, match="modalidad"):
        ejecutar(tx, "INSERT INTO embedding_texto (id_fragmento,id_modelo,vector_embedding) VALUES (%s,%s,%s::vector)", (f, clip, vec(384).tolist()))


def test_trigger_modelo_dimension_distinta_a_la_declarada(tx):
    ejecutar(tx, "INSERT INTO modelo_embedding (nombre,version,modalidad,dimension) VALUES ('raro','1','texto',100)")
    m = escalar(tx, "SELECT max(id_modelo) FROM modelo_embedding")
    f = escalar(tx, "SELECT min(id_fragmento) FROM fragmento_letra")
    with pytest.raises(psycopg2.errors.RaiseException, match="dimensiones"):
        ejecutar(tx, "INSERT INTO embedding_texto (id_fragmento,id_modelo,vector_embedding) VALUES (%s,%s,%s::vector)", (f, m, vec(384).tolist()))


def test_trigger_letra_modificada_invalida_fragmentos_y_embeddings(tx):
    idl = escalar(tx, "SELECT id_letra FROM fragmento_letra GROUP BY id_letra ORDER BY 1 LIMIT 1")
    assert escalar(tx, "SELECT count(*) FROM embedding_texto e JOIN fragmento_letra f USING (id_fragmento) WHERE f.id_letra=%s", (idl,)) > 0
    ejecutar(tx, "UPDATE letra SET texto = texto || E'\\nuna linea nueva' WHERE id_letra=%s", (idl,))
    assert escalar(tx, "SELECT count(*) FROM fragmento_letra WHERE id_letra=%s", (idl,)) == 0
    assert escalar(tx, "SELECT count(*) FROM embedding_texto e LEFT JOIN fragmento_letra f USING (id_fragmento) WHERE f.id_fragmento IS NULL") == 0


def test_trigger_imagen_y_audio_modificados_invalidan_embedding(tx):
    i = escalar(tx, "SELECT min(id_imagen) FROM embedding_imagen")
    ejecutar(tx, "UPDATE imagen SET ruta_archivo = ruta_archivo || '.v2' WHERE id_imagen=%s", (i,))
    assert escalar(tx, "SELECT count(*) FROM embedding_imagen WHERE id_imagen=%s", (i,)) == 0
    a = escalar(tx, "SELECT min(id_audio) FROM embedding_audio")
    ejecutar(tx, "UPDATE archivo_audio SET ubicacion_archivo = ubicacion_archivo || '.v2' WHERE id_audio=%s", (a,))
    assert escalar(tx, "SELECT count(*) FROM embedding_audio WHERE id_audio=%s", (a,)) == 0


def test_trigger_resultado_audio_de_otra_cancion(tx):
    ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta, ruta_archivo_consulta) VALUES ('q','audio','x.wav')")
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    e, c = consultar(tx, "SELECT ea.id_embedding_audio, aa.id_cancion FROM embedding_audio ea JOIN archivo_audio aa USING (id_audio) LIMIT 1")[0]
    otra = escalar(tx, "SELECT min(id_cancion) FROM cancion WHERE id_cancion<>%s", (c,))
    with pytest.raises(psycopg2.errors.RaiseException, match="no pertenece"):
        ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_cancion,id_embedding_audio,tipo_recuperacion,posicion) VALUES (%s,%s,%s,'vectorial',1)", (idc, otra, e))
    tx.rollback()
    ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta, ruta_archivo_consulta) VALUES ('q','audio','x.wav')")
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_cancion,id_embedding_audio,tipo_recuperacion,posicion) VALUES (%s,%s,%s,'vectorial',1)", (idc, c, e))


def test_trigger_resultado_estrategia_distinta_a_la_de_la_consulta(tx):
    f, ide = consultar(tx, "SELECT id_fragmento, id_estrategia FROM fragmento_letra LIMIT 1")[0]
    otra = escalar(tx, "SELECT id_estrategia FROM estrategia_chunking WHERE id_estrategia<>%s LIMIT 1", (ide,))
    ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta, id_estrategia) VALUES ('q','texto',%s)", (otra,))
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    with pytest.raises(psycopg2.errors.RaiseException, match="estrategia"):
        ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_fragmento,tipo_recuperacion,posicion) VALUES (%s,%s,'vectorial',1)", (idc, f))


def test_trigger_contexto_solo_de_la_misma_consulta(tx):
    c = escalar(tx, "SELECT min(id_cancion) FROM cancion")
    ids = []
    for _ in range(2):
        ejecutar(tx, "INSERT INTO consulta (texto_pregunta, tipo_consulta) VALUES ('q','texto')")
        idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
        ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_cancion,tipo_recuperacion,posicion) VALUES (%s,%s,'sql',1)", (idc, c))
        ids.append((idc, escalar(tx, "SELECT max(id_resultado) FROM resultado_busqueda")))
    ejecutar(tx, "INSERT INTO respuesta_rag (id_consulta,texto_respuesta,modelo_llm) VALUES (%s,'r','m')", (ids[0][0],))
    r = escalar(tx, "SELECT max(id_respuesta) FROM respuesta_rag")
    ejecutar(tx, "INSERT INTO respuesta_contexto (id_respuesta,id_resultado,orden) VALUES (%s,%s,1)", (r, ids[0][1]))
    with pytest.raises(psycopg2.errors.RaiseException, match="no pertenece"):
        ejecutar(tx, "INSERT INTO respuesta_contexto (id_respuesta,id_resultado,orden) VALUES (%s,%s,2)", (r, ids[1][1]))


def test_trigger_interaccion_exige_que_la_cancion_la_haya_devuelto_el_resultado(tx):
    u = escalar(tx, "SELECT min(id_usuario) FROM usuario")
    c = escalar(tx, "SELECT min(id_cancion) FROM cancion")
    otra = escalar(tx, "SELECT min(id_cancion) FROM cancion WHERE id_cancion<>%s", (c,))
    ejecutar(tx, "INSERT INTO consulta (id_usuario,texto_pregunta,tipo_consulta) VALUES (%s,'q','texto')", (u,))
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_cancion,tipo_recuperacion,posicion) VALUES (%s,%s,'sql',1)", (idc, c))
    r = escalar(tx, "SELECT max(id_resultado) FROM resultado_busqueda")
    ejecutar(tx, "INSERT INTO interaccion_usuario (id_usuario,id_cancion,tipo_interaccion,id_resultado) VALUES (%s,%s,'me_gusta',%s)", (u, c, r))
    with pytest.raises(psycopg2.errors.RaiseException, match="no fue devuelta"):
        ejecutar(tx, "INSERT INTO interaccion_usuario (id_usuario,id_cancion,tipo_interaccion,id_resultado) VALUES (%s,%s,'me_gusta',%s)", (u, otra, r))
    tx.rollback()
    ejecutar(tx, "INSERT INTO consulta (id_usuario,texto_pregunta,tipo_consulta) VALUES (%s,'q','texto')", (u,))
    idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
    ejecutar(tx, "INSERT INTO resultado_busqueda (id_consulta,id_cancion,tipo_recuperacion,posicion) VALUES (%s,%s,'sql',1)", (idc, c))
    r = escalar(tx, "SELECT max(id_resultado) FROM resultado_busqueda")
    otro_u = escalar(tx, "SELECT min(id_usuario) FROM usuario WHERE id_usuario<>%s", (u,))
    with pytest.raises(psycopg2.errors.RaiseException, match="otro usuario"):
        ejecutar(tx, "INSERT INTO interaccion_usuario (id_usuario,id_cancion,tipo_interaccion,id_resultado) VALUES (%s,%s,'me_gusta',%s)", (otro_u, c, r))


# ---------------------------------------------------------------- funciones y procedimientos
def test_fn_buscar_fragmentos_encuentra_su_propio_vector_y_una_cancion_por_fila(tx):
    e, f, vector, m = consultar(tx, "SELECT e.id_embedding_texto, e.id_fragmento, e.vector_embedding::text, e.id_modelo FROM embedding_texto e LIMIT 1")[0]
    filas = ejecutar(tx, "SELECT * FROM fn_buscar_fragmentos(%s::vector, %s::smallint, NULL, 10)", (vector, m))
    assert filas[0][0] == e and filas[0][6] > 0.999
    canciones = [r[2] for r in filas]
    assert len(canciones) == len(set(canciones))
    sims = [r[6] for r in filas]
    assert sims == sorted(sims, reverse=True)


def test_fn_buscar_fragmentos_filtros_idioma_genero_y_exclusion(tx):
    vector, m = consultar(tx, "SELECT vector_embedding::text, id_modelo FROM embedding_texto LIMIT 1")[0]
    filas = ejecutar(tx, "SELECT * FROM fn_buscar_fragmentos(%s::vector, %s::smallint, NULL, 50, 'es')", (vector, m))
    assert filas
    for _, _, c, *_ in filas:
        assert escalar(tx, "SELECT count(*) FROM letra l JOIN idioma i USING (id_idioma) WHERE l.id_cancion=%s AND i.codigo_iso='es'", (c,)) >= 1
    g = escalar(tx, "SELECT id_genero FROM cancion_genero GROUP BY 1 ORDER BY count(*) DESC LIMIT 1")
    con = {r[2] for r in ejecutar(tx, "SELECT * FROM fn_buscar_fragmentos(%s::vector, %s::smallint, NULL, 500, NULL, %s)", (vector, m, g))}
    sin = {r[2] for r in ejecutar(tx, "SELECT * FROM fn_buscar_fragmentos(%s::vector, %s::smallint, NULL, 500, NULL, %s, NULL, true)", (vector, m, g))}
    assert con and sin and not (con & sin)
    del_genero = {c for (c,) in consultar(tx, "SELECT id_cancion FROM cancion_genero WHERE id_genero=%s", (g,))}
    assert con <= del_genero and not (sin & del_genero)


def test_fn_buscar_fragmentos_por_estrategia(tx):
    vector, m = consultar(tx, "SELECT vector_embedding::text, id_modelo FROM embedding_texto LIMIT 1")[0]
    for ide, in consultar(tx, "SELECT id_estrategia FROM estrategia_chunking"):
        filas = ejecutar(tx, "SELECT id_fragmento FROM fn_buscar_fragmentos(%s::vector, %s::smallint, %s::smallint, 20)", (vector, m, ide))
        assert filas
        for (f,) in filas:
            assert escalar(tx, "SELECT id_estrategia FROM fragmento_letra WHERE id_fragmento=%s", (f,)) == ide


def test_fn_buscar_portadas_y_audio_devuelven_el_propio_item(tx):
    e, i, v, m = consultar(tx, "SELECT id_embedding_imagen, id_imagen, vector_embedding::text, id_modelo FROM embedding_imagen LIMIT 1")[0]
    p = ejecutar(tx, "SELECT * FROM fn_buscar_portadas(%s::vector, %s::smallint, 3)", (v, m))
    assert p[0][0] == e and p[0][1] == i and p[0][5] > 0.999
    ea, au, c, va, ma = consultar(tx, "SELECT ea.id_embedding_audio, ea.id_audio, aa.id_cancion, ea.vector_embedding::text, ea.id_modelo FROM embedding_audio ea JOIN archivo_audio aa USING (id_audio) LIMIT 1")[0]
    a = ejecutar(tx, "SELECT * FROM fn_buscar_audio_similar(%s::vector, %s::smallint, 5)", (va, ma))
    assert a[0][2] == c and a[0][5] > 0.999
    sin = ejecutar(tx, "SELECT * FROM fn_buscar_audio_similar(%s::vector, %s::smallint, 5, %s)", (va, ma, c))
    assert all(r[2] != c for r in sin)


def test_fn_canciones_por_idioma_y_fechas(tx):
    # Rango construido a partir de datos reales: ±1 año alrededor de un álbum que tenga letra en español
    fecha = escalar(tx, """SELECT al.fecha_lanzamiento FROM letra l JOIN idioma i USING (id_idioma)
                             JOIN album_cancion ac ON ac.id_cancion=l.id_cancion JOIN album al USING (id_album)
                            WHERE i.codigo_iso='es' ORDER BY al.fecha_lanzamiento LIMIT 1""")
    desde, hasta = f"{fecha.year - 1}-01-01", f"{fecha.year + 1}-12-31"
    filas = ejecutar(tx, "SELECT * FROM fn_canciones_por_idioma_y_fechas('es', %s, %s, 100)", (desde, hasta))
    assert filas
    for idc, _, _, _, f, idioma in filas:
        assert idioma == "Español" and desde <= str(f) <= hasta
    total = ejecutar(tx, "SELECT count(*) FROM fn_canciones_por_idioma_y_fechas('es', NULL, NULL, 1000)")[0][0]
    assert total >= len(filas)
    assert ejecutar(tx, "SELECT count(*) FROM fn_canciones_por_idioma_y_fechas('es', '1900-01-01', '1900-12-31', 10)")[0][0] == 0
    assert ejecutar(tx, "SELECT count(*) FROM fn_canciones_por_idioma_y_fechas('zz', NULL, NULL, 10)")[0][0] == 0


def test_fn_recomendar_excluye_escuchadas_y_ordena(tx):
    u = escalar(tx, "SELECT id_usuario FROM interaccion_usuario WHERE completada GROUP BY 1 ORDER BY count(*) DESC LIMIT 1")
    filas = ejecutar(tx, "SELECT * FROM fn_recomendar_canciones(%s, 8)", (u,))
    assert 0 < len(filas) <= 8
    puntajes = [f[3] for f in filas]
    assert puntajes == sorted(puntajes, reverse=True)
    escuchadas = {c for (c,) in consultar(tx, "SELECT id_cancion FROM interaccion_usuario WHERE id_usuario=%s AND (tipo_interaccion='me_gusta' OR (tipo_interaccion='reproduccion' AND completada))", (u,))}
    assert not ({f[0] for f in filas} & escuchadas)
    assert all(f[4] for f in filas)


def test_fn_recomendar_usuario_sin_historial_usa_preferencias(tx):
    ejecutar(tx, "INSERT INTO usuario (nombre,email) VALUES ('Nuevo','nuevo@x.com')")
    u = escalar(tx, "SELECT max(id_usuario) FROM usuario")
    g = escalar(tx, "SELECT min(id_genero) FROM genero")
    ejecutar(tx, "INSERT INTO preferencia_genero (id_usuario,id_genero,peso) VALUES (%s,%s,1)", (u, g))
    filas = ejecutar(tx, "SELECT * FROM fn_recomendar_canciones(%s, 5)", (u,))
    assert len(filas) == 5 and filas[0][4] in ("por un género que prefieres", "popular entre los usuarios")
    top = filas[0][0]
    assert escalar(tx, "SELECT count(*) FROM cancion_genero WHERE id_cancion=%s AND id_genero=%s", (top, g)) == 1


def test_estadisticas_coinciden_con_consulta_manual(tx):
    top = ejecutar(tx, "SELECT * FROM fn_top_canciones(NULL, NULL, 3)")
    manual = ejecutar(tx, "SELECT id_cancion, count(*) FROM interaccion_usuario WHERE tipo_interaccion='reproduccion' GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 3")
    assert [t[3] for t in top] == [m[1] for m in manual]
    recortado = ejecutar(tx, "SELECT sum(reproducciones) FROM fn_top_canciones('2100-01-01', NULL, 50)")[0][0]
    assert recortado is None
    gen = ejecutar(tx, "SELECT * FROM fn_estadisticas_genero(NULL, NULL)")
    assert gen and all(0 <= (g[4] or 0) <= 1 for g in gen)
    assert ejecutar(tx, "SELECT count(*) FROM fn_top_artistas(NULL, NULL, 5)")[0][0] == 5


def test_fn_metricas_rag(tx):
    c = escalar(tx, "SELECT min(id_cancion) FROM cancion")
    for modelo_llm, recall in (("llm-a", 0.5), ("llm-a", 1.0), ("llm-b", 0.2)):
        ejecutar(tx, "INSERT INTO consulta (texto_pregunta,tipo_consulta) VALUES ('q','texto')")
        idc = escalar(tx, "SELECT max(id_consulta) FROM consulta")
        ejecutar(tx, "INSERT INTO respuesta_rag (id_consulta,texto_respuesta,modelo_llm,tiempo_respuesta_ms) VALUES (%s,'r',%s,100)", (idc, modelo_llm))
        r = escalar(tx, "SELECT max(id_respuesta) FROM respuesta_rag")
        ejecutar(tx, "INSERT INTO evaluacion_rag (id_respuesta,context_recall,modelo_evaluacion) VALUES (%s,%s,'t')", (r, recall))
    filas = {f[0]: f for f in ejecutar(tx, "SELECT * FROM fn_metricas_rag(NULL, NULL, NULL)")}
    assert filas["llm-a"][1] == 2 and float(filas["llm-a"][5]) == 0.75 and float(filas["llm-b"][5]) == 0.2


def test_procedimientos_de_lista(tx):
    ejecutar(tx, "INSERT INTO usuario (nombre,email) VALUES ('L','l@x.com')")
    u = escalar(tx, "SELECT max(id_usuario) FROM usuario")
    ejecutar(tx, "INSERT INTO lista_reproduccion (id_usuario,nombre) VALUES (%s,'mia')", (u,))
    lista = escalar(tx, "SELECT max(id_lista) FROM lista_reproduccion")
    cs = [c for (c,) in consultar(tx, "SELECT id_cancion FROM cancion ORDER BY 1 LIMIT 4")]
    for c in cs:
        ejecutar(tx, "CALL sp_agregar_cancion_lista(%s,%s)", (lista, c))
    orden = lambda: [c for (c,) in consultar(tx, "SELECT id_cancion FROM lista_cancion WHERE id_lista=%s ORDER BY posicion", (lista,))]
    assert orden() == cs
    ejecutar(tx, "CALL sp_mover_cancion_lista(%s,%s,1)", (lista, cs[3]))
    assert orden() == [cs[3], cs[0], cs[1], cs[2]]
    ejecutar(tx, "CALL sp_mover_cancion_lista(%s,%s,99)", (lista, cs[3]))
    assert orden() == [cs[0], cs[1], cs[2], cs[3]]
    tx.commit()  # el UNIQUE diferible se valida al confirmar: no debe fallar
    with pytest.raises(psycopg2.errors.RaiseException):
        ejecutar(tx, "CALL sp_agregar_cancion_lista(-1,%s)", (cs[0],))
