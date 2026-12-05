-- =====================================================================
-- 04 · Funciones y procedimientos
-- Cada función corresponde a un requisito funcional (RF) del proyecto.
-- Similitud = 1 - distancia coseno (operador <=>), igual que en el proyecto original.
-- =====================================================================

-- ---------------------------------------------------------------------
-- RF-01 · Canciones por idioma y rango de fechas de lanzamiento (SQL clásico)
-- p_desde / p_hasta NULL = sin límite (histórico).
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_canciones_por_idioma_y_fechas(
  p_codigo_iso VARCHAR,
  p_desde      DATE    DEFAULT NULL,
  p_hasta      DATE    DEFAULT NULL,
  p_limite     INTEGER DEFAULT 50
) RETURNS TABLE (
  id_cancion BIGINT, titulo VARCHAR, artistas TEXT, album VARCHAR,
  fecha_lanzamiento DATE, idioma VARCHAR
) LANGUAGE sql STABLE AS $$
  SELECT DISTINCT ON (c.id_cancion)
         c.id_cancion, c.titulo,
         (SELECT string_agg(a.nombre_artistico, ', ' ORDER BY a.nombre_artistico)
            FROM cancion_artista ca JOIN artista a ON a.id_artista = ca.id_artista
           WHERE ca.id_cancion = c.id_cancion AND ca.rol = 'principal'),
         al.titulo, al.fecha_lanzamiento, i.nombre
    FROM letra l
    JOIN idioma i        ON i.id_idioma = l.id_idioma
    JOIN cancion c       ON c.id_cancion = l.id_cancion
    JOIN album_cancion ac ON ac.id_cancion = c.id_cancion
    JOIN album al        ON al.id_album = ac.id_album
   WHERE i.codigo_iso = p_codigo_iso
     AND (p_desde IS NULL OR al.fecha_lanzamiento >= p_desde)
     AND (p_hasta IS NULL OR al.fecha_lanzamiento <= p_hasta)
   ORDER BY c.id_cancion, al.fecha_lanzamiento
   LIMIT p_limite;
$$;

-- ---------------------------------------------------------------------
-- RF-02 / RF-04 · Búsqueda semántica en letras, con filtros relacionales opcionales
-- Devuelve el mejor fragmento por canción (los coros repetidos no inflan el ranking).
-- Sin filtros usa el índice HNSW con sobremuestreo; con filtros hace un barrido
-- exacto sobre el subconjunto filtrado (siempre correcto, sin depender del índice).
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_buscar_fragmentos(
  p_vector         VECTOR(384),
  p_id_modelo      SMALLINT,
  p_id_estrategia  SMALLINT DEFAULT NULL,
  p_k              INTEGER  DEFAULT 5,
  p_codigo_iso     VARCHAR  DEFAULT NULL,
  p_id_genero      INTEGER  DEFAULT NULL,
  p_id_artista     INTEGER  DEFAULT NULL,
  p_excluir_genero BOOLEAN  DEFAULT FALSE
) RETURNS TABLE (
  id_embedding_texto BIGINT, id_fragmento BIGINT, id_cancion BIGINT,
  titulo VARCHAR, artistas TEXT, texto_fragmento TEXT, similitud DOUBLE PRECISION
) LANGUAGE plpgsql STABLE AS $$
DECLARE
  v_filtrado BOOLEAN := (p_codigo_iso IS NOT NULL OR p_id_genero IS NOT NULL OR p_id_artista IS NOT NULL);
  v_cand     INTEGER := LEAST(GREATEST(p_k * 30, 100), 1000);
BEGIN
  IF NOT v_filtrado THEN
    BEGIN
      PERFORM set_config('hnsw.ef_search', v_cand::text, true);
    EXCEPTION WHEN OTHERS THEN NULL;   -- parámetro no disponible: se usa el valor por defecto
    END;
    RETURN QUERY
    WITH cand AS (
      SELECT et.id_embedding_texto AS id_emb, et.id_fragmento AS id_frag,
             (et.vector_embedding <=> p_vector) AS dist
        FROM embedding_texto et
       ORDER BY et.vector_embedding <=> p_vector
       LIMIT v_cand
    ), mejor AS (
      SELECT l.id_cancion AS id_c, cand.id_emb, cand.id_frag, cand.dist,
             ROW_NUMBER() OVER (PARTITION BY l.id_cancion ORDER BY cand.dist) AS rn
        FROM cand
        JOIN embedding_texto et ON et.id_embedding_texto = cand.id_emb
        JOIN fragmento_letra f  ON f.id_fragmento = cand.id_frag
        JOIN letra l            ON l.id_letra = f.id_letra
       WHERE et.id_modelo = p_id_modelo
         AND (p_id_estrategia IS NULL OR f.id_estrategia = p_id_estrategia)
    )
    SELECT m.id_emb, m.id_frag, m.id_c, c.titulo,
           (SELECT string_agg(a.nombre_artistico, ', ' ORDER BY a.nombre_artistico)
              FROM cancion_artista ca JOIN artista a ON a.id_artista = ca.id_artista
             WHERE ca.id_cancion = m.id_c AND ca.rol = 'principal'),
           f.texto_fragmento, (1 - m.dist)::double precision
      FROM mejor m
      JOIN cancion c ON c.id_cancion = m.id_c
      JOIN fragmento_letra f ON f.id_fragmento = m.id_frag
     WHERE m.rn = 1
     ORDER BY m.dist
     LIMIT p_k;
  ELSE
    RETURN QUERY
    WITH cand AS (
      SELECT et.id_embedding_texto AS id_emb, f.id_fragmento AS id_frag, l.id_cancion AS id_c,
             (et.vector_embedding <=> p_vector) AS dist,
             ROW_NUMBER() OVER (PARTITION BY l.id_cancion
                                ORDER BY et.vector_embedding <=> p_vector) AS rn
        FROM embedding_texto et
        JOIN fragmento_letra f ON f.id_fragmento = et.id_fragmento
        JOIN letra l           ON l.id_letra = f.id_letra
        JOIN idioma i          ON i.id_idioma = l.id_idioma
       WHERE et.id_modelo = p_id_modelo
         AND (p_id_estrategia IS NULL OR f.id_estrategia = p_id_estrategia)
         AND (p_codigo_iso IS NULL OR i.codigo_iso = p_codigo_iso)
         AND (p_id_genero IS NULL OR
              EXISTS (SELECT 1 FROM cancion_genero cg
                       WHERE cg.id_cancion = l.id_cancion AND cg.id_genero = p_id_genero)
              <> p_excluir_genero)
         AND (p_id_artista IS NULL OR
              EXISTS (SELECT 1 FROM cancion_artista ca
                       WHERE ca.id_cancion = l.id_cancion AND ca.id_artista = p_id_artista))
    )
    SELECT cand.id_emb, cand.id_frag, cand.id_c, c.titulo,
           (SELECT string_agg(a.nombre_artistico, ', ' ORDER BY a.nombre_artistico)
              FROM cancion_artista ca JOIN artista a ON a.id_artista = ca.id_artista
             WHERE ca.id_cancion = cand.id_c AND ca.rol = 'principal'),
           f.texto_fragmento, (1 - cand.dist)::double precision
      FROM cand
      JOIN cancion c ON c.id_cancion = cand.id_c
      JOIN fragmento_letra f ON f.id_fragmento = cand.id_frag
     WHERE cand.rn = 1
     ORDER BY cand.dist
     LIMIT p_k;
  END IF;
END;
$$;

-- ---------------------------------------------------------------------
-- RF-03 · Búsqueda de portadas por similitud (vector CLIP de la consulta)
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_buscar_portadas(
  p_vector    VECTOR(512),
  p_id_modelo SMALLINT,
  p_k         INTEGER DEFAULT 5
) RETURNS TABLE (
  id_embedding_imagen BIGINT, id_imagen INTEGER, ruta_archivo VARCHAR,
  descripcion TEXT, albumes TEXT, similitud DOUBLE PRECISION
) LANGUAGE sql STABLE AS $$
  SELECT ei.id_embedding_imagen, im.id_imagen, im.ruta_archivo, im.descripcion,
         (SELECT string_agg(al.titulo, ' | ' ORDER BY al.titulo)
            FROM album_imagen ai JOIN album al ON al.id_album = ai.id_album
           WHERE ai.id_imagen = im.id_imagen),
         (1 - (ei.vector_embedding <=> p_vector))::double precision
    FROM embedding_imagen ei
    JOIN imagen im ON im.id_imagen = ei.id_imagen
   WHERE ei.id_modelo = p_id_modelo
   ORDER BY ei.vector_embedding <=> p_vector
   LIMIT p_k;
$$;

-- ---------------------------------------------------------------------
-- RF-07 · Canciones con audio similar (vector CLAP de la consulta)
-- Devuelve la mejor pista de audio por canción.
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_buscar_audio_similar(
  p_vector            VECTOR(512),
  p_id_modelo         SMALLINT,
  p_k                 INTEGER DEFAULT 5,
  p_excluir_cancion   BIGINT  DEFAULT NULL
) RETURNS TABLE (
  id_embedding_audio BIGINT, id_audio BIGINT, id_cancion BIGINT,
  titulo VARCHAR, artistas TEXT, similitud DOUBLE PRECISION
) LANGUAGE sql STABLE AS $$
  WITH cand AS (
    SELECT ea.id_embedding_audio AS id_emb, aa.id_audio AS id_aud, aa.id_cancion AS id_c,
           (ea.vector_embedding <=> p_vector) AS dist,
           ROW_NUMBER() OVER (PARTITION BY aa.id_cancion
                              ORDER BY ea.vector_embedding <=> p_vector) AS rn
      FROM embedding_audio ea
      JOIN archivo_audio aa ON aa.id_audio = ea.id_audio
     WHERE ea.id_modelo = p_id_modelo
       AND (p_excluir_cancion IS NULL OR aa.id_cancion <> p_excluir_cancion)
  )
  SELECT cand.id_emb, cand.id_aud, cand.id_c, c.titulo,
         (SELECT string_agg(a.nombre_artistico, ', ' ORDER BY a.nombre_artistico)
            FROM cancion_artista ca JOIN artista a ON a.id_artista = ca.id_artista
           WHERE ca.id_cancion = cand.id_c AND ca.rol = 'principal'),
         (1 - cand.dist)::double precision
    FROM cand JOIN cancion c ON c.id_cancion = cand.id_c
   WHERE cand.rn = 1
   ORDER BY cand.dist
   LIMIT p_k;
$$;

-- ---------------------------------------------------------------------
-- RF-08 · Recomendación personalizada (salida calculada, sin tabla propia)
-- puntaje = 0.45·preferencias + 0.40·afinidad de audio + 0.15·popularidad.
-- Si el usuario no tiene historial de audio, el peso de audio se reparte.
-- Excluye canciones que el usuario ya reprodujo hasta el final o marcó "me gusta".
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_recomendar_canciones(
  p_id_usuario BIGINT,
  p_k          INTEGER  DEFAULT 10,
  p_id_modelo_audio SMALLINT DEFAULT NULL
) RETURNS TABLE (
  id_cancion BIGINT, titulo VARCHAR, artistas TEXT,
  puntaje DOUBLE PRECISION, motivo TEXT
) LANGUAGE plpgsql STABLE AS $$
DECLARE
  v_modelo   SMALLINT;
  v_centroide VECTOR(512);
BEGIN
  v_modelo := COALESCE(p_id_modelo_audio,
    (SELECT m.id_modelo FROM modelo_embedding m
      WHERE m.modalidad = 'audio'
        AND EXISTS (SELECT 1 FROM embedding_audio ea WHERE ea.id_modelo = m.id_modelo)
      ORDER BY m.id_modelo DESC LIMIT 1));

  SELECT avg(ea.vector_embedding) INTO v_centroide
    FROM interaccion_usuario iu
    JOIN archivo_audio aa ON aa.id_cancion = iu.id_cancion
    JOIN embedding_audio ea ON ea.id_audio = aa.id_audio AND ea.id_modelo = v_modelo
   WHERE iu.id_usuario = p_id_usuario
     AND (iu.tipo_interaccion = 'me_gusta'
          OR (iu.tipo_interaccion = 'reproduccion' AND iu.completada));

  RETURN QUERY
  WITH escuchadas AS (
    SELECT DISTINCT iu.id_cancion AS id_c FROM interaccion_usuario iu
     WHERE iu.id_usuario = p_id_usuario
       AND (iu.tipo_interaccion = 'me_gusta'
            OR (iu.tipo_interaccion = 'reproduccion' AND iu.completada))
  ), pref AS (
    SELECT c.id_cancion AS id_c,
           COALESCE((SELECT max(pg.peso) FROM cancion_genero cg
                      JOIN preferencia_genero pg ON pg.id_genero = cg.id_genero AND pg.id_usuario = p_id_usuario
                     WHERE cg.id_cancion = c.id_cancion), 0)::double precision AS s_gen,
           COALESCE((SELECT max(pa.peso) FROM cancion_artista ca
                      JOIN preferencia_artista pa ON pa.id_artista = ca.id_artista AND pa.id_usuario = p_id_usuario
                     WHERE ca.id_cancion = c.id_cancion), 0)::double precision AS s_art,
           COALESCE((SELECT max(pt.peso) FROM cancion_tema ct
                      JOIN preferencia_tema pt ON pt.id_tema = ct.id_tema AND pt.id_usuario = p_id_usuario
                     WHERE ct.id_cancion = c.id_cancion), 0)::double precision AS s_tem
      FROM cancion c
     WHERE NOT EXISTS (SELECT 1 FROM escuchadas e WHERE e.id_c = c.id_cancion)
  ), audio AS (
    SELECT aa.id_cancion AS id_c, max(1 - (ea.vector_embedding <=> v_centroide))::double precision AS s_aud
      FROM embedding_audio ea JOIN archivo_audio aa ON aa.id_audio = ea.id_audio
     WHERE v_centroide IS NOT NULL AND ea.id_modelo = v_modelo
     GROUP BY aa.id_cancion
  ), pop AS (
    SELECT iu.id_cancion AS id_c, count(*)::double precision AS n
      FROM interaccion_usuario iu WHERE iu.tipo_interaccion = 'reproduccion'
     GROUP BY iu.id_cancion
  ), base AS (
    SELECT p.id_c, p.s_gen, p.s_art, p.s_tem,
           (p.s_gen + p.s_art + p.s_tem) / 3.0 AS s_pref,
           GREATEST(COALESCE(a.s_aud, 0), 0) AS s_aud,
           COALESCE(po.n, 0) / NULLIF(max(COALESCE(po.n, 0)) OVER (), 0) AS s_pop,
           (v_centroide IS NOT NULL) AS hay_audio
      FROM pref p LEFT JOIN audio a ON a.id_c = p.id_c LEFT JOIN pop po ON po.id_c = p.id_c
  )
  SELECT b.id_c, c.titulo,
         (SELECT string_agg(ar.nombre_artistico, ', ' ORDER BY ar.nombre_artistico)
            FROM cancion_artista ca JOIN artista ar ON ar.id_artista = ca.id_artista
           WHERE ca.id_cancion = b.id_c AND ca.rol = 'principal'),
         (CASE WHEN b.hay_audio
               THEN 0.45 * b.s_pref + 0.40 * b.s_aud + 0.15 * COALESCE(b.s_pop, 0)
               ELSE 0.85 * b.s_pref + 0.15 * COALESCE(b.s_pop, 0) END)::double precision,
         CASE
           WHEN b.s_art >= GREATEST(b.s_gen, b.s_tem) AND b.s_art > 0 THEN 'por un artista que te gusta'
           WHEN b.s_gen >= b.s_tem AND b.s_gen > 0 THEN 'por un género que prefieres'
           WHEN b.s_tem > 0 THEN 'por un tema que prefieres'
           WHEN b.hay_audio AND b.s_aud > 0 THEN 'suena parecido a lo que has escuchado'
           ELSE 'popular entre los usuarios'
         END
    FROM base b JOIN cancion c ON c.id_cancion = b.id_c
   ORDER BY 4 DESC, c.titulo
   LIMIT p_k;
END;
$$;

-- ---------------------------------------------------------------------
-- RF-06 · Métricas de calidad del RAG por modelo LLM y periodo
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_metricas_rag(
  p_desde      TIMESTAMP DEFAULT NULL,
  p_hasta      TIMESTAMP DEFAULT NULL,
  p_modelo_llm VARCHAR   DEFAULT NULL
) RETURNS TABLE (
  modelo_llm VARCHAR, n_respuestas BIGINT, n_evaluadas BIGINT,
  faithfulness NUMERIC, answer_relevancy NUMERIC,
  context_recall NUMERIC, context_precision NUMERIC, tiempo_medio_ms NUMERIC
) LANGUAGE sql STABLE AS $$
  SELECT r.modelo_llm, count(*), count(e.id_evaluacion),
         round(avg(e.faithfulness), 3), round(avg(e.answer_relevancy), 3),
         round(avg(e.context_recall), 3), round(avg(e.context_precision), 3),
         round(avg(r.tiempo_respuesta_ms), 1)
    FROM respuesta_rag r
    LEFT JOIN evaluacion_rag e ON e.id_respuesta = r.id_respuesta
   WHERE (p_desde IS NULL OR r.fecha_generacion >= p_desde)
     AND (p_hasta IS NULL OR r.fecha_generacion <= p_hasta)
     AND (p_modelo_llm IS NULL OR r.modelo_llm = p_modelo_llm)
   GROUP BY r.modelo_llm
   ORDER BY r.modelo_llm;
$$;

-- ---------------------------------------------------------------------
-- Estadísticas musicales (histórico si p_desde/p_hasta son NULL)
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_top_canciones(
  p_desde TIMESTAMP DEFAULT NULL, p_hasta TIMESTAMP DEFAULT NULL, p_limite INTEGER DEFAULT 10
) RETURNS TABLE (
  id_cancion BIGINT, titulo VARCHAR, artistas TEXT,
  reproducciones BIGINT, completadas BIGINT, segundos_escuchados BIGINT, oyentes_unicos BIGINT
) LANGUAGE sql STABLE AS $$
  SELECT c.id_cancion, c.titulo,
         (SELECT string_agg(a.nombre_artistico, ', ' ORDER BY a.nombre_artistico)
            FROM cancion_artista ca JOIN artista a ON a.id_artista = ca.id_artista
           WHERE ca.id_cancion = c.id_cancion AND ca.rol = 'principal'),
         count(*), count(*) FILTER (WHERE iu.completada),
         COALESCE(sum(iu.duracion_escuchada_segundos), 0)::bigint,
         count(DISTINCT iu.id_usuario)
    FROM interaccion_usuario iu JOIN cancion c ON c.id_cancion = iu.id_cancion
   WHERE iu.tipo_interaccion = 'reproduccion'
     AND (p_desde IS NULL OR iu.fecha_hora >= p_desde)
     AND (p_hasta IS NULL OR iu.fecha_hora <= p_hasta)
   GROUP BY c.id_cancion, c.titulo
   ORDER BY count(*) DESC, c.titulo
   LIMIT p_limite;
$$;

CREATE OR REPLACE FUNCTION fn_top_artistas(
  p_desde TIMESTAMP DEFAULT NULL, p_hasta TIMESTAMP DEFAULT NULL, p_limite INTEGER DEFAULT 10
) RETURNS TABLE (
  id_artista INTEGER, artista VARCHAR, reproducciones BIGINT, oyentes_unicos BIGINT,
  canciones_distintas BIGINT
) LANGUAGE sql STABLE AS $$
  SELECT a.id_artista, a.nombre_artistico, count(*), count(DISTINCT iu.id_usuario),
         count(DISTINCT iu.id_cancion)
    FROM interaccion_usuario iu
    JOIN cancion_artista ca ON ca.id_cancion = iu.id_cancion AND ca.rol = 'principal'
    JOIN artista a ON a.id_artista = ca.id_artista
   WHERE iu.tipo_interaccion = 'reproduccion'
     AND (p_desde IS NULL OR iu.fecha_hora >= p_desde)
     AND (p_hasta IS NULL OR iu.fecha_hora <= p_hasta)
   GROUP BY a.id_artista, a.nombre_artistico
   ORDER BY count(*) DESC, a.nombre_artistico
   LIMIT p_limite;
$$;

CREATE OR REPLACE FUNCTION fn_estadisticas_genero(
  p_desde TIMESTAMP DEFAULT NULL, p_hasta TIMESTAMP DEFAULT NULL
) RETURNS TABLE (
  id_genero INTEGER, genero VARCHAR, reproducciones BIGINT, oyentes_unicos BIGINT,
  tasa_completado NUMERIC, me_gusta BIGINT
) LANGUAGE sql STABLE AS $$
  SELECT g.id_genero, g.nombre,
         count(*) FILTER (WHERE iu.tipo_interaccion = 'reproduccion'),
         count(DISTINCT iu.id_usuario) FILTER (WHERE iu.tipo_interaccion = 'reproduccion'),
         round(count(*) FILTER (WHERE iu.completada)::numeric
               / NULLIF(count(*) FILTER (WHERE iu.tipo_interaccion = 'reproduccion'), 0), 3),
         count(*) FILTER (WHERE iu.tipo_interaccion = 'me_gusta')
    FROM interaccion_usuario iu
    JOIN cancion_genero cg ON cg.id_cancion = iu.id_cancion
    JOIN genero g ON g.id_genero = cg.id_genero
   WHERE (p_desde IS NULL OR iu.fecha_hora >= p_desde)
     AND (p_hasta IS NULL OR iu.fecha_hora <= p_hasta)
   GROUP BY g.id_genero, g.nombre
   ORDER BY 3 DESC, g.nombre;
$$;

-- ---------------------------------------------------------------------
-- Procedimientos para listas de reproducción
-- ---------------------------------------------------------------------
CREATE OR REPLACE PROCEDURE sp_agregar_cancion_lista(p_id_lista BIGINT, p_id_cancion BIGINT)
LANGUAGE plpgsql AS $$
DECLARE v_pos INTEGER;
BEGIN
  PERFORM 1 FROM lista_reproduccion WHERE id_lista = p_id_lista FOR UPDATE;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'La lista % no existe', p_id_lista;
  END IF;
  SELECT COALESCE(max(posicion), 0) + 1 INTO v_pos FROM lista_cancion WHERE id_lista = p_id_lista;
  INSERT INTO lista_cancion (id_lista, id_cancion, posicion) VALUES (p_id_lista, p_id_cancion, v_pos);
END;
$$;

CREATE OR REPLACE PROCEDURE sp_mover_cancion_lista(
  p_id_lista BIGINT, p_id_cancion BIGINT, p_nueva_posicion INTEGER
) LANGUAGE plpgsql AS $$
DECLARE v_actual INTEGER; v_max INTEGER; v_nueva INTEGER;
BEGIN
  PERFORM 1 FROM lista_reproduccion WHERE id_lista = p_id_lista FOR UPDATE;
  SELECT posicion INTO v_actual FROM lista_cancion
   WHERE id_lista = p_id_lista AND id_cancion = p_id_cancion;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'La canción % no está en la lista %', p_id_cancion, p_id_lista;
  END IF;
  SELECT max(posicion) INTO v_max FROM lista_cancion WHERE id_lista = p_id_lista;
  v_nueva := LEAST(GREATEST(p_nueva_posicion, 1), v_max);
  IF v_nueva < v_actual THEN
    UPDATE lista_cancion SET posicion = posicion + 1
     WHERE id_lista = p_id_lista AND posicion >= v_nueva AND posicion < v_actual;
  ELSIF v_nueva > v_actual THEN
    UPDATE lista_cancion SET posicion = posicion - 1
     WHERE id_lista = p_id_lista AND posicion > v_actual AND posicion <= v_nueva;
  END IF;
  UPDATE lista_cancion SET posicion = v_nueva
   WHERE id_lista = p_id_lista AND id_cancion = p_id_cancion;
END;
$$;
