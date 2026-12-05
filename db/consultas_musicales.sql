-- =====================================================================
-- Consultas SQL por requisito · Music Statistics
-- Mismo patrón del documento "CONSULTAS SQL" del proyecto original: cada requisito
-- tiene su consulta, y las estadísticas vienen en dos variantes:
--   (a) HISTÓRICO        → sin filtro de fechas (NULL)
--   (b) POR RANGO        → entre dos fechas (cambia los literales)
-- Se ejecuta con:  psql "$DATABASE_URL" -f db/consultas_musicales.sql
-- Los vectores de ejemplo se toman de embeddings ya guardados; en la aplicación los
-- calcula src/music_stats/busqueda.py con el modelo correspondiente.
-- =====================================================================
\pset pager off
\echo '=== RF-01 · Canciones por idioma y rango de fechas de lanzamiento (SQL clásico) ==='
\echo '--- (a) histórico: todas las canciones con letra en español'
SELECT * FROM fn_canciones_por_idioma_y_fechas('es', NULL, NULL, 5);
\echo '--- (b) por rango: español, álbumes lanzados entre 1990 y 2010'
SELECT * FROM fn_canciones_por_idioma_y_fechas('es', '1990-01-01', '2010-12-31', 5);

\echo '=== RF-02 · Búsqueda semántica en letras (vector de la consulta en el espacio de texto) ==='
SELECT id_cancion, titulo, artistas, round(similitud::numeric, 3) AS similitud, left(replace(texto_fragmento, E'\n', ' / '), 70) AS fragmento
  FROM fn_buscar_fragmentos(
         (SELECT vector_embedding FROM embedding_texto ORDER BY id_embedding_texto LIMIT 1),
         (SELECT id_modelo FROM embedding_texto ORDER BY id_embedding_texto LIMIT 1),
         (SELECT id_estrategia FROM estrategia_chunking WHERE nombre = 'verse_aware'), 5);

\echo '=== RF-04 · Búsqueda híbrida: semántica + filtros relacionales ==='
\echo '--- idioma = es y género = Rock'
SELECT id_cancion, titulo, artistas, round(similitud::numeric, 3) AS similitud
  FROM fn_buscar_fragmentos(
         (SELECT vector_embedding FROM embedding_texto ORDER BY id_embedding_texto LIMIT 1),
         (SELECT id_modelo FROM embedding_texto ORDER BY id_embedding_texto LIMIT 1),
         NULL, 5, 'es', (SELECT id_genero FROM genero WHERE nombre = 'Rock'));
\echo '--- excluyendo el género Rock ("sin rock")'
SELECT id_cancion, titulo, artistas, round(similitud::numeric, 3) AS similitud
  FROM fn_buscar_fragmentos(
         (SELECT vector_embedding FROM embedding_texto ORDER BY id_embedding_texto LIMIT 1),
         (SELECT id_modelo FROM embedding_texto ORDER BY id_embedding_texto LIMIT 1),
         NULL, 5, NULL, (SELECT id_genero FROM genero WHERE nombre = 'Rock'), NULL, TRUE);

\echo '=== RF-03 · Portadas por similitud (vector CLIP) ==='
SELECT id_imagen, left(descripcion, 60) AS descripcion, round(similitud::numeric, 3) AS similitud
  FROM fn_buscar_portadas(
         (SELECT vector_embedding FROM embedding_imagen ORDER BY id_embedding_imagen LIMIT 1),
         (SELECT id_modelo FROM embedding_imagen ORDER BY id_embedding_imagen LIMIT 1), 5);

\echo '=== RF-07 · Canciones con audio similar (vector CLAP) ==='
SELECT id_cancion, titulo, artistas, round(similitud::numeric, 3) AS similitud
  FROM fn_buscar_audio_similar(
         (SELECT vector_embedding FROM embedding_audio ORDER BY id_embedding_audio LIMIT 1),
         (SELECT id_modelo FROM embedding_audio ORDER BY id_embedding_audio LIMIT 1), 5,
         (SELECT aa.id_cancion FROM embedding_audio ea JOIN archivo_audio aa USING (id_audio) ORDER BY ea.id_embedding_audio LIMIT 1));

\echo '=== RF-08 · Recomendaciones para el usuario 1 ==='
SELECT * FROM fn_recomendar_canciones(1, 5);

\echo '=== RF-06 · Métricas de calidad del RAG ==='
\echo '--- (a) histórico, todos los modelos'
SELECT * FROM fn_metricas_rag(NULL, NULL, NULL);
\echo '--- (b) por rango de fechas'
SELECT * FROM fn_metricas_rag(LOCALTIMESTAMP - interval '30 days', LOCALTIMESTAMP, NULL);

-- ---------------------------------------------------------------------
-- ESTADÍSTICAS MUSICALES
-- ---------------------------------------------------------------------
\echo '=== E1 · Canciones más reproducidas ==='
\echo '--- (a) histórico'
SELECT * FROM fn_top_canciones(NULL, NULL, 5);
\echo '--- (b) por rango (año 2026)'
SELECT * FROM fn_top_canciones('2026-01-01', '2026-12-31 23:59:59', 5);

\echo '=== E2 · Artistas más reproducidos ==='
SELECT * FROM fn_top_artistas(NULL, NULL, 5);
SELECT * FROM fn_top_artistas('2026-01-01', '2026-12-31 23:59:59', 5);

\echo '=== E3 · Géneros: reproducciones, oyentes, tasa de completado y "me gusta" ==='
SELECT * FROM fn_estadisticas_genero(NULL, NULL);
SELECT * FROM fn_estadisticas_genero('2026-01-01', '2026-12-31 23:59:59');

\echo '=== E4 · Reproducciones por mes ==='
SELECT date_trunc('month', fecha_hora)::date AS mes, count(*) AS reproducciones,
       count(DISTINCT id_usuario) AS oyentes, round(avg(duracion_escuchada_segundos)) AS segundos_medios
  FROM interaccion_usuario WHERE tipo_interaccion = 'reproduccion'
 GROUP BY 1 ORDER BY 1 DESC LIMIT 12;

\echo '=== E5 · Temas más escuchados (histórico) ==='
SELECT t.nombre AS tema, count(*) AS reproducciones, count(DISTINCT iu.id_usuario) AS oyentes
  FROM interaccion_usuario iu
  JOIN cancion_tema ct ON ct.id_cancion = iu.id_cancion
  JOIN tema t ON t.id_tema = ct.id_tema
 WHERE iu.tipo_interaccion = 'reproduccion'
 GROUP BY t.nombre ORDER BY 2 DESC;

\echo '=== E6 · Idiomas de las letras más escuchadas ==='
SELECT i.nombre AS idioma, count(*) AS reproducciones
  FROM interaccion_usuario iu
  JOIN letra l ON l.id_cancion = iu.id_cancion
  JOIN idioma i ON i.id_idioma = l.id_idioma
 WHERE iu.tipo_interaccion = 'reproduccion'
 GROUP BY i.nombre ORDER BY 2 DESC;

\echo '=== E7 · Usuarios más activos y su género favorito ==='
WITH act AS (
  SELECT id_usuario, count(*) AS reproducciones FROM interaccion_usuario
   WHERE tipo_interaccion = 'reproduccion' GROUP BY 1 ORDER BY 2 DESC LIMIT 5)
SELECT u.nombre, a.reproducciones,
       (SELECT g.nombre FROM interaccion_usuario iu JOIN cancion_genero cg USING (id_cancion) JOIN genero g USING (id_genero)
         WHERE iu.id_usuario = a.id_usuario AND iu.tipo_interaccion = 'reproduccion'
         GROUP BY g.nombre ORDER BY count(*) DESC LIMIT 1) AS genero_favorito
  FROM act a JOIN usuario u USING (id_usuario) ORDER BY a.reproducciones DESC;

\echo '=== E8 · Canciones sin ninguna reproducción ==='
SELECT c.id_cancion, c.titulo FROM cancion c
 WHERE NOT EXISTS (SELECT 1 FROM interaccion_usuario iu WHERE iu.id_cancion = c.id_cancion AND iu.tipo_interaccion = 'reproduccion')
 ORDER BY c.id_cancion LIMIT 5;

\echo '=== E9 · Cuántas escuchas nacieron de una búsqueda (trazabilidad resultado → escucha) ==='
SELECT count(*) FILTER (WHERE id_resultado IS NOT NULL) AS desde_busqueda,
       count(*) AS total_reproducciones,
       round(100.0 * count(*) FILTER (WHERE id_resultado IS NOT NULL) / NULLIF(count(*), 0), 2) AS porcentaje
  FROM interaccion_usuario WHERE tipo_interaccion = 'reproduccion';

-- ---------------------------------------------------------------------
-- INTEGRIDAD RELACIONAL ↔ VECTORIAL Y EVALUACIÓN
-- ---------------------------------------------------------------------
\echo '=== V1 · Cobertura vectorial por modelo (nada debe quedar sin vector) ==='
SELECT 'texto' AS espacio, m.nombre AS modelo,
       (SELECT count(*) FROM fragmento_letra) AS elementos, count(e.*) AS con_vector
  FROM modelo_embedding m LEFT JOIN embedding_texto e ON e.id_modelo = m.id_modelo
 WHERE m.modalidad = 'texto' GROUP BY m.nombre
UNION ALL
SELECT 'imagen', m.nombre, (SELECT count(*) FROM imagen), count(e.*)
  FROM modelo_embedding m LEFT JOIN embedding_imagen e ON e.id_modelo = m.id_modelo
 WHERE m.modalidad = 'clip' GROUP BY m.nombre
UNION ALL
SELECT 'audio', m.nombre, (SELECT count(*) FROM archivo_audio), count(e.*)
  FROM modelo_embedding m LEFT JOIN embedding_audio e ON e.id_modelo = m.id_modelo
 WHERE m.modalidad = 'audio' GROUP BY m.nombre
ORDER BY 1, 2;

\echo '=== V2 · Fragmentos por estrategia de chunking ==='
SELECT ec.nombre AS estrategia, ec.parametros, count(f.*) AS fragmentos,
       round(avg(f.token_fin - f.token_inicio + 1), 1) AS tokens_medios
  FROM estrategia_chunking ec LEFT JOIN fragmento_letra f USING (id_estrategia)
 GROUP BY ec.id_estrategia, ec.nombre, ec.parametros ORDER BY ec.id_estrategia;

\echo '=== V3 · Precisión y recall de contexto por estrategia (evaluaciones guardadas) ==='
SELECT ec.nombre AS estrategia, count(*) AS evaluaciones,
       round(avg(e.context_precision), 3) AS context_precision, round(avg(e.context_recall), 3) AS context_recall
  FROM evaluacion_rag e
  JOIN respuesta_rag r USING (id_respuesta)
  JOIN consulta c USING (id_consulta)
  JOIN estrategia_chunking ec USING (id_estrategia)
 GROUP BY ec.nombre ORDER BY ec.nombre;

\echo '=== V4 · Trazabilidad: de una respuesta al embedding que recuperó cada fragmento ==='
SELECT r.id_respuesta, rc.orden, c.titulo, round(rb.score_similitud::numeric, 3) AS similitud,
       rb.id_embedding_texto, m.nombre AS modelo
  FROM respuesta_rag r
  JOIN respuesta_contexto rc USING (id_respuesta)
  JOIN resultado_busqueda rb USING (id_resultado)
  JOIN fragmento_letra f ON f.id_fragmento = rb.id_fragmento
  JOIN letra l USING (id_letra)
  JOIN cancion c ON c.id_cancion = l.id_cancion
  JOIN embedding_texto et ON et.id_embedding_texto = rb.id_embedding_texto
  JOIN modelo_embedding m ON m.id_modelo = et.id_modelo
 ORDER BY r.id_respuesta DESC, rc.orden LIMIT 5;
