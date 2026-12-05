-- =====================================================================
-- 03 · Índices
-- Los UNIQUE/PK ya crean sus propios índices; aquí van FK sin cobertura,
-- filtros frecuentes e índices vectoriales HNSW (distancia coseno).
-- =====================================================================
-- Catálogo
CREATE INDEX idx_artista_pais            ON artista (id_pais);
CREATE INDEX idx_album_sello             ON album (id_sello);
CREATE INDEX idx_album_fecha             ON album (fecha_lanzamiento);
CREATE INDEX idx_cancion_fecha           ON cancion (fecha_lanzamiento);
CREATE INDEX idx_audio_cancion           ON archivo_audio (id_cancion);
CREATE INDEX idx_cancion_artista_artista ON cancion_artista (id_artista);
CREATE INDEX idx_album_cancion_cancion   ON album_cancion (id_cancion);
CREATE INDEX idx_cancion_genero_genero   ON cancion_genero (id_genero);
CREATE INDEX idx_cancion_tema_tema       ON cancion_tema (id_tema);
CREATE INDEX idx_album_imagen_imagen     ON album_imagen (id_imagen);
-- Letras y fragmentos
CREATE INDEX idx_letra_cancion           ON letra (id_cancion);
CREATE INDEX idx_letra_idioma            ON letra (id_idioma);
CREATE INDEX idx_fragmento_estrategia    ON fragmento_letra (id_estrategia);
CREATE INDEX idx_embedding_texto_modelo  ON embedding_texto (id_modelo);
CREATE INDEX idx_embedding_imagen_modelo ON embedding_imagen (id_modelo);
CREATE INDEX idx_embedding_audio_modelo  ON embedding_audio (id_modelo);
-- Usuario
CREATE INDEX idx_pref_genero_genero      ON preferencia_genero (id_genero);
CREATE INDEX idx_pref_artista_artista    ON preferencia_artista (id_artista);
CREATE INDEX idx_pref_tema_tema          ON preferencia_tema (id_tema);
CREATE INDEX idx_lista_usuario           ON lista_reproduccion (id_usuario);
CREATE INDEX idx_lista_cancion_cancion   ON lista_cancion (id_cancion);
CREATE INDEX idx_interaccion_usuario_fecha ON interaccion_usuario (id_usuario, fecha_hora);
CREATE INDEX idx_interaccion_cancion     ON interaccion_usuario (id_cancion, tipo_interaccion);
CREATE INDEX idx_interaccion_fecha       ON interaccion_usuario (fecha_hora);
CREATE INDEX idx_interaccion_resultado   ON interaccion_usuario (id_resultado) WHERE id_resultado IS NOT NULL;
-- RAG
CREATE INDEX idx_pregunta_idioma         ON pregunta_evaluacion (id_idioma) WHERE id_idioma IS NOT NULL;
CREATE INDEX idx_consulta_estrategia     ON consulta (id_estrategia) WHERE id_estrategia IS NOT NULL;
CREATE INDEX idx_ect_modelo              ON embedding_consulta_texto (id_modelo);
CREATE INDEX idx_ecc_modelo              ON embedding_consulta_clip (id_modelo);
CREATE INDEX idx_eca_modelo              ON embedding_consulta_audio (id_modelo);
-- Cubren las FK de resultado_busqueda hacia los embeddings (acelera el ON DELETE SET NULL)
CREATE INDEX idx_resultado_emb_texto     ON resultado_busqueda (id_embedding_texto, id_fragmento) WHERE id_embedding_texto IS NOT NULL;
CREATE INDEX idx_resultado_emb_imagen    ON resultado_busqueda (id_embedding_imagen, id_imagen)   WHERE id_embedding_imagen IS NOT NULL;
CREATE INDEX idx_resultado_emb_audio     ON resultado_busqueda (id_embedding_audio)                WHERE id_embedding_audio IS NOT NULL;
CREATE INDEX idx_consulta_usuario        ON consulta (id_usuario);
CREATE INDEX idx_consulta_fecha          ON consulta (fecha_consulta);
CREATE INDEX idx_consulta_pregunta       ON consulta (id_pregunta) WHERE id_pregunta IS NOT NULL;
CREATE INDEX idx_resultado_fragmento     ON resultado_busqueda (id_fragmento) WHERE id_fragmento IS NOT NULL;
CREATE INDEX idx_resultado_imagen        ON resultado_busqueda (id_imagen)    WHERE id_imagen IS NOT NULL;
CREATE INDEX idx_resultado_cancion       ON resultado_busqueda (id_cancion)   WHERE id_cancion IS NOT NULL;
CREATE INDEX idx_respuesta_consulta      ON respuesta_rag (id_consulta);
CREATE INDEX idx_respuesta_contexto_res  ON respuesta_contexto (id_resultado);
CREATE INDEX idx_pec_cancion             ON pregunta_evaluacion_cancion (id_cancion);

-- Índices vectoriales HNSW con distancia coseno (operador <=>).
-- Un índice por espacio de embeddings. Los vectores de consulta no se indexan:
-- solo se leen por id_consulta.
CREATE INDEX idx_hnsw_embedding_texto  ON embedding_texto
  USING hnsw (vector_embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_hnsw_embedding_imagen ON embedding_imagen
  USING hnsw (vector_embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_hnsw_embedding_audio  ON embedding_audio
  USING hnsw (vector_embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
