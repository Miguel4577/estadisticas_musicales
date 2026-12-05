-- =====================================================================
-- 06 · Semillas de catálogos técnicos (idempotente)
-- Modelos de embeddings reales y sintéticos + estrategias de chunking.
-- Los umbrales y tamaños son valores iniciales: ver scripts de experimento.
-- =====================================================================
INSERT INTO modelo_embedding (nombre, version, modalidad, dimension, es_sintetico) VALUES
  ('paraphrase-multilingual-MiniLM-L12-v2', '1', 'texto', 384, FALSE),
  ('openai/clip-vit-base-patch32',          '1', 'clip',  512, FALSE),
  ('laion/clap-htsat-unfused',              '1', 'audio', 512, FALSE),
  ('sintetico-hash-texto-384',              '1', 'texto', 384, TRUE),
  ('sintetico-clip-512',                    '1', 'clip',  512, TRUE),
  ('sintetico-audio-512',                   '1', 'audio', 512, TRUE)
ON CONFLICT (nombre, version) DO NOTHING;

INSERT INTO estrategia_chunking (nombre, parametros, descripcion) VALUES
  ('fixed_size',  '{"chunk_size_tokens": 64, "overlap_tokens": 16}'::jsonb,
   'Ventanas de 64 tokens (≈ palabras) con solape de 16, ignorando versos.'),
  ('verse_aware', '{"max_lineas": 4, "overlap_lineas": 1}'::jsonb,
   'Grupos de 4 líneas con solape de 1, respetando los saltos de verso.'),
  ('semantic',    '{"umbral_coseno": 0.78, "min_lineas": 2, "max_lineas": 8}'::jsonb,
   'Corta cuando la similitud coseno entre el grupo actual y la línea siguiente baja del umbral.')
ON CONFLICT (nombre) DO NOTHING;
