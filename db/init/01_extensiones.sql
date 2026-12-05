-- =====================================================================
-- 01 · Extensiones
-- Music Statistics · buscador musical híbrido relacional-vectorial
-- Requiere: PostgreSQL 15+ (se usa ON DELETE SET NULL (columna)) y pgvector 0.5+ (HNSW).
-- Neon y la imagen pgvector/pgvector:pg16 cumplen ambos requisitos.
-- =====================================================================
CREATE EXTENSION IF NOT EXISTS vector;
