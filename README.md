# Music Statistics · buscador musical híbrido (relacional + vectorial)

Base de datos PostgreSQL con **pgvector** para estadísticas y búsqueda musical: consultas SQL clásicas,
búsqueda semántica en letras, búsqueda de portadas por texto/imagen (CLIP), canciones con audio similar (CLAP),
recomendaciones y un RAG que **guarda la trazabilidad completa** (consulta → vector → resultado → respuesta → contexto → evaluación).

## Qué se probó y qué no (léelo primero)

| Componente | Estado |
|---|---|
| Esquema, restricciones, 12 triggers, funciones y procedimientos | **Probado**: 57 pruebas automáticas en PostgreSQL 16 + pgvector 0.6.0 |
| Ingesta, chunking, búsquedas, router, RAG con plantilla, evaluación, recomendación | **Probado** con el backend sintético (corpus `tiny` y `medio`) |
| `db/consultas_musicales.sql` (20 consultas) | **Probado**: se ejecuta sin errores sobre el corpus `medio` |
| Embeddings **reales** (MiniLM, CLIP, CLAP) | **No probado**: el entorno de desarrollo no podía descargar modelos. El código está escrito, pero la primera ejecución real es tuya |
| Respuestas con **Gemini** y el **agente** (`agent`) | **No probado** (requiere clave y red) |
| `Dockerfile` y `docker-compose.yml` | **No probados** (no había Docker); el YAML se validó sintácticamente |
| Neon | **No probado**; el esquema usa solo funciones estándar de PostgreSQL 15+ y pgvector 0.5+ |

El backend sintético (`EMBEDDING_BACKEND=sintetico`) prueba la **lógica**, no la **calidad semántica**: sus resultados
(p. ej. precisión@5 ≈ 0,93 en `medio`) no predicen los de los modelos reales. Para eso está el experimento de chunking (abajo).

## Arquitectura

```
 archivos (letras .txt · portadas .png · audios .wav · CSV)          ┌───────────────────────────┐
        │  parser + chunking (fixed_size · verse_aware · semantic)   │  PostgreSQL (Neon) +      │
        ▼                                                            │  pgvector                 │
  ingesta ──► tablas relacionales ──► embeddings pendientes ───────► │  embedding_texto  (384)   │
                                       MiniLM · CLIP · CLAP          │  embedding_imagen (512)   │
                                                                     │  embedding_audio  (512)   │
 pregunta ► router de reglas ► búsqueda ► fn_* (SQL/HNSW coseno) ◄───│  + triggers de coherencia │
                        │            └► consulta, vector, resultados └───────────────────────────┘
                        └► (ambigua) agente ReAct · Gemini
           respuesta RAG ► respuesta_rag + respuesta_contexto ► evaluacion_rag ► fn_metricas_rag
```

## Estructura

```
db/init/01..06_*.sql        extensión · esquema (39 tablas) · índices (HNSW) · funciones · triggers · semillas
db/reset.sql                borra el esquema public (solo desarrollo)
db/consultas_musicales.sql  consultas por requisito y estadísticas (histórico / por rango de fechas)
src/music_stats/            config · db · embeddings · chunking · corpus · ingesta · busqueda · router · rag
                            · asistente · recomendar · evaluacion · agente · cli
tests/                      57 pruebas (unidad, SQL, pipeline)
scripts/demo.sh             demostración completa con el backend sintético
referencia/                 originales sin modificar ( sin credenciales)
Dockerfile · docker-compose.yml · .env.example · requirements*.txt
```

## Instalación y ejecución con Docker + Neon

1. **Neon:** crea un proyecto (PostgreSQL 16 o 17). Copia la cadena de conexión **directa** (sin `-pooler`).
2. **Configura:** `cp .env.example .env` y pega `DATABASE_URL`. Deja `EMBEDDING_BACKEND=real` (o `sintetico` para una prueba rápida).
   `GEMINI_API_KEY` es opcional: sin ella, las respuestas usan una plantilla y se registran como `plantilla-sin-llm`.
3. **Construye:** `docker compose build` (la imagen con PyTorch es grande; con `INSTALAR_ML: "false"` queda solo el backend sintético).
4. **Crea el esquema:** `docker compose run --rm app init-db` (añade `--reset` para recrearlo).
5. **Genera e ingesta el corpus sintético:**
   ```
   docker compose run --rm app --perfil medio generate
   docker compose run --rm app --perfil medio ingest      # la 1.ª vez descarga los modelos (caché en el volumen "modelos")
   ```
6. **Usa:**
   ```
   docker compose run --rm app ask "canciones sobre el mar y las olas"
   docker compose run --rm app ask "portadas azules"
   docker compose run --rm app ask "canciones en español entre 1990 y 2010"
   docker compose run --rm app ask "algo parecido" --archivo data/corpus/medio/audios/1.wav
   docker compose run --rm app recommend 7
   docker compose run --rm app stats generos
   docker compose run --rm app evaluate --k 5
   ```

**Sin Neon (Postgres local en Docker):** `docker compose --profile local up -d db-local` y en `.env`
`DATABASE_URL=postgresql://postgres:postgres@db-local:5432/musica`. Ese contenedor crea el esquema solo al arrancar la primera vez
(monta `db/init`), así que **no** ejecutes `init-db` salvo con `--reset`.

**Sin Docker:** Python 3.11+, `pip install -r requirements.txt` (más `requirements-ml.txt` para modelos reales),
`export PYTHONPATH=src` y usa `python -m music_stats ...` con los mismos comandos.

### Perfiles de corpus (todo sintético, sin derechos de autor)

| Perfil | Canciones | Usuarios | Interacciones | Uso |
|---|---|---|---|---|
| `tiny` | 48 | 12 | 300 | pruebas y demo |
| `medio` (por defecto) | 600 | 300 | 18.000 | desarrollo; ≈ 10.000 vectores de texto ≈ 40 MB |
| `grande` | 3.000 | 2.000 | 160.000 | carga; **puede no caber en el plan gratuito de Neon (0,5 GB)** |

El corpus cubre: 4 idiomas (es, en, pt, fr), 11 géneros, 8 temas, coros repetidos (para probar la deduplicación), canciones
instrumentales sin letra, traducciones (una canción con letras en dos idiomas), canciones con varios audios y portadas con
color dominante conocido. Cada canción tiene un **tema principal conocido**, así que las 32 preguntas de evaluación
(8 temas × 4 idiomas) tienen *ground truth* exacto en `pregunta_evaluacion_cancion`.

## Comandos

| Comando | Requisito | Qué hace |
|---|---|---|
| `init-db [--reset]` | — | Ejecuta `db/init/*.sql` |
| `generate` / `ingest` / `embed` | — | Corpus → carga relacional + fragmentos → embeddings que faltan (idempotente) |
| `lang-dates es --desde 1990-01-01 --hasta 2010-12-31` | RF-01 | SQL clásico, sin vectores |
| `search "…" [--idioma --genero --sin-genero --artista --estrategia]` | RF-02 / RF-04 | Semántica; con filtros es híbrida |
| `covers "portada roja"` | RF-03 | Texto → portadas (CLIP) |
| `audio ruta.wav` | RF-07 | Audio → canciones similares (CLAP) |
| `ask "…" [--archivo f]` | RF-05 | Router + búsqueda + respuesta RAG guardada con su contexto |
| `rag-metrics` | RF-06 | Métricas de calidad por modelo y periodo |
| `recommend USUARIO` | RF-08 | Preferencias + historial + similitud de audio |
| `stats canciones|artistas|generos [--desde --hasta]` | — | Estadísticas (histórico o por rango) |
| `evaluate [--estrategia X]` | — | Precision@k, recall@k, MRR y nDCG contra el *ground truth*; guarda `evaluacion_rag` |
| `experiment --umbrales 0.70,0.74,0.78,0.82,0.85` | — | Compara las 3 estrategias **en memoria** y barre el umbral semántico; escribe un CSV |
| `agent "…"` | — | Agente ReAct con Gemini para consultas ambiguas |

## Decisiones que conviene revisar con los modelos reales

- **Umbral del chunking semántico = 0,78** (valor inicial). Con los modelos reales ejecuta
  `docker compose run --rm app experiment` y elige el umbral con mejor nDCG/MRR.
  Para cambiarlo: `UPDATE estrategia_chunking SET parametros = jsonb_set(parametros,'{umbral_coseno}','0.82') WHERE nombre='semantic';`
  y vuelve a fragmentar (`DELETE FROM fragmento_letra WHERE id_estrategia = …; ingest`).
- **Una base de datos por backend.** Los vectores sintéticos y los reales no son comparables. Las funciones filtran por modelo,
  pero la ruta aproximada de `fn_buscar_fragmentos` (HNSW + sobremuestreo ×30) puede devolver menos resultados si la tabla mezcla modelos.
  Si cambias de backend, usa `init-db --reset`.
- **Filtros = barrido exacto.** `fn_buscar_fragmentos` con idioma/género/artista no usa el índice HNSW: recorre exactamente el subconjunto filtrado
  (siempre correcto). Con pgvector 0.8 (Neon actual) podrías migrar a `hnsw.iterative_scan` si el subconjunto crece mucho.
- **Pesos de la recomendación:** 0,45 preferencias + 0,40 afinidad de audio + 0,15 popularidad (definidos en `fn_recomendar_canciones`).
- **faithfulness y answer_relevancy** quedan en NULL: necesitan un LLM juez. `evaluate` calcula `context_precision` y `context_recall` exactos.

## Pruebas

```
export TEST_DATABASE_URL=postgresql://postgres:postgres@localhost/music_test   # ¡las pruebas BORRAN el esquema public!
PYTHONPATH=src pytest tests -q          # 57 pruebas, ≈ 3 s
```
Usan el backend sintético; no necesitan modelos ni red. Con Docker: `docker compose run --rm --entrypoint pytest app tests -q`
(con `TEST_DATABASE_URL` apuntando a una base **desechable**, nunca a la de datos reales).


