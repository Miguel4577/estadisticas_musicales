#!/usr/bin/env bash
# Demostración completa con el backend sintético (no descarga modelos). Requiere DATABASE_URL.
#   ./scripts/demo.sh            (o:  docker compose run --rm --entrypoint bash app scripts/demo.sh)
set -euo pipefail
export EMBEDDING_BACKEND=sintetico
M="python -m music_stats --perfil tiny"
$M init-db --reset
$M generate > /dev/null
$M ingest > /dev/null
echo; echo "== RAG: router + búsqueda + respuesta ==";  $M ask "canciones sobre el mar y las olas"
echo; echo "== Portadas por color ==";                    $M ask "portadas verdes"
echo; echo "== Idioma y fechas (SQL clásico) ==";        $M ask "canciones en español entre 1980 y 2020"
echo; echo "== Recomendaciones ==";                      $M recommend 1 --k 3
echo; echo "== Estadísticas ==";                         $M stats generos
echo; echo "== Evaluación de estrategias de chunking =="; $M evaluate --k 5
