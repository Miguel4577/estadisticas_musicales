# Imagen de la aplicación. La base de datos vive en Neon (o en el servicio db-local del compose).
FROM python:3.11-slim

# INSTALAR_ML=true instala PyTorch y los modelos reales; false deja solo el backend sintético
ARG INSTALAR_ML=true

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src \
    HF_HOME=/models/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$INSTALAR_ML" = "true" ]; then \
         pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-ml.txt; \
       fi

COPY requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt

COPY src ./src
COPY db ./db
COPY scripts ./scripts
COPY tests ./tests

ENTRYPOINT ["python", "-m", "music_stats"]
CMD ["--help"]
