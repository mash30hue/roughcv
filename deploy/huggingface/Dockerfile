# Hugging Face Space image: builds roughcv straight from the public GitHub repository.
# To pick up new code, use "Factory rebuild" in the Space settings.
FROM python:3.12-slim
ARG REPO=https://github.com/mash30hue/roughcv.git
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN git clone --depth 1 "$REPO" /app && pip install --no-cache-dir -r server/requirements.txt
ENV ROUGHCV_DB=/tmp/roughcv_api.sqlite3 PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT} --workers 2"]
