FROM python:3.12-slim
WORKDIR /app
COPY server/requirements.txt server/requirements.txt
RUN pip install --no-cache-dir -r server/requirements.txt
COPY roughcv roughcv
COPY server server
ENV ROUGHCV_DB=/data/roughcv_api.sqlite3 PORT=8000 WORKERS=2
# writable by any user id (Hugging Face Spaces runs containers as uid 1000)
RUN mkdir -p /data && chmod 777 /data
VOLUME /data
EXPOSE 8000
CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT} --workers ${WORKERS:-2}"]
