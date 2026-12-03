# Decision API image. The model is the JSON artefact built by run_pipeline.py and committed to the repo,
# so the image needs no data and no training libraries.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
COPY artefacts/model.json artefacts/model.json
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8080
CMD ["sh", "-c", "uvicorn creditscore.api.app:app --app-dir src --host 0.0.0.0 --port ${PORT}"]
