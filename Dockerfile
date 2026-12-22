FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 MLOPS_STORE=/data/store PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
VOLUME /data
EXPOSE 8000
# Train the first model if the volume is empty, then serve the champion.
CMD ["sh", "-c", "python -m mlops.train --store $MLOPS_STORE --if-missing && uvicorn mlops.serve:create_app --factory --host 0.0.0.0 --port 8000"]
