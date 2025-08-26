FROM python:3.11-slim

RUN apt-get update && apt-get install -y git build-essential && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY ui /app/ui
COPY data /app/data

RUN pip install -U pip && pip install -e .

ENV PYTHONUNBUFFERED=1 
    PORT=8000

EXPOSE 8000 8501

CMD uvicorn llm_interpretor.api.server:app --host 0.0.0.0 --port 8000
