FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .

RUN python -m pip install --upgrade pip
RUN python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
RUN python -m pip install -r requirements-docker.txt
RUN python -m pip check

COPY api/ api/
COPY src/ src/
COPY models/ models/
COPY data/ data/
COPY reports/ reports/
COPY guardrails/ guardrails/
COPY prompts/ prompts/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
