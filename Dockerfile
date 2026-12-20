FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgomp1 libgeos-dev libproj-dev && \
    rm -rf /var/lib/apt/lists/*

COPY deployment/requirements-runtime.txt .

RUN pip install -r requirements-runtime.txt

COPY . .

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "api.main:app", \
     "--host", "0.0.0.0", "--port", "8000"]
