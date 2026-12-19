FROM python:3.11-slim

# System dependencies needed by Unstructured (PDF, OCR, office formats).
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    libreoffice \
    libmagic1 \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user. Its uid matches the usual first user on the
# host, so the bind-mounted .storage and .models stay writable by both.
ARG APP_UID=1000
RUN useradd --create-home --uid "${APP_UID}" app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
RUN mkdir -p .storage .models && chown -R app:app /app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/')" || exit 1

# Only Caddy can reach this container, so the forwarded client address it
# sends can be trusted (the login throttle keys on it).
CMD ["uvicorn", "app.core.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
