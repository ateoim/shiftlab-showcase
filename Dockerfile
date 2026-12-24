# ShiftLab Mining Intelligence — single image for FastAPI service and Streamlit UI.
# Default runtime is completely offline with no paid API keys.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

COPY app.py pytest.ini README.md ./
COPY .streamlit ./.streamlit
COPY minerisk ./minerisk
COPY views ./views
COPY outputs ./outputs
COPY reports ./reports

RUN useradd --create-home --shell /usr/sbin/nologin shiftlab && \
    chown -R shiftlab:shiftlab /app

USER shiftlab

EXPOSE 8000 8501

CMD ["uvicorn", "minerisk.api:app", "--host", "0.0.0.0", "--port", "8000"]
