# Shared runtime image for the FastAPI backend and Streamlit dashboard.
# Compose overrides the command for the dashboard service.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY --chown=app:app src ./src
COPY --chown=app:app docs/figures ./docs/figures
COPY --chown=app:app .streamlit ./.streamlit
RUN mkdir -p /app/data/raw /app/data/processed /app/models /app/monitoring \
    && chown -R app:app /app

USER app

EXPOSE 8000 8501

# Liveness check for the default API command. Compose overrides this for
# readiness checks and for the Streamlit dashboard service.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

# Default command runs the FastAPI backend; compose overrides this for Streamlit.
CMD ["uvicorn", "churn_prediction.api:app", "--host", "0.0.0.0", "--port", "8000"]
