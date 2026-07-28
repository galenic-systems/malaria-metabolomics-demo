FROM python:3.14-slim

WORKDIR /app

COPY webapp/pyproject.toml /app/pyproject.toml
COPY webapp/app /app/app
COPY webapp/templates /app/templates
COPY webapp/static /app/static
COPY models /app/models

RUN python -m pip install --no-cache-dir uv \
    && uv pip install --system --no-cache -e /app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
