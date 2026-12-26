FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY pyproject.toml .
COPY recommenda ./recommenda
RUN pip install --no-cache-dir . && useradd --create-home --uid 10001 recommenda && mkdir -p /app/data /app/artifacts && chown -R recommenda:recommenda /app/data /app/artifacts
USER recommenda
EXPOSE 8000
CMD ["recommenda", "serve", "--host", "0.0.0.0"]
