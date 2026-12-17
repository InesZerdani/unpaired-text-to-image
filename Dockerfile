# Image of the API and of the interface: code and locked dependencies, no weights.
# Checkpoints are mounted read-only at run time (compose.yaml). Torch comes from the CPU wheel
# index at the version of uv.lock: the CUDA wheels of PyPI weigh several gigabytes.
# Build: docker build -t tti:local .
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv export --locked --no-dev --no-hashes --no-emit-project \
        | grep -vE '^(torch|triton|nvidia-|cuda-)' > /tmp/requirements.txt \
    && uv venv /opt/venv \
    && uv pip install --no-cache --python /opt/venv -r /tmp/requirements.txt \
    && TORCH=$(grep -A1 '^name = "torch"$' uv.lock | sed -n 's/^version = "\(.*\)"$/\1/p') \
    && uv pip install --no-cache --python /opt/venv "torch==$TORCH" \
        --index-url https://download.pytorch.org/whl/cpu
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1

COPY *.py ./
COPY multi_llm/ multi_llm/
COPY ops/ ops/
RUN useradd --uid 1000 --create-home app && mkdir -p data checkpoints && chown app data
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
