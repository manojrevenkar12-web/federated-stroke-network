FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
COPY pyproject.toml README.md ./
COPY src src
COPY config config
RUN pip install --no-cache-dir -e . && useradd -u 10001 fsn && mkdir -p /certs /out && chown fsn /certs /out
USER fsn
ENTRYPOINT ["fsn"]
