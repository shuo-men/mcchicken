FROM debian:bookworm-slim

# libgl1 / libglib2.0-0: shared libraries needed by OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Same uv version that created uv.lock. Python itself is installed by `uv sync`.
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/
