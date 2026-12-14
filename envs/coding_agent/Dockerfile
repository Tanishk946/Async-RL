FROM python:3.12-slim

RUN useradd --create-home --uid 1000 --shell /bin/bash agent \
    && pip install --no-cache-dir pytest>=8.0

USER agent
WORKDIR /workspace

CMD ["python", "-m", "pytest", "-q"]
