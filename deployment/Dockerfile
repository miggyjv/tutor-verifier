# Build from the repository root:  docker build -f deployment/Dockerfile -t math-tutor .
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY controller controller
COPY extractor extractor
COPY math_verifier math_verifier
COPY fidelity_verifier/__init__.py fidelity_verifier/verifier.py fidelity_verifier/loader.py fidelity_verifier/
COPY fidelity_verifier/bundle fidelity_verifier/bundle
COPY data/__init__.py data/loaders.py data/
COPY data/splits data/splits
COPY deployment deployment
COPY experiments/__init__.py experiments/single_call.py experiments/
RUN mkdir -p fidelity_verifier/train && touch fidelity_verifier/train/__init__.py \
 && pip install --no-cache-dir ".[deploy]"
RUN useradd --create-home tutor
USER tutor
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz').status == 200 else 1)"
CMD ["uvicorn", "deployment.app:app", "--host", "0.0.0.0", "--port", "8000"]
