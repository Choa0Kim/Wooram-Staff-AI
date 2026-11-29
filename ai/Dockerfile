FROM python:3.12.11-slim
WORKDIR /app
# Tesseract OCR engine and its Korean data for the OCR worker (D-036). apt packages are not in
# constraints.txt; the engine version is recorded in every OCR result (extraction_model_version).
# Verified on 2026-11-29: tesseract-ocr 5.5.0-1+b1, tesseract-ocr-kor 1:4.1.0-2 (Debian 13).
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-kor \
 && rm -rf /var/lib/apt/lists/*
# constraints.txt locks every installed package to the verified versions;
# scripts/check_dependency_lock.py proves an image matches it.
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt
COPY models models
COPY app app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
