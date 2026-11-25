FROM python:3.12.11-slim
WORKDIR /app
# constraints.txt locks every installed package to the verified versions;
# scripts/check_dependency_lock.py proves an image matches it.
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt
COPY models models
COPY app app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
