FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model.py api.py ./
COPY artifacts/model.json artifacts/
USER 10001
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
