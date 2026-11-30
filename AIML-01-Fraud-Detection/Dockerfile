FROM python:3.11-slim
WORKDIR /service
COPY requirements.runtime.txt ./
RUN pip install --no-cache-dir -r requirements.runtime.txt
COPY dashboard.py ./
COPY app ./app
COPY scripts ./scripts
COPY models ./models
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
