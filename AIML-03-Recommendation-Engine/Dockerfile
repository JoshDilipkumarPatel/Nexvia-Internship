FROM python:3.11-slim
WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt
COPY recommender ./recommender
COPY web ./web
EXPOSE 8000
CMD ["uvicorn", "recommender.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
