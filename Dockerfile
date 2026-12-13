FROM python:3.11-slim

WORKDIR /app

# install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# only what the API and demo need at runtime
COPY recommender.py api.py app.py products.csv ./

EXPOSE 8000 8501

# default: run the API (docker-compose overrides this for the Streamlit service)
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]