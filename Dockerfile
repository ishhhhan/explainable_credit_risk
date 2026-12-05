FROM python:3.14-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY risk.py train.py api.py dashboard.py ./
COPY data/credit_risk_dataset.csv data/credit_risk_dataset.csv
RUN python train.py
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0"]
