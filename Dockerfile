FROM python:3.10-slim

# Системная библиотека OpenMP, необходимая для работы LightGBM в Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Сначала копируем только зависимости (для кэширования слоев)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код приложения, модель и базу данных
COPY app/ ./app/
COPY models/ ./models/
COPY cardio_project.db .
COPY run.py .

EXPOSE 5000

# Запуск через Gunicorn (2 воркера)
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "run:app"]