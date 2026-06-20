FROM python:3.10-slim

WORKDIR /app

# Устанавливаем curl для прохождения healthcheck-тестов докера
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# Копируем только файл зависимостей
COPY requirements.txt .

# Принудительно ставим легковесную версию PyTorch для CPU с огромным таймаутом и 10 попытками
RUN pip install --default-timeout=1000 --retries=10 --no-cache-dir torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu

# Теперь устанавливаем все остальные библиотеки (тоже с защитой от обрывов)
RUN pip install --default-timeout=1000 --retries=10 --no-cache-dir -r requirements.txt

# Копируем остальной исходный код проекта
COPY . .

# Экспонируем порты для FastAPI (8000) и Streamlit (8501)
EXPOSE 8000
EXPOSE 8501

# Команда запуска uvicorn-сервера при старте контейнера
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]