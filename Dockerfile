FROM python:3.11-slim

WORKDIR /app

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY app/ app/
COPY prompts/ prompts/

ENV APP_HOST=0.0.0.0
ENV APP_PORT=8000
ENV APP_MODE=production

EXPOSE 8000

CMD ["python", "-m", "app.main"]