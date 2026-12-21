# Clothing Fit Analysis using LLM

Итоговый проект по дисциплине «Жизненный цикл ML моделей»

## Описание проекта

Автоматическая классификация текстовых отзывов о посадке одежды с использованием локальной языковой модели

Категории:

- fit
- small
- large
- insufficient_information

## Источник данных

[RentTheRunway — Clothing Fit Dataset for Size Recommendation](https://www.kaggle.com/datasets/rmisra/clothing-fit-dataset-for-size-recommendation)

## Технологии

Python, Ollama, Qwen2.5:3b, Llama3.2:3b, Llama3:8b, Pandas, Scikit-learn, MLflow

## Установка

Используется Python 3.11

```bash
conda create -n ml-lifecycle python=3.11 -y
conda activate ml-lifecycle
pip install -r requirements.txt
```

Установить и запустить Ollama, затем загрузить модель:

```bash
ollama pull qwen2.5:3b
```

Создать файл конфигурации:

```bash
cp .env.example .env
```

## Подготовка данных

Для повторного формирования исходной выборки скачать датасет с Kaggle и поместить файл renttherunway_final_data.json в директорию data/raw/.

```bash
python data/sample_reviews.py
```

Проверочный набор уже включен в репозиторий. Повторная загрузка исходного датасета для запуска оценки не требуется

## Оценка качества

```bash
python -m eval.evaluate --dataset eval_v1 --prompt candidate --model qwen2.5:3b --run-name qwen_candidate_new_run
```

Результаты оценки сохраняются в директории `artifacts/<run-name>/`
Для каждого нового эксперимента необходимо указать уникальное имя запуска

## Результаты оценки на eval_v1

| Метрика                    | Baseline | Candidate |
| -------------------------- | -------: | --------: |
| Accuracy                   |   0.4444 |    0.5556 |
| Macro F1                   |   0.4030 |    0.5857 |
| Invalid input pass rate    |   1.0000 |    1.0000 |
| Среднее время обработки, с |   0.3011 |    0.1981 |

Целевой порог Macro F1: 0.75.

Улучшенный промпт повысил качество классификации, однако порог выпуска пока не достигнут

## MLflow

Запуск локального MLflow tracking server:

```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --workers 1
```

Интерфейс MLflow: [http://127.0.0.1:5000](http://127.0.0.1:5000).

Для автоматического логирования эксперимента используется флаг `--track`:

```bash
python -m eval.evaluate --dataset eval_v1 --prompt candidate --model qwen2.5:3b --run-name qwen_candidate_tracked --track
```

В MLflow сохраняются параметры генерации, метрики, идентификатор модели, Git commit, хеши данных и промптов, а также артефакты оценки

Метаданные запуска дополнительно сохраняются в файле `mlflow_run.json`

### Prompt Registry и Tracing

Регистрация версий промптов:

```bash
python -m eval.register_prompts
```

Команда регистрации предназначена для первоначального создания версий baseline и candidate в новом MLflow Registry

Демонстрация трассировки:

```bash
python -m eval.trace_demo
```

Результаты доступны в разделах Prompts & versions и Traces интерфейса MLflow

## Pipeline и Quality Gate

Запуск автоматизированного pipeline:

```bash
python -m pipeline.run --dataset eval_v1 --prompt candidate --model qwen2.5:3b --run-name qwen_candidate_pipeline
```

Pipeline выполняет подготовку данных, оценку качества, валидацию и публикацию конфигурации

Публикация выполняется только при достижении установленных критериев качества

При блокировке выпуска pipeline завершается с кодом 1

Повторный запуск с тем же именем использует существующие результаты оценки после проверки их метаданных

Критерии выпуска: [quality_gate.json](config/quality_gate.json)

## Apache Airflow

Airflow устанавливается в отдельное окружение

```bash
conda create -n ml-airflow python=3.11 -y
conda activate ml-airflow
python -m pip install -r requirements-airflow.txt --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.4.1/constraints-3.11.txt"
```

Перед запуском Airflow из корневой директории проекта:

```bash
conda activate ml-lifecycle
export PROJECT_PYTHON="$(python -c 'import sys; print(sys.executable)')"
conda activate ml-airflow
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__PORT=8090
export AIRFLOW__API__HOST=127.0.0.1
export AIRFLOW__CORE__PARALLELISM=2
export AIRFLOW__DAG_PROCESSOR__PARSING_PROCESSES=1
airflow standalone
```

Интерфейс Airflow: [http://127.0.0.1:8090](http://127.0.0.1:8090)

Для выполнения pipeline необходимо запустить Ollama и MLflow, после чего выбрать DAG clothing_fit_pipeline и нажать Trigger

Повторный запуск с теми же параметрами использует существующие результаты оценки

## API

Сервис реализован с использованием FastAPI

Доступные маршруты:

- GET /health — проверка доступности сервиса и модели
- GET /version — информация о версии приложения, модели и промпта
- POST /predict — классификация текстового отзыва

Локальный запуск:

```bash
python -m app.main
```

Интерактивная документация Swagger:
http://127.0.0.1:8000/docs

Пример запроса:

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"review_text":"The dress fit me perfectly."}'
```

Сервис работает в демонстрационном режиме, поскольку установленный порог качества модели не достигнут. Выпуск в production заблокирован

## Docker

Для запуска API в контейнере используется Docker. Ollama и языковая модель запускаются на хостовой машине

Сборка образа:

```bash
docker build -t clothing-fit-api:0.1.0 .
```

Запуск контейнера:

```bash
docker run --rm --name clothing-fit-api -p 127.0.0.1:8000:8000 --env-file .env -e APP_HOST=0.0.0.0 -e OLLAMA_BASE_URL=http://host.docker.internal:11434 clothing-fit-api:0.1.0
```

Проверка:

```bash
curl -i http://127.0.0.1:8000/health
```

Размер Docker-образа: 179 МБ

## Автоматизированное тестирование и CI

Для автоматизированного тестирования используется Pytest

Запуск тестов:

```bash
python -m pytest tests/ -v
```

Тестирование включает:

- проверку классификатора и обработки промптов
- проверку API и валидации входных данных
- обработку ошибок модели
- проверку порогов качества
- блокировку публикации моделей, не прошедших проверку качества

Для тестирования используются mocks, поэтому запуск Ollama, MLflow и загрузка языковой модели не требуются

Локально успешно выполнено 45 тестов

Для автоматической проверки изменений настроен GitHub Actions: установка зависимостей, проверка синтаксиса, запуск тестов и сборка Docker-образа

## Мониторинг

Запуск API с сохранением логов:

```bash
mkdir -p logs
python -m app.main 2>&1 | tee logs/api.log
```

Формирование отчёта по запросам:

```bash
python -m monitoring.report
```

Проверка работы мониторинга на четырёх моделируемых сценариях:

```bash
python -m monitoring.demo
```

Пороговые значения мониторинга определены в `config/monitoring.json`

Логи содержат идентификаторы запросов, HTTP-статусы, время обработки, версии компонентов, количество токенов
и результаты классификации без исходного текста отзывов

## Проверка безопасности

При запущенных Ollama и FastAPI выполнить:

```bash
python -m eval.security_demo
```

Проверяются попытки prompt injection, обработка неожиданных ответов модели и классификация отзывов, содержащих синтетические персональные данные

Результаты и ограничения описаны в паспорте проекта

## Выпуск и rollback

Запуск итогового pipeline:

```bash
python -m pipeline.run --dataset eval_v2 --prompt candidate_v3 --model qwen2.5:3b --run-name qwen_candidate_v3_eval_v2
```

Возврат к ранее опубликованной версии:

```bash
python -m pipeline.rollback --run-name RELEASE_NAME
```

Rollback доступен только для ранее опубликованных версий. Успешная публикация и rollback проверяются автоматически на изолированных тестовых конфигурациях

## Документация

- [Паспорт проекта](project_passport.md)
- [Описание и правила разметки данных](eval/dataset_notes.md)
- [Результаты baseline](artifacts/qwen_baseline_eval_v1/metrics.json)
- [Результаты candidate](artifacts/qwen_candidate_eval_v1/metrics.json)
