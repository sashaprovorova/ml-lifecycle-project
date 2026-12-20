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

Python, Ollama, Qwen2.5:3b, Llama3.2:3b, Pandas, Scikit-learn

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

## Документация

- [Паспорт проекта](project_passport.md)
- [Описание и правила разметки данных](eval/dataset_notes.md)
- [Результаты baseline](artifacts/qwen_baseline_eval_v1/metrics.json)
- [Результаты candidate](artifacts/qwen_candidate_eval_v1/metrics.json)
