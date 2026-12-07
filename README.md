# Walmart Sales Forecast

Курсовая работа по дисциплине «Языки программирования для задач ИИ».

## Описание
Прогнозирование недельных продаж сети Walmart с использованием методов машинного обучения (Linear Regression, MLP, Random Forest).

## Структура проекта
- `desktop_app/` — Desktop-приложение на PySide6
- `bot/` — Telegram-бот на aiogram 3
- `ml/` — ML-ядро (обучение и прогнозирование)
- `services/` — бизнес-логика (данные, OLAP, БД)
- `main.ipynb` — Jupyter Notebook с анализом данных

## Запуск
1. `pip install PySide6 pandas numpy scikit-learn matplotlib joblib python-dotenv aiogram`
2. Скопируйте `.env.example` в `.env` и вставьте токен бота
3. `python desktop_app/main.py`
4. `python bot/main.py`

## Технологии
Python 3.10+, scikit-learn, PySide6, aiogram, SQLite3
