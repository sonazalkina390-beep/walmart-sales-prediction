import asyncio
import os
import sys
import traceback
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import (
    FSInputFile, KeyboardButton, Message, ReplyKeyboardMarkup)

import config
from ml.model_loader import load_models
from ml.predictor import predict_one
from services.db_service import DBService
from services.olap_service import build_pivot

dp = Dispatcher()
db = DBService()
state = {}

VALID_DIMS = ["Store", "Year", "Month", "Holiday_Flag"]

STEPS = [
    ("1/8. Введите номер магазина (от 1 до 45):", "Store", (1, 45)),
    ("2/8. Праздничная неделя? (0 — нет, 1 — да):", "Holiday_Flag", (0, 1)),
    ("3/8. Введите температуру, F (например 60):", "Temperature", (-30, 120)),
    ("4/8. Введите цену топлива, $ (например 3.3):", "Fuel_Price", (2, 5)),
    ("5/8. Введите CPI (например 200):", "CPI", (100, 250)),
    ("6/8. Введите уровень безработицы, % (например 8):", "Unemployment", (3, 15)),
    ("7/8. Введите год (2010-2012):", "Year", (2010, 2012)),
    ("8/8. Введите месяц (от 1 до 12):", "Month", (1, 12)),
]

MENU = ReplyKeyboardMarkup(keyboard=[
    [KeyboardButton(text="Предсказать продажи"), KeyboardButton(text="Построить OLAP-куб")],
    [KeyboardButton(text="Графики"), KeyboardButton(text="Метрики моделей")],
    [KeyboardButton(text="История (БД)"), KeyboardButton(text="Отмена")]],
    resize_keyboard=True)

OLAP_KB = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text=d)] for d in VALID_DIMS] +
             [[KeyboardButton(text="Отмена")]],
    resize_keyboard=True)


def clear_olap_state(user_id):
    state.pop(user_id + 10_000_000, None)


def clear_quiz_state(user_id):
    state.pop(user_id, None)


@dp.message(Command("start"))
async def cmd_start(m: Message):
    clear_olap_state(m.from_user.id)
    clear_quiz_state(m.from_user.id)
    await m.answer("Прогнозирование продаж Walmart.\nВыберите действие:", reply_markup=MENU)


@dp.message(F.text == "Отмена")
async def cmd_cancel(m: Message):
    clear_olap_state(m.from_user.id)
    clear_quiz_state(m.from_user.id)
    await m.answer("Действие отменено. Выберите режим:", reply_markup=MENU)


@dp.message(F.text == "Метрики моделей")
async def show_metrics(m: Message):
    clear_olap_state(m.from_user.id)
    clear_quiz_state(m.from_user.id)
    try:
        if not os.path.exists(config.MODEL_FILE):
            await m.answer("Модель не найдена. Сначала обучите её в desktop-приложении.",
                           reply_markup=MENU)
            return
        data = load_models()
        lines = ["Качество моделей:"]
        for name, (r2, mse, rmse, mae) in data.get("metrics", {}).items():
            lines.append(f"- {name}\n  R2: {r2:.3f} | RMSE: {rmse:,.0f} $ | MAE: {mae:,.0f} $")
        await m.answer("\n".join(lines), reply_markup=MENU)
    except Exception as e:
        await m.answer(f"Ошибка: {e}", reply_markup=MENU)


@dp.message(F.text == "Предсказать продажи")
async def start_quiz(m: Message):
    clear_olap_state(m.from_user.id)
    clear_quiz_state(m.from_user.id)
    state[m.from_user.id] = {"step": 0, "answers": []}
    await m.answer(STEPS[0][0])


@dp.message(lambda m: m.from_user.id in state)
async def quiz_step(m: Message):
    try:
        s = state[m.from_user.id]
        step = STEPS[s["step"]]
        prompt, key, (lo, hi) = step

        try:
            val = float(m.text.replace(",", "."))
        except ValueError:
            await m.answer("Введите число.")
            return

        if not lo <= val <= hi:
            await m.answer(f"Значение должно быть от {lo} до {hi}.")
            return

        s["answers"].append((key, val))
        s["step"] += 1

        if s["step"] < len(STEPS):
            await m.answer(STEPS[s["step"]][0])
            return

        state.pop(m.from_user.id, None)

        if not os.path.exists(config.MODEL_FILE):
            await m.answer(
                "Модель не найдена!\n\n"
                "1. Запустите desktop_app/main.py\n"
                "2. Загрузите CSV, нажмите Предобработать\n"
                "3. Нажмите Переобучить модели\n"
                "4. Затем попробуйте снова",
                reply_markup=MENU)
            return

        data = load_models()
        row = dict(s["answers"])
        pred, ci = predict_one(data["model"], data["columns"], row)
        ci_text = f"±{ci:,.0f} $" if ci else "—"

        await m.answer(
            f"Результат прогноза:\n"
            f"Прогноз недельных продаж: {pred:,.0f} $\n"
            f"Уверенность: {ci_text}\n"
            f"Модель: случайный лес",
            reply_markup=MENU)
        db.add("Telegram", "Случайный лес", row, f"{pred:,.0f} $")

    except Exception as e:
        await m.answer(f"Ошибка: {e}", reply_markup=MENU)
        print(traceback.format_exc())


@dp.message(F.text == "Построить OLAP-куб")
async def olap_menu(m: Message):
    clear_quiz_state(m.from_user.id)
    if not os.path.exists(config.CSV_FILE):
        await m.answer("CSV-файл не найден.", reply_markup=MENU)
        return
    state[m.from_user.id + 10_000_000] = {"mode": "olap_rows"}
    await m.answer("Выберите измерение для строк куба:", reply_markup=OLAP_KB)


@dp.message(lambda m: m.from_user.id + 10_000_000 in state)
async def olap_step(m: Message):
    try:
        s = state[m.from_user.id + 10_000_000]

        if m.text not in VALID_DIMS:
            return

        if s["mode"] == "olap_rows":
            s["rows"] = m.text
            s["mode"] = "olap_cols"
            await m.answer("Выберите измерение для столбцов куба:", reply_markup=OLAP_KB)
            return

        state.pop(m.from_user.id + 10_000_000, None)
        df = pd.read_csv(config.CSV_FILE)
        cols = m.text if m.text != s["rows"] else "Year"
        try:
            pivot, n = build_pivot(df, s["rows"], cols, "mean")
        except ValueError:
            await m.answer("Измерения должны различаться. Выберите другое.",
                           reply_markup=OLAP_KB)
            return

        txt = f"Срез: {s['rows']} × {cols} | Записей: {n}\n\n{pivot.head(10).to_string()}"
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(pivot.values.astype(float), cmap="Greens", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns], fontsize=7)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(i) for i in pivot.index], fontsize=7)
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig("olap_heatmap.png", dpi=120)
        plt.close(fig)
        await m.answer(txt)
        await m.answer_photo(FSInputFile("olap_heatmap.png"),
                             caption="Тепловая карта OLAP",
                             reply_markup=MENU)

    except Exception as e:
        await m.answer(f"Ошибка: {e}", reply_markup=MENU)
        print(traceback.format_exc())


@dp.message(F.text == "Графики")
async def charts(m: Message):
    clear_olap_state(m.from_user.id)
    clear_quiz_state(m.from_user.id)
    if not os.path.exists(config.MODEL_FILE):
        await m.answer("Модель не найдена.", reply_markup=MENU)
        return
    data = load_models()
    metrics = data.get("metrics", {})
    if not metrics:
        await m.answer("Метрики не сохранены.", reply_markup=MENU)
        return
    names = list(metrics)
    r2 = [metrics[n][0] for n in names]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], r2, 0.4, label="R2", color="#2e6d31")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Качество моделей")
    fig.tight_layout()
    fig.savefig("metrics_chart.png", dpi=120)
    plt.close(fig)
    await m.answer_photo(FSInputFile("metrics_chart.png"),
                         caption="Диаграмма метрик",
                         reply_markup=MENU)


@dp.message(F.text == "История (БД)")
async def show_history(m: Message):
    clear_olap_state(m.from_user.id)
    clear_quiz_state(m.from_user.id)
    try:
        rows = db.last(5)
        if not rows:
            await m.answer("История пуста.", reply_markup=MENU)
            return
        lines = ["Последние 5 действий:"]
        for rid, dt, src, model, _, result in rows:
            lines.append(f"#{rid} [{src}] {dt}\n{model} -> {result}")
        await m.answer("\n\n".join(lines), reply_markup=MENU)
    except Exception as e:
        await m.answer(f"Не удалось получить историю: {e}\nПопробуйте позже.",
                       reply_markup=MENU)
        print(traceback.format_exc())


async def run_with_retry():
    """Запускает бота с автоматическим переподключением каждые 30 сек при ошибке"""
    while True:
        try:
            bot = Bot(token=config.BOT_TOKEN)
            print(f"[{time.strftime('%H:%M:%S')}] Бот запущен. Жду сообщений...")
            await dp.start_polling(bot)
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] Ошибка соединения: {e}")
            print("Переподключение через 10 секунд...")
            await asyncio.sleep(10)


async def main():
    await run_with_retry()


if __name__ == "__main__":
    asyncio.run(main())