import numpy as np
import pandas as pd


def make_row(store, holiday, temp, fuel, cpi, unemp, year, month):
    """Создает словарь признаков для одной записи"""
    return {
        "Store": int(store), 
        "Holiday_Flag": int(holiday),
        "Temperature": float(temp), 
        "Fuel_Price": float(fuel),
        "CPI": float(cpi), 
        "Unemployment": float(unemp),
        "Year": int(year), 
        "Month": int(month)
    }


def predict_one(model, columns, row):
    """
    Делает прогноз для одной записи.
    ВАЖНО: Мы вручную создаем dummy-переменные для Store, 
    чтобы они совпадали с теми, что были при обучении.
    """
    # 1. Создаем DataFrame из одного словаря
    df = pd.DataFrame([row])
    
    # 2. Вручную создаем One-Hot Encoding для Store
    # Это заменяет проблемный pd.get_dummies(columns=["Store"])
    store_val = int(row["Store"])
    for col in columns:
        if col.startswith("Store_"):
            # Если колонка соответствует текущему магазину - ставим 1, иначе 0
            df[col] = 1 if col == f"Store_{store_val}" else 0
    
    # 3. Приводим к точному порядку колонок модели и заполняем пропуски нулями
    x = df.reindex(columns=columns, fill_value=0)
    
    # 4. Делаем прогноз
    pred = float(model.predict(x)[0])
    
    # 5. Считаем доверительный интервал (только для Random Forest)
    ci = None
    if hasattr(model, "estimators_"):
        preds_trees = np.array([t.predict(x)[0] for t in model.estimators_])
        ci = 1.96 * float(preds_trees.std())
        
    return pred, ci


def predict_all(df, model, columns):
    """Массовый прогноз для всей таблицы"""
    rows = [make_row(r.Store, r.Holiday_Flag, r.Temperature, r.Fuel_Price,
                     r.CPI, r.Unemployment, r.Year, r.Month)
            for r in df.itertuples()]
            
    # Для массового прогноза get_dummies работает корректно, 
    # так как на вход подается полноценный DataFrame
    X = pd.get_dummies(pd.DataFrame(rows), columns=["Store"])
    X = X.reindex(columns=columns, fill_value=0)
    
    out = df.copy()
    out["Prediction"] = model.predict(X)
    return out