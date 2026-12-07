import pandas as pd

import config


def add_time(df):
    df = df.copy()
    if "Year" not in df.columns:
        d = pd.to_datetime(df["Date"], format="%d-%m-%Y")
        df["Year"], df["Month"] = d.dt.year, d.dt.month
    return df


def build_pivot(df, rows, cols, agg, holiday_filter="Все"):
    if rows == cols:
        raise ValueError("Строки и столбцы куба должны различаться")
    df = add_time(df)
    if holiday_filter != "Все":
        df = df[df["Holiday_Flag"] == (1 if holiday_filter == "Да" else 0)]
    return pd.pivot_table(df, values=config.TARGET,
                          index=rows, columns=cols, aggfunc=agg), len(df)


def drill(df, rows, cols, row_val, col_val):
    df = add_time(df)
    return df[(df[rows] == row_val) & (df[cols] == col_val)]


def random_slice(df):
    import random
    dims = ["Store", "Year", "Month", "Holiday_Flag"]
    r, c = random.sample(dims, 2)
    agg = random.choice(["mean", "sum", "min", "max"])
    pivot, n = build_pivot(df, r, c, agg)
    return r, c, agg, pivot, n
