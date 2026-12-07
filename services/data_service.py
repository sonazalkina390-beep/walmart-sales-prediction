import pandas as pd
from sklearn.model_selection import train_test_split

import config


class DataService:
    def load_csv(self, path=None):
        self.df = pd.read_csv(path or config.CSV_FILE)
        return self.df

    def nulls(self):
        return int(self.df.isna().sum().sum())

    def prepare(self):
        df = self.df.copy().fillna(self.df.mean(numeric_only=True))
        d = pd.to_datetime(df["Date"], format="%d-%m-%Y")
        df["Year"], df["Month"] = d.dt.year, d.dt.month
        self.df_prepared = df
        X = pd.get_dummies(df[config.FEATURES], columns=["Store"])
        y = df[config.TARGET]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)
        return X_tr, X_te, y_tr, y_te, list(X.columns)
