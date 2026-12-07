import numpy as np
from PySide6.QtCore import QThread, Signal
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ml.trainer import build_models


class TrainWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, X_train, X_test, y_train, y_test):
        super().__init__()
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test

    def run(self):
        try:
            models = build_models()
            for m in models.values():
                m.fit(self.X_train, self.y_train)
            preds = {n: m.predict(self.X_test) for n, m in models.items()}
            metrics = {}
            for n, p in preds.items():
                mse = mean_squared_error(self.y_test, p)
                metrics[n] = (r2_score(self.y_test, p), mse,
                              float(np.sqrt(mse)),
                              mean_absolute_error(self.y_test, p))
            self.done.emit({"models": models, "preds": preds,
                            "metrics": metrics, "y_test": self.y_test})
        except Exception as e:
            self.failed.emit(str(e))
