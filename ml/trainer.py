from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_models():
    return {
        "Линейная регрессия": make_pipeline(
            StandardScaler(with_mean=False), Ridge(alpha=10.0)),
        "Нейросеть": make_pipeline(
            StandardScaler(with_mean=False),
            MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.001,
                         max_iter=2000, early_stopping=True, random_state=42)),
        "Случайный лес": RandomForestRegressor(n_estimators=100, random_state=42),
    }
