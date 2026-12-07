import os
from dotenv import load_dotenv

load_dotenv()

CSV_FILE = os.getenv("CSV_FILE", "Walmart.csv")
MODEL_FILE = os.path.join("desktop_app", "models", "walmart_rf.joblib")
DB_FILE = "history.db"
BOT_TOKEN = os.getenv("BOT_TOKEN", "")

TARGET = "Weekly_Sales"
FEATURES = ["Store", "Holiday_Flag", "Temperature",
            "Fuel_Price", "CPI", "Unemployment", "Year", "Month"]
RANDOM_STATE = 1951945060
TEST_SIZE = 0.2
