import datetime
import json
import sqlite3
import os

import config


class DBService:
    def __init__(self, path=config.DB_FILE):
        self.path = path
        # Гарантируем создание БД и таблицы при каждом обращении
        con = sqlite3.connect(self.path)
        con.execute("""CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dt TEXT, source TEXT, model TEXT, params TEXT, result TEXT)""")
        con.commit()
        con.close()

    def add(self, source, model, params, result):
        try:
            con = sqlite3.connect(self.path)
            con.execute("INSERT INTO history (dt, source, model, params, result) "
                        "VALUES (?,?,?,?,?)",
                        (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                         source, model, json.dumps(params, ensure_ascii=False), result))
            con.commit()
            con.close()
        except Exception as e:
            print(f"Ошибка записи в БД: {e}")

    def last(self, n=20):
        try:
            con = sqlite3.connect(self.path)
            rows = con.execute("SELECT id, dt, source, model, params, result "
                               "FROM history ORDER BY id DESC LIMIT ?", (n,)).fetchall()
            con.close()
            return rows
        except Exception as e:
            print(f"Ошибка чтения из БД: {e}")
            return []

    def clear(self):
        try:
            if os.path.exists(self.path):
                os.remove(self.path)
            # Пересоздаем пустую базу сразу после удаления
            self.__init__()
        except Exception as e:
            print(f"Ошибка очистки БД: {e}")