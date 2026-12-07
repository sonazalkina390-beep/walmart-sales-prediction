import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QFormLayout, QComboBox, QDoubleSpinBox, QSpinBox, QCheckBox, QPushButton,
    QLabel, QTableWidget, QTableWidgetItem, QFileDialog, QMessageBox,
    QHeaderView, QLineEdit, QPlainTextEdit)

import config
from desktop_app.worker import TrainWorker
from ml.model_loader import load_models, save_models
from ml.predictor import predict_all, predict_one
from services.data_service import DataService
from services.db_service import DBService
from services.olap_service import build_pivot, drill, random_slice


class WalmartApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Система анализа и прогнозирования продаж Walmart")
        self.resize(1000, 660)

        self.data = DataService()
        self.db = DBService()
        self.df_prepared = None
        self.models, self.preds, self.metrics = {}, {}, {}
        self.y_test = None
        self.X_train = self.X_test = self.y_train = None
        self.columns = None
        self.worker = None

        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(self._tab_data(), "Данные")
        tabs.addTab(self._tab_olap(), "OLAP")
        tabs.addTab(self._tab_predict(), "Предсказания")
        tabs.addTab(self._tab_results(), "Результаты")
        tabs.addTab(self._tab_history(), "История")
        tabs.addTab(self._tab_help(), "Справка")
        self.setCentralWidget(tabs)

        menu = self.menuBar().addMenu("Справка")
        menu.addAction("О программе").triggered.connect(
            lambda: QMessageBox.information(self, "О программе",
                "Прогнозирование недельных продаж Walmart.\n"
                "Модели: линейная регрессия, нейросеть, случайный лес."))

    def _canvas(self):
        fig = Figure(figsize=(6, 4.2))
        return fig, FigureCanvas(fig)

    def _empty_table(self):
        t = QTableWidget()
        t.setEditTriggers(QTableWidget.NoEditTriggers)
        return t

    def _fill_table(self, table, header, rows):
        table.setRowCount(len(rows))
        table.setColumnCount(len(header))
        table.setHorizontalHeaderLabels(header)
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                table.setItem(i, j, QTableWidgetItem(str(v)))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    #  ВКЛАДКА «Данные» 
    def _tab_data(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        self.btn_open = QPushButton("Загрузить CSV")
        self.btn_open.clicked.connect(self.load_csv)
        self.lbl_file = QLineEdit("Данные не загружены")
        self.lbl_file.setReadOnly(True)
        layout.addWidget(self.btn_open)
        layout.addWidget(self.lbl_file)

        self.btn_prepare = QPushButton("Предобработать")
        self.btn_prepare.clicked.connect(self.prepare_data)
        layout.addWidget(self.btn_prepare)

        self.btn_train = QPushButton("Переобучить модели")
        self.btn_train.clicked.connect(self.train_models)
        layout.addWidget(self.btn_train)

        row = QHBoxLayout()
        self.btn_pred_all = QPushButton("Прогноз для всех")
        self.btn_pred_all.clicked.connect(self.predict_for_all)
        self.btn_export = QPushButton("Сохранить в CSV")
        self.btn_export.clicked.connect(self.export_csv)
        row.addWidget(self.btn_pred_all)
        row.addWidget(self.btn_export)
        layout.addLayout(row)

        self.table_preview = self._empty_table()
        layout.addWidget(self.table_preview)
        return page

    def load_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите CSV", "", "CSV (*.csv)")
        if not path:
            return
        self.data.load_csv(path)
        self.lbl_file.setText(f"Автозагрузка: {os.path.basename(path)} "
                              f"({len(self.data.df)} строк, "
                              f"{self.data.df.shape[1]} столбцов, "
                              f"пропусков: {self.data.nulls()})")
        preview = self.data.df.head(15)
        self._fill_table(self.table_preview,
                         list(preview.columns),
                         preview.astype(str).values.tolist())

    def prepare_data(self):
        if self.data.df is None:
            QMessageBox.warning(self, "Нет данных", "Сначала загрузите CSV")
            return
        (self.X_train, self.X_test, self.y_train, self.y_test,
         self.columns) = self.data.prepare()
        self.df_prepared = self.data.df_prepared
        QMessageBox.information(self, "Готово",
            f"Признаков: {len(self.columns)}\n"
            f"Обучающее: {len(self.X_train)}, тестовое: {len(self.X_test)}")

    def train_models(self):
        if self.X_train is None:
            QMessageBox.warning(self, "Нет данных", "Сначала нажмите «Предобработать»")
            return
        self.btn_train.setEnabled(False)
        self.setWindowTitle("Система анализа... — идёт обучение")
        self.worker = TrainWorker(self.X_train, self.X_test, self.y_train, self.y_test)
        self.worker.done.connect(self.on_trained)
        self.worker.failed.connect(lambda e: (self.btn_train.setEnabled(True),
                                              QMessageBox.critical(self, "Ошибка", e)))
        self.worker.start()

    def on_trained(self, result):
        self.models, self.preds, self.metrics = (result["models"],
                                                 result["preds"], result["metrics"])
        self.y_test = result["y_test"]
        self.btn_train.setEnabled(True)
        self.setWindowTitle("Система анализа и прогнозирования продаж Walmart")
        save_models(self.models, self.columns, self.metrics)
        QMessageBox.information(self, "Готово",
            "Модели обучены и сохранены:\n" +
            "\n".join(f"{n}: R2={v[0]:.3f}" for n, v in self.metrics.items()))

    def predict_for_all(self):
        if self.df_prepared is None or not self.models:
            QMessageBox.warning(self, "Нет данных",
                                "Загрузите данные, предобработайте и обучите модели")
            return
        out = predict_all(self.df_prepared, self.models["Случайный лес"], self.columns)
        self.df_prepared = out
        QMessageBox.information(self, "Готово",
            f"Прогноз добавлен в столбец Prediction ({len(out)} записей)")

    def export_csv(self):
        if self.df_prepared is None:
            QMessageBox.warning(self, "Нет данных", "Нечего сохранять")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить CSV",
                                              "walmart_with_predictions.csv", "CSV (*.csv)")
        if path:
            self.df_prepared.to_csv(path, index=False)
            QMessageBox.information(self, "Готово", f"Сохранено: {path}")

    #  ВКЛАДКА «OLAP» 
    def _tab_olap(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        grid = QHBoxLayout()
        for lbl, attr, items in (
                ("Строки куба", "olap_rows", ["Store", "Year", "Month", "Holiday_Flag"]),
                ("Столбцы куба", "olap_cols", ["Month", "Year", "Store", "Holiday_Flag"]),
                ("Агрегация", "olap_agg", ["mean", "sum", "min", "max", "count"]),
                ("Фильтр праздника", "olap_filt", ["Все", "Да", "Нет"])):
            grid.addWidget(QLabel(lbl + ":"))
            box = QComboBox()
            box.addItems(items)
            setattr(self, attr, box)
            grid.addWidget(box)
        self.btn_olap = QPushButton("Построить куб")
        self.btn_olap.clicked.connect(self.build_olap)
        self.btn_random = QPushButton("Случайный срез")
        self.btn_random.clicked.connect(self.do_random)
        grid.addWidget(self.btn_olap)
        grid.addWidget(self.btn_random)
        layout.addLayout(grid)

        self.lbl_olap = QLabel("Срез: выберите измерения и постройте куб")
        layout.addWidget(self.lbl_olap)

        self.table_olap = self._empty_table()
        layout.addWidget(self.table_olap, stretch=2)

        self.fig_olap, self.canvas_olap = self._canvas()
        layout.addWidget(self.canvas_olap, stretch=3)

        self.lbl_drill = QLabel("Детализация: выделите ячейку и нажмите кнопку")
        self.btn_drill = QPushButton("Показать записи (drill-down)")
        self.btn_drill.clicked.connect(self.do_drill)
        layout.addWidget(self.lbl_drill)
        layout.addWidget(self.btn_drill)
        self.table_drill = self._empty_table()
        self.table_drill.setMaximumHeight(140)
        layout.addWidget(self.table_drill)
        return page

    def _show_pivot(self, pivot, dims, n):
        self._pivot, self._pivot_dims, self._pivot_n = pivot, dims, n
        r_name, c_name = dims
        self.lbl_olap.setText(f"Срез: {r_name} × {c_name} | Строк в выборке: {n}")
        rows = [[str(idx)] + [f"{v:,.1f}" for v in r] for idx, r in pivot.iterrows()]
        self._fill_table(self.table_olap,
                         [str(c) for c in pivot.columns] + ["Итого"], rows)

        self.fig_olap.clear()
        ax = self.fig_olap.add_subplot(111)
        im = ax.imshow(pivot.values.astype(float), cmap="Greens", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns], fontsize=7)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(i) for i in pivot.index], fontsize=7)
        self.fig_olap.colorbar(im, ax=ax, fraction=0.03)
        self.fig_olap.tight_layout()
        self.canvas_olap.draw()

    def build_olap(self):
        if self.data.df is None:
            QMessageBox.warning(self, "Нет данных", "Загрузите CSV на вкладке «Данные»")
            return
        dims = (self.olap_rows.currentText(), self.olap_cols.currentText())
        agg = self.olap_agg.currentText()
        try:
            pivot, n = build_pivot(self.data.df, *dims, agg,
                                   self.olap_filt.currentText())
        except ValueError as e:
            QMessageBox.warning(self, "OLAP", str(e))
            return
        self._show_pivot(pivot, dims, n)

    def do_random(self):
        if self.data.df is None:
            QMessageBox.warning(self, "Нет данных", "Загрузите CSV")
            return
        r, c, agg, pivot, n = random_slice(self.data.df)
        self.olap_rows.setCurrentText(r)
        self.olap_cols.setCurrentText(c)
        self.olap_agg.setCurrentText(agg)
        self._show_pivot(pivot, (r, c), n)

    def do_drill(self):
        if not hasattr(self, "_pivot"):
            QMessageBox.warning(self, "OLAP", "Сначала постройте куб")
            return
        r, c = self.table_olap.currentRow(), self.table_olap.currentColumn()
        if r < 0 or c <= 0:
            QMessageBox.information(self, "OLAP", "Выделите числовую ячейку куба")
            return
        rows, cols = self._pivot_dims
        sel = drill(self.data.df, rows, cols,
                    self._pivot.index[r], self._pivot.columns[c - 1])
        self.lbl_drill.setText(f"Детализация: {rows}={self._pivot.index[r]}, "
                               f"{cols}={self._pivot.columns[c - 1]} — записей: {len(sel)}")
        show = sel.head(15)[["Store", "Date", config.TARGET, "Holiday_Flag"]]
        self._fill_table(self.table_drill, list(show.columns),
                         show.astype(str).values.tolist())

    #  ВКЛАДКА «Предсказания» 
    def _tab_predict(self):
        page = QWidget()
        layout = QHBoxLayout(page)

        box = QGroupBox("Введите значения признаков для прогноза Weekly_Sales")
        form = QFormLayout(box)
        self.model_choice = QComboBox()
        self.model_choice.addItems(["Случайный лес", "Линейная регрессия", "Нейросеть"])
        self.p_store = QComboBox()
        self.p_store.addItems([str(i) for i in range(1, 46)])
        self.p_temp = QDoubleSpinBox(); self.p_temp.setRange(-30, 120); self.p_temp.setValue(60)
        self.p_fuel = QDoubleSpinBox(); self.p_fuel.setRange(2, 5)
        self.p_fuel.setSingleStep(0.01); self.p_fuel.setValue(3.3)
        self.p_cpi = QDoubleSpinBox(); self.p_cpi.setRange(100, 250); self.p_cpi.setValue(200)
        self.p_unemp = QDoubleSpinBox(); self.p_unemp.setRange(3, 15)
        self.p_unemp.setSingleStep(0.1); self.p_unemp.setValue(8)
        self.p_year = QSpinBox(); self.p_year.setRange(2010, 2012); self.p_year.setValue(2011)
        self.p_month = QSpinBox(); self.p_month.setRange(1, 12); self.p_month.setValue(6)
        self.p_holiday = QCheckBox("Праздничная неделя")
        form.addRow("Модель:", self.model_choice)
        form.addRow("Store:", self.p_store)
        form.addRow("Temperature, F:", self.p_temp)
        form.addRow("Fuel_Price, $:", self.p_fuel)
        form.addRow("CPI:", self.p_cpi)
        form.addRow("Unemployment, %:", self.p_unemp)
        form.addRow("Year:", self.p_year)
        form.addRow("Month:", self.p_month)
        form.addRow("", self.p_holiday)
        layout.addWidget(box)

        right = QVBoxLayout()
        self.btn_pred = QPushButton("Прогнозировать")
        self.btn_pred.clicked.connect(self.do_predict)
        self.btn_reset = QPushButton("Сбросить значения")
        self.btn_reset.clicked.connect(self.reset_inputs)
        self.lbl_pred = QLabel("Результат появится здесь")
        self.lbl_pred.setStyleSheet("font-size: 15px; font-weight: bold;")
        right.addWidget(self.btn_pred)
        right.addWidget(self.btn_reset)
        right.addWidget(self.lbl_pred)
        right.addStretch()
        layout.addLayout(right)
        return page

    def reset_inputs(self):
        for w, v in ((self.p_temp, 60), (self.p_fuel, 3.3),
                     (self.p_cpi, 200), (self.p_unemp, 8)):
            w.setValue(v)
        self.p_year.setValue(2011)
        self.p_month.setValue(6)
        self.p_store.setCurrentIndex(0)
        self.p_holiday.setChecked(False)
        self.lbl_pred.setText("Результат появится здесь")

    def do_predict(self):
        if not self.models:
            QMessageBox.warning(self, "Нет модели", "Обучите модели на вкладке «Данные»")
            return
        name = self.model_choice.currentText()
        row = {"Store": int(self.p_store.currentText()),
               "Holiday_Flag": int(self.p_holiday.isChecked()),
               "Temperature": self.p_temp.value(),
               "Fuel_Price": self.p_fuel.value(),
               "CPI": self.p_cpi.value(),
               "Unemployment": self.p_unemp.value(),
               "Year": self.p_year.value(), "Month": self.p_month.value()}
        pred, ci = predict_one(self.models[name], self.columns, row)
        ci_text = f", ±{ci:,.0f} $" if ci else ""
        self.lbl_pred.setText(f"Прогноз недельных продаж: {pred:,.0f} ${ci_text}")
        self.db.add("Desktop", name, row, f"{pred:,.0f} $")

    # ВКЛАДКА «Результаты» 
    def _tab_results(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("Метрики качества моделей:"))
        self.table_res = self._empty_table()
        layout.addWidget(self.table_res)

        row = QHBoxLayout()
        row.addWidget(QLabel("Визуализация:"))
        self.res_view = QComboBox()
        self.res_view.addItems(["Диаграмма метрик", "Факт и прогноз",
                                "Важность признаков", "Корреляционная матрица"])
        self.btn_refresh = QPushButton("Обновить результаты")
        self.btn_refresh.clicked.connect(self.show_results)
        row.addWidget(self.res_view)
        row.addWidget(self.btn_refresh)
        layout.addLayout(row)

        self.fig_res, self.canvas_res = self._canvas()
        layout.addWidget(self.canvas_res)
        return page

    def show_results(self):
        if not self.metrics:
            QMessageBox.warning(self, "Нет метрик", "Обучите модели")
            return
        self._fill_table(self.table_res, ["Модель", "R2", "MSE", "RMSE", "MAE"],
                         [[n] + [f"{x:,.4f}" for x in v]
                          for n, v in self.metrics.items()])
        self.fig_res.clear()
        view = self.res_view.currentText()
        if view == "Диаграмма метрик":
            ax = self.fig_res.add_subplot(111)
            names = list(self.metrics)
            width = 0.35
            x = np.arange(len(names))
            ax.bar(x - width / 2, [self.metrics[n][0] for n in names],
                   width, label="R2", color="#2e6d31")
            ax.bar(x + width / 2, [1 - self.metrics[n][3] / self.y_test.max()
                                   for n in names], width, label="1-MAE/макс",
                   color="#8ce39a")
            ax.set_xticks(x)
            ax.set_xticklabels(names, fontsize=9)
            ax.set_ylim(0, 1)
            ax.legend()
            ax.set_title("Сравнение качества моделей")
        elif view == "Факт и прогноз":
            for i, (n, p) in enumerate(self.preds.items()):
                a = self.fig_res.add_subplot(1, len(self.preds), i + 1)
                a.scatter(self.y_test, p, s=8, alpha=0.5, color="#3d8b40")
                lims = [self.y_test.min(), self.y_test.max()]
                a.plot(lims, lims, "r--")
                a.set_title(n, fontsize=9)
                a.set_xlabel("Факт")
                a.set_ylabel("Прогноз")
        elif view == "Важность признаков":
            ax = self.fig_res.add_subplot(111)
            imp = pd.Series(self.models["Случайный лес"].feature_importances_,
                            index=self.columns).sort_values().tail(10)
            ax.barh(imp.index, imp.values, color="#3d8b40")
        else:
            ax = self.fig_res.add_subplot(111)
            cols = [config.TARGET, "Holiday_Flag", "Temperature",
                    "Fuel_Price", "CPI", "Unemployment", "Year", "Month"]
            corr = self.df_prepared[cols].corr()
            ax.imshow(corr, cmap="Greens", vmin=-1, vmax=1)
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(cols)))
            ax.set_yticklabels(cols, fontsize=7)
            for i in range(len(cols)):
                for j in range(len(cols)):
                    ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                            ha="center", va="center", fontsize=6)
        self.fig_res.tight_layout()
        self.canvas_res.draw()

    #  ВКЛАДКА «История» 
    def _tab_history(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        btn_refresh = QPushButton("Обновить текущие изменения")
        btn_refresh.clicked.connect(self.refresh_history)
        btn_clear = QPushButton("Очистить историю")
        btn_clear.clicked.connect(lambda: (self.db.clear(), self.refresh_history()))
        row.addWidget(btn_refresh)
        row.addWidget(btn_clear)
        layout.addLayout(row)
        self.table_hist = self._empty_table()
        layout.addWidget(self.table_hist)
        return page

    def refresh_history(self):
        rows = self.db.last(20)
        self._fill_table(self.table_hist,
                         ["ID", "Дата и время", "Источник", "Модель",
                          "Параметры", "Прогноз"],
                         [list(r) for r in rows])

    #  ВКЛАДКА «Справка»
    def _tab_help(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText(
            "Система анализа и прогнозирования продаж Walmart\n\n"
            "Программный комплекс для многомерного анализа продаж (OLAP) и\n"
            "прогнозирования недельных продаж магазинов Walmart методами\n"
            "машинного обучения.\n\n"
            "1. Данные — загрузка CSV, предобработка, обучение моделей,\n"
            "   массовый прогноз, экспорт.\n"
            "2. OLAP — сводные таблицы по измерениям Store, Year, Month,\n"
            "   Holiday_Flag с агрегациями mean/sum/min/max/count,\n"
            "   случайные срезы и drill-down.\n"
            "3. Предсказания — ввод признаков одной недели, выбор модели,\n"
            "   прогноз с оценкой уверенности; запись в history.db.\n"
            "4. Результаты — таблица метрик R2/MSE/RMSE/MAE и графики.\n"
            "5. История — последние операции из общей БД SQLite3,\n"
            "   включая запросы из Telegram-бота.\n"
            "6. Архитектура: desktop_app/ (интерфейс), bot/ (Telegram),\n"
            "   ml/ (ML-ядро), services/ (бизнес-логика), history.db.")
        layout.addWidget(text)
        return page
