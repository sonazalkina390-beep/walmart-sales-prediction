import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication

from desktop_app.main_window import WalmartApp

app = QApplication(sys.argv)
app.setStyle("Fusion")

THEME = """
QWidget { background-color: #22301f; color: #e8f0e4; font-size: 14px; }
QMainWindow, QTabWidget::pane { background-color: #22301f; border: 1px solid #354a30; }
QTabBar::tab { background: #354a30; color: #cfe0c8; padding: 8px 22px;
    margin-right: 3px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { background: #4caf50; color: white; }
QTabBar::tab:hover { background: #3e5c39; }
QGroupBox { border: 1px solid #4caf50; border-radius: 8px;
    margin-top: 12px; padding: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #8ce39a; }
QPushButton { background-color: #3d8b40; color: white; border: none;
    border-radius: 6px; padding: 8px 18px; font-weight: bold; }
QPushButton:hover { background-color: #4caf50; }
QPushButton:pressed { background-color: #2e6d31; }
QPushButton:disabled { background-color: #46543f; color: #8a9a84; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #2c3d28; border: 1px solid #4a5f44;
    border-radius: 4px; padding: 5px; color: #eef4ec; }
QTableWidget { background-color: #2a3a26; alternate-background-color: #31422c;
    gridline-color: #455a3e; }
QHeaderView::section { background-color: #3a4d34; color: #e8f0e4;
    padding: 5px; border: 1px solid #4a5f44; }
QPlainTextEdit { background-color: #2a3a26; border: 1px solid #4a5f44; }
"""
app.setStyleSheet(THEME)

window = WalmartApp()
window.show()
sys.exit(app.exec())
