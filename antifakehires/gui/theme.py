"""Modern dark studio theme for AntiFakeHiRes."""

DARK_STYLESHEET = """
QWidget {
    background-color: #11141a;
    color: #e5e7eb;
    font-family: "Segoe UI", "Yu Gothic UI", "Meiryo UI", sans-serif;
    font-size: 13px;
}

QMainWindow {
    background-color: #0d1015;
}

QToolBar {
    background-color: #161a23;
    border-bottom: 1px solid #262d3d;
    padding: 6px 10px;
    spacing: 6px;
}

QPushButton {
    background-color: #1f2633;
    border: 1px solid #303a4f;
    border-radius: 6px;
    padding: 6px 14px;
    color: #e5e7eb;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #283142;
    border-color: #38bdf8;
}

QPushButton:pressed {
    background-color: #1a212d;
}

QPushButton:disabled {
    color: #64748b;
    background-color: #161a22;
    border-color: #222834;
}

QPushButton#primaryBtn {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
    font-weight: 600;
}

QPushButton#primaryBtn:hover {
    background-color: #0ea5e9;
}

QPushButton#dangerBtn {
    background-color: #7f1d1d;
    border-color: #ef4444;
    color: #fee2e2;
}

QPushButton#dangerBtn:hover {
    background-color: #991b1b;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #181c24;
    border: 1px solid #2c3547;
    border-radius: 5px;
    padding: 5px 8px;
    color: #f1f5f9;
    selection-background-color: #0284c7;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #38bdf8;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QTableWidget, QTreeWidget, QListWidget {
    background-color: #141820;
    alternate-background-color: #181d27;
    border: 1px solid #252c3b;
    border-radius: 6px;
    gridline-color: #212836;
    selection-background-color: #1e3a5f;
    selection-color: #f8fafc;
}

QTableWidget::item {
    padding: 4px 6px;
}

QHeaderView::section {
    background-color: #1b202b;
    color: #94a3b8;
    border: none;
    border-right: 1px solid #262d3d;
    border-bottom: 1px solid #262d3d;
    padding: 6px 8px;
    font-weight: 600;
    font-size: 12px;
}

QTabWidget::pane {
    border: 1px solid #252c3b;
    border-radius: 6px;
    background-color: #141820;
    top: -1px;
}

QTabBar::tab {
    background-color: #181c24;
    color: #94a3b8;
    border: 1px solid #252c3b;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 16px;
    margin-right: 3px;
    font-weight: 500;
}

QTabBar::tab:selected {
    background-color: #141820;
    color: #38bdf8;
    border-bottom: 2px solid #38bdf8;
    font-weight: 600;
}

QTabBar::tab:hover:!selected {
    color: #e2e8f0;
    background-color: #1e2430;
}

QFrame#metricCard {
    background-color: #181d27;
    border: 1px solid #273042;
    border-radius: 8px;
}

QFrame#verdictBanner {
    background-color: #181d27;
    border: 1px solid #2c3547;
    border-radius: 8px;
}

QGroupBox {
    border: 1px solid #262e3f;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 12px;
    font-weight: 600;
    color: #cbd5e1;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 6px;
    left: 10px;
}

QProgressBar {
    background-color: #1a202c;
    border: 1px solid #2b3446;
    border-radius: 5px;
    text-align: center;
    color: #f8fafc;
    font-size: 11px;
    height: 16px;
}

QProgressBar::chunk {
    background-color: #0284c7;
    border-radius: 4px;
}

QScrollBar:vertical {
    background: #11141a;
    width: 10px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #2e374a;
    border-radius: 5px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background: #3f4b63;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QStatusBar {
    background-color: #141820;
    border-top: 1px solid #252c3b;
    color: #94a3b8;
}
"""
