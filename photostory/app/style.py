STYLE = """
QWidget { font-size: 14px; }
QLabel#title { font-size: 20px; font-weight: bold; padding: 4px 0 8px 0; }
QLabel#sub { color: #666; }
QLabel#hint { color: #c62828; padding-right: 10px; }
QLabel#warn { color: #e65100; }
QLabel#slotTitle { font-weight: bold; font-size: 15px; }
QLabel#slotStatus { font-size: 15px; color: #666; }
QLabel#slotStatus[state="ok"] { color: #2e7d32; font-weight: bold; }
QLabel#slotStatus[state="bad"] { color: #c62828; font-weight: bold; }
QLabel#busy { background: rgba(0, 0, 0, 160); color: white; border-radius: 6px; padding: 6px 12px; margin: 8px; }
QFrame#slot { border: 2px dashed #b0b0b0; border-radius: 8px; }
QFrame#slot:hover { border-color: #1f6feb; background: #f4f8ff; }
QFrame#slot[state="bad"] { border: 2px solid #c62828; background: #fff5f5; }
QFrame#thumb { border: 2px solid transparent; border-radius: 6px; background: #fafafa; }
QFrame#thumb:hover { border-color: #b8cdf5; }
QFrame#thumb[selected="true"] { border-color: #1f6feb; background: #eef4ff; }
QFrame#saved { background: #e8f5e9; border: 1px solid #66bb6a; border-radius: 6px; }
QFrame#saved QLabel { color: #1b5e20; font-weight: bold; }
QPushButton { padding: 6px 14px; }
QPushButton#primary { background: #1f6feb; color: white; border-radius: 6px; font-weight: bold; padding: 6px 24px; }
QPushButton#primary:disabled { background: #9db8e8; }
QPushButton:checked { background: #1f6feb; color: white; border-radius: 6px; }
QPushButton#tile, QPushButton#tileBig { background: white; border: 1px solid #c8c8c8; border-radius: 6px; }
QPushButton#tileBig { font-size: 15px; font-weight: bold; }
QPushButton#tile:hover, QPushButton#tileBig:hover { border-color: #1f6feb; }
QPushButton#tile:checked, QPushButton#tileBig:checked { background: #1f6feb; color: white; border-color: #1f6feb; }
QPushButton#choice { background: white; border: 1px solid #c8c8c8; border-radius: 6px; }
QPushButton#choice:checked { background: #1f6feb; color: white; border-color: #1f6feb; }
QPushButton#clearX { padding: 0; border-radius: 15px; font-weight: bold; }
QPushButton#link { border: none; color: #1f6feb; background: transparent; padding: 2px 6px; }
QPushButton#link:checked { color: #1f6feb; background: transparent; }
QPushButton#fold { text-align: left; font-weight: bold; padding: 8px 10px; }
QPushButton#fold:checked { background: #eef4ff; color: #1f3f8f; border: 1px solid #b8cdf5; }
"""
