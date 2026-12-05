"""화면 모양. 모니터 크기에 맞춰 글자·버튼 크기를 함께 키운다 (UI 배율).

배율은 앱을 켤 때 한 번 정한다: 설정의 화면 배율(0 = 자동) → 자동이면 모니터 작업 영역 크기로.
기준은 1920×1080 화면에서 1.0 (예전 크기 그대로), 2560×1440이면 약 1.3.
"""
from __future__ import annotations

SCALE = 1.0
SCALE_CHOICES = (("자동 (모니터 크기에 맞춤)", 0.0), ("100%", 1.0), ("115%", 1.15), ("130%", 1.3),
                 ("150%", 1.5), ("175%", 1.75))


def px(n: float) -> int:
    """기준(배율 1.0) 픽셀 값을 지금 배율로."""
    return max(1, round(n * SCALE))


def auto_scale(width: int, height: int) -> float:
    """작업 영역(작업 표시줄 뺀 논리 픽셀)에 맞는 배율. 작은 화면에서는 줄이지 않는다."""
    s = min(height / 1040, width / 1860)
    return round(min(2.0, max(1.0, s)), 2)


def set_scale(app, choice: float = 0.0) -> float:
    """배율을 정하고 스타일시트를 입힌다. 화면을 만들기 전에 불러야 한다."""
    global SCALE
    if choice and choice > 0:
        SCALE = choice
    else:
        g = app.primaryScreen().availableGeometry()
        SCALE = auto_scale(g.width(), g.height())
    f = app.font()
    f.setPixelSize(px(14))
    app.setFont(f)
    app.setStyleSheet(build_style())
    return SCALE


def build_style() -> str:
    p = px
    return f"""
QWidget {{ font-size: {p(14)}px; }}
QLabel#title {{ font-size: {p(21)}px; font-weight: bold; padding: {p(4)}px 0 {p(8)}px 0; }}
QLabel#sub {{ color: #666; }}
QLabel#hint {{ color: #c62828; padding-right: {p(10)}px; }}
QLabel#warn {{ color: #e65100; }}
QLabel#formLabel {{ font-weight: bold; color: #333; }}
QLabel#slotTitle {{ font-weight: bold; font-size: {p(15)}px; }}
QLabel#slotStatus {{ font-size: {p(15)}px; color: #666; }}
QLabel#slotStatus[state="ok"] {{ color: #2e7d32; font-weight: bold; }}
QLabel#slotStatus[state="bad"] {{ color: #c62828; font-weight: bold; }}
QLabel#busy {{ background: rgba(0, 0, 0, 160); color: white; border-radius: {p(6)}px;
              padding: {p(6)}px {p(12)}px; margin: {p(8)}px; }}
QFrame#card {{ background: white; border: 1px solid #dcdcdc; border-radius: {p(10)}px; }}
QFrame#card QLabel {{ background: transparent; }}
QFrame#slot {{ border: 2px dashed #b0b0b0; border-radius: {p(8)}px; }}
QFrame#slot:hover {{ border-color: #1f6feb; background: #f4f8ff; }}
QFrame#slot[state="bad"] {{ border: 2px solid #c62828; background: #fff5f5; }}
QFrame#thumb {{ border: 2px solid transparent; border-radius: {p(6)}px; background: #fafafa; }}
QFrame#thumb:hover {{ border-color: #b8cdf5; }}
QFrame#thumb[selected="true"] {{ border-color: #1f6feb; background: #eef4ff; }}
QFrame#saved {{ background: #e8f5e9; border: 1px solid #66bb6a; border-radius: {p(6)}px; }}
QFrame#saved QLabel {{ color: #1b5e20; font-weight: bold; }}
QGroupBox {{ font-weight: bold; border: 1px solid #d6d6d6; border-radius: {p(6)}px;
             margin-top: {p(12)}px; padding: {p(8)}px {p(6)}px {p(6)}px {p(6)}px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: {p(6)}px; padding: 0 {p(4)}px; }}
QGroupBox QLabel, QGroupBox QPushButton, QGroupBox QSpinBox {{ font-weight: normal; }}
QLineEdit, QComboBox, QSpinBox {{ padding: {p(3)}px {p(6)}px; }}
QCheckBox::indicator {{ width: {p(16)}px; height: {p(16)}px; }}
QSlider:horizontal {{ min-height: {p(26)}px; }}
QSlider::groove:horizontal {{ height: {p(5)}px; background: #d0d0d0; border-radius: {p(2)}px; }}
QSlider::sub-page:horizontal {{ background: #1f6feb; border-radius: {p(2)}px; }}
QSlider::handle:horizontal {{ background: white; border: 2px solid #1f6feb; width: {p(14)}px; height: {p(14)}px;
                             margin: -{p(7)}px 0; border-radius: {p(9)}px; }}
QSlider::handle:horizontal:hover {{ background: #eef4ff; }}
QPushButton {{ padding: {p(6)}px {p(14)}px; }}
QPushButton#primary {{ background: #1f6feb; color: white; border-radius: {p(6)}px; font-weight: bold;
                      padding: {p(6)}px {p(28)}px; font-size: {p(16)}px; }}
QPushButton#primary:disabled {{ background: #9db8e8; }}
QPushButton:checked {{ background: #1f6feb; color: white; border-radius: {p(6)}px; }}
QPushButton#tile, QPushButton#tileBig {{ background: white; border: 1px solid #c8c8c8; border-radius: {p(6)}px; }}
QPushButton#tileBig {{ font-size: {p(15)}px; font-weight: bold; }}
QPushButton#tile:hover, QPushButton#tileBig:hover {{ border-color: #1f6feb; }}
QPushButton#tile:checked, QPushButton#tileBig:checked {{ background: #1f6feb; color: white; border-color: #1f6feb; }}
QPushButton#choice {{ background: white; border: 1px solid #c8c8c8; border-radius: {p(6)}px; }}
QPushButton#choice:hover {{ border-color: #1f6feb; }}
QPushButton#choice:checked {{ background: #1f6feb; color: white; border-color: #1f6feb; }}
QPushButton#clearX {{ padding: 0; border-radius: {p(15)}px; font-weight: bold; }}
QPushButton#link {{ border: none; color: #1f6feb; background: transparent; padding: {p(2)}px {p(6)}px; }}
QPushButton#link:checked {{ color: #1f6feb; background: transparent; }}
QPushButton#fold {{ text-align: left; font-weight: bold; padding: {p(8)}px {p(10)}px; }}
QPushButton#fold:checked {{ background: #eef4ff; color: #1f3f8f; border: 1px solid #b8cdf5; }}
"""


STYLE = build_style()      # 예전 호출 방식(배율 1.0)
