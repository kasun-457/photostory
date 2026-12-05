"""설정 (설계서 5절). 사진관 PC에 JSON 한 파일로 저장한다. 손님 사진·보정 과정은 저장하지 않는다."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..core.session import LEVELS, PARTS


def config_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "PhotoStory"


@dataclass
class AppSettings:
    expert: bool = False
    default_level: str = "기본"
    default_parts: dict[str, float] = field(default_factory=lambda: {k: 1.0 for k in PARTS})
    output_dir: str = ""
    fixed_output: bool = False
    font_path: str = ""                # 비우면 기본 글꼴(나눔고딕 Bold)
    hidden_specs: list[str] = field(default_factory=list)
    disabled_steps: list[str] = field(default_factory=list)
    map_mode: str = "rule"             # 보정 방식: "rule" 규칙 / "learned" 학습 모델 (학습설계 3-6)
    learned_version: str = ""          # 학습 모델 버전 이름 (비우면 기본 = models/files/correction_map.onnx)
    last_purposes: list[str] = field(default_factory=list)
    auto_start: bool = True            # 필요한 사진이 모두 들어가고 얼굴 확인이 끝나면 바로 결과 화면으로
    ui_scale: float = 0.0              # 화면 배율 (글자·버튼 크기). 0 = 모니터 크기에 맞춰 자동

    @property
    def path(self) -> Path:
        return config_dir() / "settings.json"

    @property
    def specs_dir(self) -> Path:
        return config_dir() / "specs"

    @classmethod
    def load(cls) -> "AppSettings":
        s = cls()
        try:
            d = json.loads(s.path.read_text("utf-8"))
            known = cls.__dataclass_fields__
            s = cls(**{k: v for k, v in d.items() if k in known})
        except (OSError, ValueError, TypeError):
            pass
        if s.map_mode not in ("rule", "learned"):
            s.map_mode = "rule"
        if not isinstance(s.learned_version, str):
            s.learned_version = ""
        if s.default_level not in LEVELS:
            s.default_level = "기본"
        if not isinstance(s.ui_scale, (int, float)) or not 0 <= s.ui_scale <= 3:
            s.ui_scale = 0.0
        return s

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), "utf-8")
        os.replace(tmp, self.path)
