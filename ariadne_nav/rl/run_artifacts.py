"""학습 실행 폴더와 기록 파일. torch·sb3 없이 쓸 수 있다.

- 실행 폴더는 새로 만들기만 한다. 같은 이름이 있으면 멈추고, 있던 결과를 덮어쓰지 않는다.
- run.json은 임시 파일에 다 쓴 뒤 바꿔 끼운다. 중간에 끊겨도 앞의 온전한 기록이 남는다.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def code_version() -> str | None:
    """지금 코드의 git 커밋. 커밋 뒤에 바뀐 파일이 있으면 뒤에 +dirty를 붙인다. git이 없으면 None."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=30)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if head.returncode != 0:
        return None
    return head.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


def create_run_directory(root: Path, name: str) -> Path:
    """새 실행 폴더를 만든다. 이미 있으면 덮어쓰지 않고 에러를 낸다."""
    if not name or name in (".", "..") or any(c in name for c in ("/", "\\", ":")):
        raise ValueError("실행 이름은 경로가 아닌 폴더 이름 하나여야 합니다")
    root.mkdir(parents=True, exist_ok=True)
    out = root / name
    try:
        out.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"이미 있는 실행은 덮어쓸 수 없습니다: {out}. 새 --name을 주세요") from exc
    return out


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """JSON을 임시 파일에 다 쓰고 디스크에 내린 뒤에 바꿔 끼운다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
