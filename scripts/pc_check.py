"""학습할 컴퓨터를 확인한다: CPU, 메모리, 디스크, GPU, 설치된 학습 도구. 아무것도 설치하지 않는다.

실행: python scripts/pc_check.py
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"(실행 못 함: {error})"


def memory_gb() -> float | None:
    if sys.platform != "win32":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullTotalPhys / 1024**3


def main() -> None:
    print("python", sys.version.split()[0], sys.executable)
    print("machine", platform.platform())
    print("cpu_count (논리 코어)", os.cpu_count())
    if sys.platform == "win32":
        print(run(["powershell", "-NoProfile", "-Command",
                   "Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors"]))
    gb = memory_gb()
    if gb:
        print(f"memory {gb:.1f} GB")
    free = shutil.disk_usage(Path(__file__).resolve().parents[1]).free / 1024**3
    print(f"disk free {free:.1f} GB")
    print("=== nvidia-smi")
    print(run(["nvidia-smi"]) or "(출력 없음: NVIDIA GPU나 드라이버가 없을 수 있음)")
    print("=== 학습 도구")
    for name in ("torch", "stable_baselines3", "sb3_contrib", "gymnasium", "numpy"):
        try:
            module = __import__(name)
            print(name, getattr(module, "__version__", "?"))
        except ImportError:
            print(name, "없음")
    try:
        import torch

        print("cuda", torch.cuda.is_available(), torch.version.cuda)
        if torch.cuda.is_available():
            print("gpu", torch.cuda.get_device_name(0))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
