"""标注器“训练”标签页使用的后台训练任务。"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path


class TrainingJob:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._log: deque[str] = deque(maxlen=400)
        self._returncode: int | None = None
        self._started_at = 0.0

    @property
    def running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def start(self, mode: str = "synthetic", steps: int = 800, batch: int = 32) -> bool:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return False
            root = Path(__file__).resolve().parents[2]
            models = root / "clickcaptcha" / "models"
            if mode == "finetune":
                init = models / "embedder.pt"
                if not init.is_file():
                    return False
                command = [
                    sys.executable,
                    "-m",
                    "clickcaptcha.trainer.train",
                    "--steps",
                    "0",
                    "--init",
                    str(init),
                    "--real-steps",
                    str(steps),
                    "--batch",
                    str(batch),
                    "--out",
                    str(models / "embedder_ft.pt"),
                ]
            elif mode == "vone":
                command = [
                    sys.executable,
                    "-m",
                    "clickcaptcha.trainer.train_vone",
                    "--epochs",
                    str(steps),
                    "--batch",
                    str(batch),
                    "--lr",
                    "0.001",
                    "--arch",
                    "bilstm",
                    "--case-insensitive",
                    "--img-width",
                    "200",
                    "--img-height",
                    "60",
                    "--val-fraction",
                    "0.2",
                    "--out",
                    str(models / "vone.pth"),
                ]
                init = root / "model_phis.pth"
                if init.is_file():
                    command += ["--init", str(init)]
            elif mode == "compare_vone":
                command = [
                    sys.executable,
                    "-m",
                    "clickcaptcha.trainer.compare_vone",
                    "--samples",
                    str(root / "datasets"),
                    "--epochs",
                    str(steps),
                    "--batch",
                    str(batch),
                    "--seeds",
                    "0,1",
                    "--arches",
                    "crnn,bilstm",
                    "--verified-only",
                    "--out-dir",
                    str(models / "compare-pilot"),
                ]
            elif mode == "detector":
                command = [
                    sys.executable,
                    "-m",
                    "clickcaptcha.trainer.train_detector",
                    "--steps",
                    str(steps),
                    "--batch",
                    str(max(4, batch // 4)),
                    "--out",
                    str(models / "detector.pt"),
                ]
            else:
                command = [
                    sys.executable,
                    "-m",
                    "clickcaptcha.trainer.train",
                    "--steps",
                    str(steps),
                    "--batch",
                    str(batch),
                    "--out",
                    str(models / "embedder.pt"),
                ]
            self._log.clear()
            self._returncode = None
            self._started_at = time.time()
            self._process = subprocess.Popen(
                command,
                cwd=str(root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        assert self._process.stdout is not None
        threading.Thread(target=self._read, args=(self._process,), daemon=True).start()
        return True

    def _read(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            with self._lock:
                self._log.append(line.rstrip())
        code = process.wait()
        with self._lock:
            self._returncode = code
            self._log.append(f"training exited with {code}")

    def status(self) -> dict:
        with self._lock:
            return {
                "running": self._process is not None and self._process.poll() is None,
                "returncode": self._returncode,
                "log": "\n".join(self._log),
                "seconds": round(time.time() - self._started_at, 1)
                if self._started_at
                else 0,
            }


training_job = TrainingJob()
