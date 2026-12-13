"""Background training job used by the labeler's Train tab."""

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

    def start(self, steps: int = 800, batch: int = 32) -> bool:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return False
            root = Path(__file__).resolve().parents[2]
            command = [
                sys.executable,
                "-m",
                "clickcaptcha.trainer.train",
                "--steps",
                str(steps),
                "--batch",
                str(batch),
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
                "seconds": round(time.time() - self._started_at, 1) if self._started_at else 0,
            }


training_job = TrainingJob()
