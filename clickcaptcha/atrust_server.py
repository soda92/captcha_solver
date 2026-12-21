"""aTrust 点击验证码的本地求解服务。

服务启动时一次性加载背景模板、YOLO 检测器和嵌入向量模型，之后通过回环
HTTP 接口接收验证码图片字节，返回 ``coordinates`` 与 ``confidence``。这样
``vpn-gui`` 不必为每次点击重新导入 PyTorch/Ultralytics 或加载权重。

只监听回环地址，不保存验证码图片，也不记录图片内容。
"""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

from flask import Flask, jsonify, request

from clickcaptcha import backgrounds
from clickcaptcha.backgrounds import DEFAULT_CLEAN_THRESHOLD
from clickcaptcha.embed_solver import load_embedder
from clickcaptcha.pipeline import (
    default_embedder_path,
    default_model_path,
    load_yolo,
    solve_image_bytes,
)

MAX_IMAGE_BYTES = 2 << 20
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def check_confidence(
    result: dict,
    *,
    min_confidence: float = 0.0,
    min_assignment_margin: float = 0.0,
) -> None:
    """低于置信度/分配 margin 阈值时拒绝提交，交由客户端回退或重试。"""
    confidence = float(result.get("confidence") or 0.0)
    if min_confidence > 0 and confidence < min_confidence:
        raise ValueError(
            f"confidence {confidence:.3f} below threshold {min_confidence:.3f}"
        )
    margins = result.get("point_assignment_margins") or []
    if min_assignment_margin > 0:
        if not margins:
            raise ValueError("assignment margin unavailable")
        min_margin = min(float(value) for value in margins)
        if min_margin < min_assignment_margin:
            raise ValueError(
                f"assignment margin {min_margin:.3f} below threshold "
                f"{min_assignment_margin:.3f}"
            )


class AtrustSolver:
    """已加载全部模型资源的线程安全求解器。"""

    def __init__(
        self,
        *,
        detector_path: Path | str | None = None,
        embedder_path: Path | str | None = None,
        background_path: Path | str | None = None,
        clean_threshold: int = DEFAULT_CLEAN_THRESHOLD,
        conf: float = 0.15,
        imgsz: int = 416,
        device: str = "cpu",
        min_confidence: float = 0.0,
        min_assignment_margin: float = 0.0,
        ocr_weight: float = 0.0,
    ) -> None:
        self.detector_path = Path(detector_path or default_model_path())
        self.embedder_path = Path(embedder_path or default_embedder_path())
        self.background_path = Path(
            background_path or backgrounds.default_background_model_path()
        )
        for label, path in (
            ("detector", self.detector_path),
            ("embedder", self.embedder_path),
            ("background", self.background_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"aTrust {label} model not found: {path}")

        self.model = load_yolo(self.detector_path)
        self.embedder = load_embedder(self.embedder_path)
        self.background_model = backgrounds.load_background_model(self.background_path)
        self.ocr_weight = max(0.0, float(ocr_weight))
        self.ocr = None
        if self.ocr_weight:
            from clickcaptcha.atrust.ocr import load_ocr_matcher

            self.ocr = load_ocr_matcher()
        self.clean_threshold = int(clean_threshold)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.min_confidence = max(0.0, float(min_confidence))
        self.min_assignment_margin = max(0.0, float(min_assignment_margin))
        self.version = f"{self.detector_path.stem}+{self.embedder_path.stem}"
        self._lock = threading.Lock()

    def info(self) -> dict:
        return {
            "model": self.version,
            "detector": self.detector_path.stem,
            "embedder": self.embedder_path.stem,
            "background": self.background_path.stem,
            "conf": self.conf,
            "imgsz": self.imgsz,
            "clean_threshold": self.clean_threshold,
            "min_confidence": self.min_confidence,
            "min_assignment_margin": self.min_assignment_margin,
            "ocr_weight": self.ocr_weight,
        }

    def solve(self, payload: bytes) -> dict:
        # Torch/Ultralytics 的模型对象不保证可并发调用，这里串行推理。
        with self._lock:
            result = solve_image_bytes(
                payload,
                self.model,
                conf=self.conf,
                imgsz=self.imgsz,
                device=self.device,
                background_model=self.background_model,
                clean_threshold=self.clean_threshold,
                embedder=self.embedder,
                ocr=self.ocr,
                ocr_weight=self.ocr_weight,
            )
        check_confidence(
            result,
            min_confidence=self.min_confidence,
            min_assignment_margin=self.min_assignment_margin,
        )
        return {
            "coordinates": result["coordinates"],
            "confidence": result["confidence"],
            "point_confidences": result.get("point_confidences") or [],
            "point_row_margins": result.get("point_row_margins") or [],
            "point_assignment_margins": result.get("point_assignment_margins") or [],
            "model": self.version,
        }


def create_app(solver, info: dict | None = None, *, logger=None) -> Flask:
    """构造仅含 ``/solve`` 与 ``/health`` 的 Flask 应用。"""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES
    model_info = dict(info or {})
    log = logger or app.logger

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", **model_info})

    @app.post("/solve")
    def solve():
        payload = request.get_data(cache=False)
        if not payload:
            return jsonify({"error": "empty image"}), 400
        try:
            answer = solver(payload)
        except ValueError as exc:
            return jsonify({"error": "captcha_not_solvable", "detail": str(exc)}), 422
        except RuntimeError as exc:
            log.warning("aTrust solver failed: %s", exc)
            return jsonify({"error": "captcha_not_solvable"}), 422
        except Exception:  # noqa: BLE001 - 服务边界，不能把堆栈返回给客户端
            log.exception("aTrust solver crashed")
            return jsonify({"error": "solver_error"}), 500
        return jsonify(answer)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify({"error": "image_too_large"}), 413

    return app


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="监听地址（只允许回环地址，默认 127.0.0.1）",
    )
    parser.add_argument(
        "--port", type=int, default=8099, help="监听端口；0 表示自动选择"
    )
    parser.add_argument("--detector", type=Path, default=None)
    parser.add_argument("--embedder", type=Path, default=None)
    parser.add_argument("--background", type=Path, default=None)
    parser.add_argument("--clean-threshold", type=int, default=DEFAULT_CLEAN_THRESHOLD)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--min-assignment-margin", type=float, default=0.0)
    parser.add_argument(
        "--ocr-weight",
        type=float,
        default=0.0,
        help="OCR 辅助匹配权重（0 为关闭；推荐 0.5，需要额外安装 ddddocr）",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from werkzeug.serving import make_server

    args = _parse_args(argv)
    if args.host not in LOOPBACK_HOSTS:
        raise SystemExit(
            f"refusing non-loopback host {args.host!r}; use 127.0.0.1, localhost or ::1"
        )
    if args.port < 0 or args.port > 65535:
        raise SystemExit(f"invalid port: {args.port}")

    print("loading aTrust models...", flush=True)
    solver = AtrustSolver(
        detector_path=args.detector,
        embedder_path=args.embedder,
        background_path=args.background,
        clean_threshold=args.clean_threshold,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        min_confidence=args.min_confidence,
        min_assignment_margin=args.min_assignment_margin,
        ocr_weight=args.ocr_weight,
    )
    app = create_app(solver.solve, solver.info())
    server = make_server(args.host, args.port, app, threaded=True)
    print(
        f"aTrust solver ready: http://{args.host}:{server.server_port}/solve "
        f"({solver.version})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
