"""用于抓取到的验证码的本地标注应用。

Flask 应用（``create_app``）位于 :mod:`clickcaptcha.labeler.web`，
网关抓取器位于 :mod:`clickcaptcha.labeler.fetch`，数据集处理位于
:mod:`clickcaptcha.labeler.store`/:mod:`clickcaptcha.labeler.evaluation`，
命令行入口位于 :mod:`clickcaptcha.labeler.cli`。

构建 ``clickcaptcha/webui`` 后，可用 ``python -m clickcaptcha.labeler`` 启动。
"""

from .config import app_config_dir, default_inbox, default_samples, load_profile
from .evaluation import EVAL_TOLERANCE, compare_points
from .fetch import Fetcher
from .store import label_from_points, load_index, sanitize_code, save_sample
from .web import LabelerContext, create_app, create_site

__all__ = [
    "EVAL_TOLERANCE",
    "Fetcher",
    "LabelerContext",
    "app_config_dir",
    "compare_points",
    "create_app",
    "create_site",
    "default_inbox",
    "default_samples",
    "label_from_points",
    "load_index",
    "load_profile",
    "sanitize_code",
    "save_sample",
]
