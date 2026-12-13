"""Local labeling app for fetched CAPTCHAs.

The Flask app (``create_app``) lives in :mod:`clickcaptcha.labeler.web`, the
gateway fetcher in :mod:`clickcaptcha.labeler.fetch`, dataset handling in
:mod:`clickcaptcha.labeler.store`/:mod:`clickcaptcha.labeler.evaluation`, and
the CLI in :mod:`clickcaptcha.labeler.cli`.

Run it with ``python -m clickcaptcha.labeler`` after building
``clickcaptcha/webui``.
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
