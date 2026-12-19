"""标注器统计与点击模型准确率聚合。"""

from __future__ import annotations

from pathlib import Path

from ..box_suggestions import evaluate_saved_click_suggestion
from ..config import inbox_images, load_fetch_state
from ..evaluation import load_calibration
from ..store import load_index


def stats(
    samples_root: Path, provider: str, inbox: Path, fetcher, prefetch: int
) -> dict:
    """汇总队列、标注数量、模型接受率和抓取状态。"""
    entries = load_index(samples_root, provider)
    default_kind = "text" if provider == "vone" else "click"

    def kind_of(entry: dict) -> str:
        return entry.get("kind") or default_kind

    click = sum(1 for e in entries if kind_of(e) == "click")
    text = sum(1 for e in entries if kind_of(e) == "text")
    accepted = 0
    edited = 0
    point_accepted = [0, 0, 0]
    point_total = [0, 0, 0]
    for entry in entries:
        if kind_of(entry) != "click":
            continue
        outcome, outcomes = evaluate_saved_click_suggestion(entry)
        if outcome == "accepted":
            accepted += 1
        elif outcome == "edited":
            edited += 1
        if not (
            isinstance(outcomes, list)
            and len(outcomes) >= 3
            and all(item in ("accepted", "edited") for item in outcomes[:3])
        ):
            continue
        for index in range(3):
            point_total[index] += 1
            if outcomes[index] == "accepted":
                point_accepted[index] += 1
    assisted = accepted + edited
    state = load_fetch_state(inbox)
    calibration = load_calibration()
    return {
        "queue": len(inbox_images(inbox)),
        "labeled_click": click,
        "labeled_text": text,
        "model_accuracy": {
            "accepted": accepted,
            "edited": edited,
            "assisted": assisted,
            "manual": max(0, click - assisted),
            "rate": round(accepted / assisted, 4) if assisted else None,
            "points": [
                {
                    "order": index + 1,
                    "accepted": point_accepted[index],
                    "total": point_total[index],
                    "rate": (
                        round(point_accepted[index] / point_total[index], 4)
                        if point_total[index]
                        else None
                    ),
                }
                for index in range(3)
            ],
        },
        "fetch": {
            "date": state.get("date", ""),
            "count": int(state.get("count", 0)),
            "max": fetcher.max_per_day if fetcher else 0,
        },
        "interval": fetcher.interval if fetcher else 0,
        "prefetch": prefetch,
        "calibration": calibration,
    }
