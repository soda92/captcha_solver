import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from clickcaptcha.labeler import create_app, load_index, save_sample
from clickcaptcha.labeler.boxes import (
    _assign_yolo_boxes,
    _nearest_yolo_box,
    backfill_boxes,
    boxes_from_proposal,
    clean_stored_boxes,
    click_suggestion_outcome,
    click_suggestion_point_outcomes,
    evaluate_saved_click_suggestion,
    export_boxes,
    normalize_boxes,
    normalize_click_suggestion,
    normalize_prompt_chars,
)
from clickcaptcha.labeler.geometry import (
    dedupe_detection_boxes,
    dedupe_glyph_boxes,
)
from clickcaptcha.labeler.proposal_detectors import resolve_proposal_yolo


def sample_boxes():
    return [
        {"role": "prompt", "order": 1, "box": [5, 82, 15, 92], "source": "caption"},
        {"role": "prompt", "order": 2, "box": [20, 82, 30, 92], "source": "caption"},
        {"role": "glyph", "target_order": 1, "box": [10, 10, 30, 30], "angle": 12.0},
        {"role": "glyph", "target_order": 2, "box": [40, 10, 60, 30], "angle": -5.0},
        {"role": "glyph", "box": [70, 40, 90, 60], "source": "detector"},
    ]


class BoxHelpersTest(unittest.TestCase):
    def test_normalize_boxes_clamps_validates_and_dedupes(self):
        boxes = normalize_boxes(
            [
                {
                    "role": "prompt",
                    "order": "2",
                    "box": [-5, 10, 20, 999],
                    "char": "A",
                    "source": "caption",
                    "reviewed": True,
                },
                {
                    "role": "glyph",
                    "target_order": "1",
                    "box": [10, 20, 30, 40],
                    "angle": 12.345,
                },
                {"role": "glyph", "box": [10, 20, 30, 40], "source": "detector"},
                {"role": "glyph", "box": [10, 20, 30, 40], "source": "dup"},
                {"role": "weird", "box": [1, 2, 3, 4], "source": "manual"},
                {"role": "glyph", "box": "bad"},
                "not a dict",
            ],
            100,
            80,
        )
        self.assertEqual(len(boxes), 4)
        self.assertEqual(boxes[0]["box"], [0, 10, 20, 79])
        self.assertEqual(boxes[0]["order"], 2)
        self.assertEqual(boxes[0]["char"], "A")
        self.assertTrue(boxes[0]["reviewed"])
        self.assertEqual(boxes[1]["target_order"], 1)
        self.assertEqual(boxes[1]["angle"], 12.3)
        self.assertEqual(boxes[2]["role"], "glyph")
        self.assertEqual(boxes[2]["source"], "detector")
        self.assertEqual(boxes[3]["role"], "glyph")
        self.assertEqual(boxes[3]["source"], "manual")

    def test_normalize_boxes_accepts_empty_and_caps(self):
        self.assertEqual(normalize_boxes(None, 50, 50), [])
        many = [{"role": "glyph", "box": [i, i, i + 5, i + 5]} for i in range(100)]
        self.assertEqual(len(normalize_boxes(many, 200, 200)), 64)

    def test_nearest_yolo_box_prefers_containing_and_respects_used(self):
        boxes = [
            (10.0, 10.0, 40.0, 45.0, 0.9),
            (60.0, 10.0, 90.0, 45.0, 0.8),
            (110.0, 10.0, 140.0, 45.0, 0.7),
        ]
        self.assertEqual(_nearest_yolo_box([25, 25], boxes, set()), 0)
        self.assertEqual(_nearest_yolo_box([25, 25], boxes, {0}), None)
        self.assertEqual(_nearest_yolo_box([65, 25], boxes, set()), 1)
        self.assertEqual(_nearest_yolo_box([180, 80], boxes, set()), None)

    def test_assign_yolo_boxes_handles_overlap_by_center_distance(self):
        boxes = [
            (0.0, 0.0, 60.0, 60.0, 0.9),  # higher confidence, center (30, 30)
            (20.0, 0.0, 80.0, 60.0, 0.8),  # center (50, 30)
        ]
        # 两个点都落在两个重叠框内；先给下面的点，也不应被高置信度上框抢走。
        self.assertEqual(_assign_yolo_boxes([[55, 30], [25, 30]], boxes), [1, 0])
        self.assertEqual(_assign_yolo_boxes([[25, 30]], boxes), [0])
        self.assertEqual(_assign_yolo_boxes([], boxes), [])
        self.assertEqual(_assign_yolo_boxes([[300, 300]], boxes), [None])

    def test_prompt_chars(self):
        self.assertEqual(normalize_prompt_chars(" A b\nC "), ["A", "b", "C"])
        self.assertEqual(normalize_prompt_chars([" 中 ", "", "文"]), ["中", "文"])
        self.assertEqual(normalize_prompt_chars(None), [])

    def test_resolve_proposal_yolo_rejects_unsafe_names(self):
        for name in (
            "../atrust_yolo_smoke2.pt",
            "models/atrust_yolo_smoke2.pt",
            "atrust_yolo_smoke2.onnx",
            "other.pt",
        ):
            self.assertIsNone(resolve_proposal_yolo(name))

    def test_click_suggestion_outcome_ignores_minor_moves(self):
        boxes = [[10, 10, 30, 30], [40, 10, 60, 30], [70, 10, 90, 30]]
        points = [[20, 20], [50, 20], [80, 20]]
        self.assertEqual(click_suggestion_outcome(points, boxes), "accepted")
        self.assertEqual(
            click_suggestion_outcome(points, boxes, points),
            "accepted",
        )
        self.assertEqual(
            click_suggestion_outcome([[16, 24], [53, 16], [75, 18]], boxes, points),
            "accepted",
        )
        self.assertEqual(
            click_suggestion_outcome([[20, 20], [54, 20], [86, 24]], boxes, points),
            "edited",
        )
        self.assertEqual(
            click_suggestion_outcome([[50, 20], [20, 20], [80, 20]], boxes, points),
            "edited",
        )
        self.assertEqual(
            click_suggestion_outcome([[20, 20], [50, 20]], boxes, points),
            "edited",
        )
        suggestion = normalize_click_suggestion(
            {
                "model": "atrust_yolo_smoke2.pt",
                "confidence": 0.61,
                "points": points,
                "boxes": boxes,
            },
            [[50, 20], [20, 20], [80, 20]],
        )
        self.assertEqual(suggestion["outcome"], "edited")
        self.assertEqual(suggestion["confidence"], 0.61)

        # 移动到同一目标框另一角/另一字形也算 edited，而不是仅凭框内判断。
        box3 = [49, 29, 80, 61]
        suggested3 = [[20, 20], [50, 20], [65, 45]]
        final3 = [[20, 20], [50, 20], [82, 28]]
        self.assertEqual(
            click_suggestion_outcome(
                final3, [[10, 10, 30, 30], [40, 10, 60, 30], box3], suggested3
            ),
            "edited",
        )
        self.assertEqual(
            click_suggestion_point_outcomes(
                final3, [[10, 10, 30, 30], [40, 10, 60, 30], box3], suggested3
            ),
            ["accepted", "accepted", "edited"],
        )
        self.assertEqual(
            evaluate_saved_click_suggestion(
                {
                    "points": final3,
                    "suggestion_points": suggested3,
                    "suggestion_boxes": [[10, 10, 30, 30], [40, 10, 60, 30], box3],
                    "suggestion_outcome": "accepted",
                    "suggestion_point_outcomes": [
                        "accepted",
                        "accepted",
                        "accepted",
                    ],
                }
            ),
            ("edited", ["accepted", "accepted", "edited"]),
        )

    def test_dedupe_glyph_boxes_prefers_click_and_merges_target_order(self):
        boxes = [
            {"role": "prompt", "order": 1, "box": [1, 1, 5, 5], "source": "caption"},
            {
                "role": "glyph",
                "box": [151, 21, 187, 58],
                "target_order": 1,
                "angle": 12.0,
                "source": "match",
            },
            {"role": "glyph", "box": [161, 30, 185, 52], "source": "detector"},
            {
                "role": "glyph",
                "box": [76, 65, 108, 95],
                "target_order": 2,
                "angle": -5.0,
                "source": "match",
            },
            {"role": "glyph", "box": [88, 66, 119, 93], "source": "yolo"},
        ]
        result = dedupe_glyph_boxes(boxes, points=[[169, 41], [87, 78]])
        glyphs = [item for item in result if item["role"] == "glyph"]
        self.assertEqual(len(glyphs), 2)
        by_order = {item["target_order"]: item for item in glyphs}
        self.assertEqual(by_order[1]["box"], [161, 30, 185, 52])
        self.assertEqual(by_order[1]["angle"], 12.0)
        self.assertEqual(by_order[2]["box"], [76, 65, 108, 95])
        self.assertEqual(by_order[2]["angle"], -5.0)

    def test_dedupe_detection_boxes_suppresses_nested_and_caps(self):
        boxes = [
            (10.0, 10.0, 50.0, 50.0, 0.9),
            (20.0, 20.0, 40.0, 40.0, 0.8),  # 完全嵌套在第一个框内
            (60.0, 10.0, 80.0, 30.0, 0.7),
            (90.0, 10.0, 110.0, 30.0, 0.6),
        ]
        result = dedupe_detection_boxes(boxes, max_boxes=2)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][:4], (10.0, 10.0, 50.0, 50.0))
        self.assertEqual(result[1][:4], (60.0, 10.0, 80.0, 30.0))

    def test_boxes_from_proposal(self):
        boxes = normalize_boxes(
            boxes_from_proposal(
                {
                    "prompt_boxes": [{"order": 1, "box": [1, 2, 3, 4]}],
                    "target_boxes": [{"order": 1, "box": [10, 20, 30, 40], "angle": 5}],
                    "glyph_boxes": [{"box": [50, 60, 70, 80], "source": "detector"}],
                }
            ),
            100,
            100,
        )
        self.assertEqual([item["role"] for item in boxes], ["prompt", "glyph", "glyph"])
        self.assertEqual(boxes[0]["source"], "caption")
        self.assertEqual(boxes[1]["target_order"], 1)
        self.assertEqual(boxes[1]["angle"], 5.0)
        self.assertEqual(boxes[2]["source"], "detector")


class BoxAPITest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inbox = self.root / "inbox"
        self.samples = self.root / "samples"
        self.webui = self.root / "webui"
        self.inbox.mkdir()
        self.webui.mkdir()
        (self.webui / "index.html").write_text("<html>ok</html>", encoding="utf-8")
        self.image = self.inbox / "one.jpg"
        Image.new("RGB", (120, 90), "white").save(self.image, format="JPEG")
        self.app = create_app(
            inbox=self.inbox,
            sample_root=self.samples,
            provider="atrust",
            mode="click",
            webui=self.webui,
            fetcher=None,
            prefetch=4,
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_keeps_reviewed_boxes_and_fills_missing(self):
        proposal = {
            "photo_start": 75,
            "prompt_boxes": [
                {"order": 1, "box": [1, 76, 8, 84]},
                {"order": 2, "box": [10, 76, 18, 84]},
            ],
            "target_boxes": [
                {"order": 1, "box": [15, 10, 35, 30], "angle": 4},
                {"order": 2, "box": [45, 10, 65, 30], "angle": -7},
            ],
            "glyph_boxes": [{"box": [80, 50, 95, 70], "source": "detector"}],
        }
        payload = {
            "name": "one.jpg",
            "points": [[15, 20], [50, 20]],
            "boxes": [
                {
                    "role": "prompt",
                    "order": 1,
                    "box": [2, 77, 9, 85],
                    "source": "caption",
                },
                {
                    "role": "glyph",
                    "target_order": 1,
                    "box": [14, 9, 36, 31],
                    "angle": 4,
                    "source": "match",
                },
                {
                    "role": "glyph",
                    "box": [82, 52, 93, 68],
                    "source": "manual",
                },
            ],
            "prompt_chars": "甲乙",
            "photo_start": 0,
            "boxes_source": "review",
        }
        with patch(
            "clickcaptcha.labeler.web.propose_boxes", return_value=proposal
        ) as propose:
            response = self.client.post("/api/save", json=payload)

        self.assertEqual(response.status_code, 200)
        propose.assert_called_once()
        entries = load_index(self.samples, "atrust")
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["boxes_source"], "review")
        self.assertEqual(entry["photo_start"], 75)
        self.assertEqual(entry["prompt_chars"], ["甲", "乙"])
        self.assertEqual(len(entry["boxes"]), 5)
        prompt1 = [
            b for b in entry["boxes"] if b["role"] == "prompt" and b["order"] == 1
        ]
        self.assertEqual(len(prompt1), 1)
        self.assertEqual(prompt1[0]["box"], [2, 77, 9, 85])
        prompt2 = [b for b in entry["boxes"] if b.get("order") == 2]
        self.assertEqual(len(prompt2), 1)
        self.assertEqual(prompt2[0]["box"], [10, 76, 18, 84])
        target1 = [b for b in entry["boxes"] if b.get("target_order") == 1]
        self.assertEqual(target1[0]["box"], [14, 9, 36, 31])
        target2 = [b for b in entry["boxes"] if b.get("target_order") == 2]
        self.assertEqual(target2[0]["box"], [45, 10, 65, 30])
        manual = [b for b in entry["boxes"] if b.get("source") == "manual"]
        self.assertEqual(len(manual), 1)

    def test_save_records_click_suggestion_outcome(self):
        payload = {
            "name": "one.jpg",
            "points": [[20, 20], [50, 20], [80, 20]],
            "boxes": [
                {"role": "prompt", "order": 1, "box": [5, 72, 15, 82], "source": "caption"},
                {"role": "prompt", "order": 2, "box": [25, 72, 35, 82], "source": "caption"},
                {"role": "prompt", "order": 3, "box": [45, 72, 55, 82], "source": "caption"},
                {"role": "glyph", "target_order": 1, "box": [10, 10, 30, 30], "source": "yolo"},
                {"role": "glyph", "target_order": 2, "box": [40, 10, 60, 30], "source": "yolo"},
                {"role": "glyph", "target_order": 3, "box": [70, 10, 90, 30], "source": "yolo"},
            ],
            "photo_start": 70,
            "boxes_source": "review",
            "suggestion": {
                "model": "atrust_yolo_smoke2.pt",
                "confidence": 0.55,
                "points": [[20, 20], [50, 20], [80, 20]],
                "point_confidences": [0.8, 0.7, 0.6],
                "point_assignment_margins": [0.12, 0.08, 0.04],
                "boxes": [[10, 10, 30, 30], [40, 10, 60, 30], [70, 10, 90, 30]],
            },
        }
        response = self.client.post("/api/save", json=payload)
        self.assertEqual(response.status_code, 200)
        entry = load_index(self.samples, "atrust")[0]
        self.assertEqual(entry["suggestion_outcome"], "accepted")
        self.assertEqual(entry["suggestion_model"], "atrust_yolo_smoke2.pt")
        self.assertEqual(len(entry["suggestion_boxes"]), 3)
        self.assertEqual(entry["suggestion_point_confidences"], [0.8, 0.7, 0.6])
        self.assertEqual(
            entry["suggestion_point_margins"], [0.12, 0.08, 0.04]
        )
        self.assertEqual(
            entry["suggestion_point_outcomes"],
            ["accepted", "accepted", "accepted"],
        )
        stats = self.client.get("/api/stats").get_json()
        self.assertEqual(stats["model_accuracy"]["accepted"], 1)
        self.assertEqual(stats["model_accuracy"]["edited"], 0)
        self.assertEqual(stats["model_accuracy"]["rate"], 1.0)
        self.assertEqual(
            [point["rate"] for point in stats["model_accuracy"]["points"]],
            [1.0, 1.0, 1.0],
        )

    def test_propose_endpoint_and_errors(self):
        with patch(
            "clickcaptcha.labeler.web.propose_boxes",
            return_value={"prompt_boxes": [], "target_boxes": [], "glyph_boxes": []},
        ):
            response = self.client.post(
                "/api/propose", json={"name": "one.jpg", "points": [[1, 2]]}
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["prompt_boxes"], [])
        self.assertEqual(
            self.client.post("/api/propose", json={"name": "../one.jpg"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/propose", json={"name": "missing.jpg"}).status_code,
            404,
        )

    def test_propose_models_list_and_selected_model(self):
        with patch(
            "clickcaptcha.labeler.web.list_proposal_yolo_models",
            return_value=[{"id": "atrust_yolo_experimental.pt", "default": False}],
        ):
            listed = self.client.get("/api/propose/models")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(
            listed.get_json()["models"][0]["id"], "atrust_yolo_experimental.pt"
        )
        proposal = {"prompt_boxes": [], "target_boxes": [], "glyph_boxes": []}
        with patch(
            "clickcaptcha.labeler.web.resolve_proposal_yolo",
            return_value=self.image,
        ), patch(
            "clickcaptcha.labeler.web.propose_boxes", return_value=proposal
        ) as propose:
            response = self.client.post(
                "/api/propose",
                json={
                    "name": "one.jpg",
                    "model": "atrust_yolo_experimental.pt",
                },
            )
        self.assertEqual(response.status_code, 200)
        propose.assert_called_once_with(
            self.image, [], detector_model="atrust_yolo_experimental.pt"
        )
        with patch(
            "clickcaptcha.labeler.web.resolve_proposal_yolo", return_value=None
        ):
            invalid = self.client.post(
                "/api/propose",
                json={"name": "one.jpg", "model": "unknown.pt"},
            )
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(invalid.get_json()["code"], "invalid_model")

    def test_bg_clean_endpoint_returns_transparent_png(self):
        rgba = np.zeros((90, 120, 4), dtype=np.uint8)
        rgba[10:20, 10:20] = [255, 255, 255, 255]
        template = SimpleNamespace(index=2)
        with patch(
            "clickcaptcha.labeler.web.backgrounds.load_default_background_model",
            return_value=object(),
        ), patch(
            "clickcaptcha.labeler.web.backgrounds.transparent_image",
            return_value=(rgba, template),
        ):
            response = self.client.post(
                "/api/bg-clean", json={"name": "one.jpg"}
            )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["matched"])
        self.assertEqual(payload["template"], 2)
        self.assertTrue(payload["image"].startswith("data:image/png;base64,"))

    def test_atrust_models_endpoint_returns_sections(self):
        response = self.client.get("/api/atrust/models")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("models", payload)
        self.assertIn("background", payload)
        self.assertIn("embedder", payload)
        self.assertIn("dataset", payload)

    def test_detect_endpoint_returns_ordered_points_and_proposal(self):
        points = [[11, 22], [33, 44], [55, 66]]
        proposal = {
            "photo_start": 80,
            "prompt_boxes": [{"order": 1, "box": [1, 82, 10, 92]}],
            "target_boxes": [
                {"order": 1, "box": [5, 15, 18, 28], "source": "yolo"}
            ],
            "glyph_boxes": [{"box": [70, 40, 90, 60], "source": "yolo"}],
        }
        with patch(
            "clickcaptcha.labeler.web.resolve_proposal_yolo",
            return_value=self.image,
        ), patch(
            "clickcaptcha.labeler.web.load_proposal_yolo_model",
            return_value=object(),
        ), patch(
            "clickcaptcha.pipeline.solve_image",
            return_value={"coordinates": points, "confidence": 0.72},
        ), patch(
            "clickcaptcha.labeler.web.propose_boxes", return_value=proposal
        ) as propose:
            response = self.client.post(
                "/api/detect",
                json={
                    "name": "one.jpg",
                    "model": "atrust_yolo_experimental.pt",
                },
            )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["points"], points)
        self.assertEqual(payload["confidence"], 0.72)
        self.assertEqual(payload["proposal"]["target_boxes"], proposal["target_boxes"])
        propose.assert_called_once_with(
            self.image,
            points,
            detector_model="atrust_yolo_experimental.pt",
        )

    def test_backfill_adds_boxes_once(self):
        image = self.root / "backfill.png"
        Image.new("RGB", (100, 100), "white").save(image)
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=image,
            gateway="g",
            kind="click",
            points=[[10, 20], [40, 20]],
        )
        proposal = {
            "photo_start": 80,
            "prompt_boxes": [
                {"order": 1, "box": [5, 82, 15, 92]},
                {"order": 2, "box": [20, 82, 30, 92]},
            ],
            "target_boxes": [
                {"order": 1, "box": [0, 10, 20, 30]},
                {"order": 2, "box": [30, 10, 50, 30]},
            ],
            "glyph_boxes": [{"box": [70, 40, 90, 60], "source": "detector"}],
        }
        with patch(
            "clickcaptcha.labeler.boxes.propose_boxes", return_value=proposal
        ) as propose:
            first = backfill_boxes(self.samples, "atrust", verbose=False)
            second = backfill_boxes(self.samples, "atrust", verbose=False)
        self.assertEqual(first["updated"], 1)
        self.assertEqual(first["failed"], 0)
        self.assertEqual(second["updated"], 0)
        self.assertEqual(second["skipped"], 1)
        self.assertEqual(propose.call_count, 1)
        entry = load_index(self.samples, "atrust")[0]
        self.assertEqual(entry["boxes_source"], "auto")
        self.assertEqual(entry["photo_start"], 80)
        self.assertEqual(len(entry["boxes"]), 5)
        self.assertEqual(entry["points"], [[10, 20], [40, 20]])

    def test_export_writes_yolo_and_pairs(self):
        image = self.root / "export.png"
        Image.new("RGB", (100, 100), "white").save(image)
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=image,
            gateway="g",
            kind="click",
            points=[[20, 20], [50, 20]],
            extra={
                "boxes": sample_boxes(),
                "boxes_source": "review",
                "photo_start": 80,
                "prompt_chars": ["中", "文"],
            },
        )
        dest = self.root / "exported"
        summary = export_boxes(self.samples, dest, "atrust", val_fraction=0.0)
        self.assertEqual(summary["images"], 1)
        self.assertEqual(summary["train"], 1)
        self.assertEqual(summary["val"], 0)
        self.assertEqual(summary["glyph_boxes"], 3)
        self.assertEqual(summary["prompt_boxes"], 2)
        self.assertEqual(summary["pairs"], 2)
        labels = list((dest / "labels" / "train").glob("*.txt"))
        self.assertEqual(len(labels), 1)
        lines = labels[0].read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        for line in lines:
            parts = line.split()
            self.assertEqual(parts[0], "0")
            self.assertEqual(len(parts), 5)
            values = [float(v) for v in parts[1:]]
            self.assertTrue(all(0.0 <= v <= 1.0 for v in values))
        images = list((dest / "images" / "train").glob("*.jpg"))
        self.assertEqual(len(images), 1)
        with Image.open(images[0]) as scene:
            self.assertEqual(scene.size, (100, 80))
        pairs = [
            json.loads(line)
            for line in (dest / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["char"], "中")
        self.assertEqual(pairs[1]["char"], "文")
        self.assertEqual(pairs[0]["angle"], 12.0)
        for pair in pairs:
            self.assertTrue((dest / pair["source"]).is_file())
            self.assertTrue((dest / pair["target"]).is_file())
        boxes = [
            json.loads(line)
            for line in (dest / "boxes.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["photo_start"], 80)
        self.assertTrue((dest / "data.yaml").is_file())

    def test_export_min_glyphs_skips_incomplete_samples(self):
        for index, glyph_count in enumerate((6, 5)):
            image = self.root / f"min-{index}.png"
            Image.new("RGB", (100, 100), (250 - index, 250, 250)).save(image)
            boxes = [
                {
                    "role": "prompt",
                    "order": order,
                    "box": [5 + order * 12, 82, 15 + order * 12, 92],
                    "source": "caption",
                }
                for order in (1, 2, 3)
            ]
            boxes += [
                {
                    "role": "glyph",
                    "box": [5 + idx * 10, 5, 13 + idx * 10, 15],
                    "source": "yolo",
                }
                for idx in range(glyph_count)
            ]
            save_sample(
                sample_root=self.samples,
                provider="atrust",
                image_path=image,
                gateway="g",
                kind="click",
                points=[[20, 20], [50, 20], [70, 20]],
                extra={"boxes": boxes, "boxes_source": "review", "photo_start": 80},
            )
        dest = self.root / "min-glyphs"
        summary = export_boxes(
            self.samples, dest, "atrust", val_fraction=0.0, min_glyphs=6
        )
        self.assertEqual(summary["images"], 1)
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(summary["glyph_boxes"], 6)

    def test_clean_stored_boxes_dedupes_in_place_with_backup(self):
        image = self.root / "clean.png"
        Image.new("RGB", (100, 100), "white").save(image)
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=image,
            gateway="g",
            kind="click",
            points=[[20, 20], [50, 20]],
            extra={
                "boxes": sample_boxes(),
                "boxes_source": "review",
                "photo_start": 80,
            },
        )
        # 添加一个与第一个目标框嵌套重复的干扰框。
        path = self.samples / "atrust" / "index.jsonl"
        entry = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        entry["boxes"].append(
            {
                "role": "glyph",
                "box": [15, 15, 25, 25],
                "source": "yolo",
                "reviewed": True,
            }
        )
        path.write_text(json.dumps(entry, ensure_ascii=False) + "\n", encoding="utf-8")
        backup = self.root / "index.pre-clean"
        summary = clean_stored_boxes(
            self.samples, "atrust", backup_path=backup, verbose=False
        )
        self.assertEqual(summary["updated"], 1)
        self.assertTrue(backup.is_file())
        cleaned = load_index(self.samples, "atrust")[0]
        glyphs = [box for box in cleaned["boxes"] if box["role"] == "glyph"]
        self.assertEqual(len(glyphs), 3)
        self.assertEqual(
            sorted(
                box["target_order"]
                for box in glyphs
                if box.get("target_order") is not None
            ),
            [1, 2],
        )

    def test_export_clean_background_replaces_scene(self):
        image = self.root / "clean-export.png"
        Image.new("RGB", (100, 100), "white").save(image)
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=image,
            gateway="g",
            kind="click",
            points=[[20, 20], [50, 20]],
            extra={
                "boxes": sample_boxes(),
                "boxes_source": "review",
                "photo_start": 80,
                "prompt_chars": ["中", "文"],
            },
        )
        dest = self.root / "clean-exported"
        cleaned = np.full((100, 100, 3), 128, dtype=np.uint8)
        with patch(
            "clickcaptcha.backgrounds.load_default_background_model",
            return_value=object(),
        ), patch(
            "clickcaptcha.backgrounds.clean_image",
            return_value=(cleaned, None),
        ):
            summary = export_boxes(
                self.samples,
                dest,
                "atrust",
                val_fraction=0.0,
                clean_background=True,
            )
        self.assertTrue(summary["clean_background"])
        self.assertEqual(summary["images"], 1)
        images = list((dest / "images" / "train").glob("*.jpg"))
        self.assertEqual(len(images), 1)
        with Image.open(images[0]) as scene:
            pixel = scene.convert("RGB").getpixel((10, 10))
            self.assertTrue(all(100 <= value <= 160 for value in pixel))

    def test_review_boxes_update_in_place(self):
        image = self.root / "review.png"
        Image.new("RGB", (100, 100), "white").save(image)
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=image,
            gateway="g",
            kind="click",
            points=[[20, 20], [50, 20]],
            extra={
                "boxes": sample_boxes(),
                "boxes_source": "auto",
                "photo_start": 80,
            },
        )
        entry = load_index(self.samples, "atrust")[0]
        sha = entry["image_sha256"]
        boxes = sample_boxes()
        boxes[2]["box"] = [7, 8, 29, 33]
        boxes[2]["reviewed"] = True
        response = self.client.post(
            "/api/labeled/boxes",
            json={
                "sha": sha,
                "boxes": boxes,
                "prompt_chars": "甲乙",
                "photo_start": 80,
            },
        )
        self.assertEqual(response.status_code, 200)
        updated = load_index(self.samples, "atrust")[0]
        self.assertEqual(updated["boxes_source"], "review")
        self.assertEqual(updated["points"], [[20, 20], [50, 20]])
        self.assertEqual(updated["prompt_chars"], ["甲", "乙"])
        self.assertEqual(updated["boxes"][2]["box"], [7, 8, 29, 33])
        self.assertTrue(updated["boxes"][2]["reviewed"])
        self.assertEqual(response.get_json()["entry"]["boxes_source"], "review")
        missing = self.client.post(
            "/api/labeled/boxes", json={"sha": "nope", "boxes": boxes}
        )
        self.assertEqual(missing.status_code, 404)
        empty = self.client.post("/api/labeled/boxes", json={"sha": sha, "boxes": []})
        self.assertEqual(empty.status_code, 400)

        moved_points = [[21, 22], [51, 25]]
        moved = self.client.post(
            "/api/labeled/boxes",
            json={"sha": sha, "boxes": boxes, "points": moved_points},
        )
        self.assertEqual(moved.status_code, 200)
        self.assertEqual(moved.get_json()["entry"]["label"], "x21y22x51y25")
        after = load_index(self.samples, "atrust")[0]
        self.assertEqual(after["points"], moved_points)
        self.assertEqual(after["label"], "x21y22x51y25")
        self.assertTrue(Path(after["_file"]).is_file())
        self.assertEqual(
            self.client.get(f"/api/labeled/image?sha={sha}").status_code, 200
        )
        outside = self.client.post(
            "/api/labeled/boxes",
            json={"sha": sha, "boxes": boxes, "points": [[500, 20], [50, 20]]},
        )
        self.assertEqual(outside.status_code, 400)

    def test_export_reviewed_only_skips_unreviewed(self):
        image = self.root / "unreviewed.png"
        Image.new("RGB", (100, 100), "white").save(image)
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=image,
            gateway="g",
            kind="click",
            points=[[20, 20], [50, 20]],
            extra={
                "boxes": sample_boxes(),
                "boxes_source": "auto",
                "photo_start": 80,
            },
        )
        dest = self.root / "reviewed-only"
        summary = export_boxes(
            self.samples, dest, "atrust", val_fraction=0.0, reviewed_only=True
        )
        self.assertTrue(summary["reviewed_only"])
        self.assertEqual(summary["images"], 0)
        self.assertEqual(summary["skipped"], 1)

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") is not None, "opencv not installed"
    )
    def test_real_data_uses_box_crops(self):
        from clickcaptcha.trainer.real_data import load_real_samples

        image = self.root / "real.png"
        Image.new("RGB", (100, 100), "white").save(image)
        boxes = sample_boxes() + [
            {"role": "prompt", "order": 3, "box": [35, 82, 45, 92]},
            {"role": "glyph", "target_order": 3, "box": [65, 40, 85, 60]},
        ]
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=image,
            gateway="g",
            kind="click",
            points=[[20, 20], [50, 20], [75, 50]],
            extra={
                "boxes": boxes,
                "boxes_source": "review",
                "photo_start": 80,
            },
        )
        samples = load_real_samples(self.samples, "atrust")
        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0]["anchors"]), 3)
        self.assertEqual(len(samples[0]["scenes"]), 3)
        self.assertEqual(samples[0]["anchors"][0].shape, (32, 32))
        self.assertEqual(samples[0]["scenes"][0].shape, (32, 32))


if __name__ == "__main__":
    unittest.main()
