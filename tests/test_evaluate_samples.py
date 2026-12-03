from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluate_samples import ACCEPTED, REVIEW, Observation, evaluate, load_cases, meets_target, score
from PIL import Image


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.case = {"status": ACCEPTED, "candidates": ["1"], "marks": [{"kind": "圈選章", "columns": ["1"]}]}
        self.mark = ("圈選章", ("1",))

    def test_abstention_preserves_source_truth_and_requires_the_specific_reason(self):
        self.case["retake_reason"] = "局部過曝"
        abstain = Observation(None, (), Counter(), "已對齊", "局部過曝")
        counts, diagnostic = score(self.case, abstain, photographed=True)
        self.assertEqual((counts["raw"], counts["retake_correct"], counts["fn"], counts["flag_tp"]), (0, 1, 1, 1))
        self.assertIn("局部過曝", diagnostic)
        for output in (Observation(None, (), Counter(), "未對齊", "對齊失敗"),
                       Observation(None, ("1",), Counter(), "已對齊", "局部過曝"),
                       Observation(None, (), Counter({self.mark: 1}), "已對齊", "局部過曝"),
                       Observation(REVIEW, (), Counter(), "已對齊")):
            with self.subTest(output=output):
                self.assertEqual(score(self.case, output, photographed=True)[0]["correct"], 0)
        guessed = Observation(ACCEPTED, ("1",), Counter({self.mark: 1}), "已對齊")
        counts, _ = score(self.case, guessed, photographed=True)
        self.assertEqual((counts["raw"], counts["correct"], counts["unsafe"]), (1, 0, 1))

    def test_readable_marks_candidates_and_status_are_scored_independently(self):
        self.case["marks"] *= 2
        for status, names, amount, unsafe in [(ACCEPTED, ("1",), 1, 0), (ACCEPTED, ("2",), 2, 1),
                                               (REVIEW, ("1",), 2, 0)]:
            with self.subTest(status=status, names=names, amount=amount):
                output = Observation(status, names, Counter({self.mark: amount}), "已對齊")
                counts, _ = score(self.case, output, photographed=True)
                self.assertEqual((counts["correct"], counts["unsafe"], counts["fn"]), (0, unsafe, 2 - amount))

    def test_photographed_blank_and_exact_blank_have_distinct_dispositions(self):
        case = {"status": "疑似無效", "candidates": [], "marks": []}
        output = Observation(REVIEW, (), Counter(), "已對齊")
        counts, _ = score(case, output, photographed=True)
        self.assertEqual((counts["raw"], counts["correct"]), (0, 1))
        output.identical_input = True
        self.assertEqual(score(case, output, photographed=True)[0]["correct"], 0)
        output.status = "疑似無效"
        self.assertEqual(score(case, output, photographed=False)[0]["correct"], 1)

    def test_webcam_ground_truth_matches_each_source_ballot(self):
        labels, photos = load_cases("webcam")
        sources = {case["file"]: case for case in labels["cases"]}
        for photo in photos:
            with self.subTest(file=photo["file"]):
                source = sources[photo["source"]]
                for field in ("status", "candidates", "marks"):
                    self.assertEqual(photo[field], source[field])

    def test_false_positive_names_are_unsafe_on_all_dispositions(self):
        for status in (REVIEW, "疑似無效"):
            with self.subTest(status=status):
                self.case["status"] = status
                output = Observation(status, ("1", "3"), Counter({self.mark: 1}), "已對齊")
                self.assertEqual(score(self.case, output, photographed=True)[0]["unsafe"], 1)
                output.names = ()
                counts, _ = score(self.case, output, photographed=True)
                self.assertEqual((counts["correct"], counts["unsafe"]), (0, 0))
        for wanted, actual in ((None, "範圍不全"), ("局部過曝", None), ("局部過曝", "局部過曝")):
            self.case["retake_reason"] = wanted
            output = Observation(None if actual else REVIEW, ("1",), Counter(), "已對齊", actual)
            with self.subTest(wanted=wanted, actual=actual):
                self.assertEqual(score(self.case, output, photographed=True)[0]["unsafe"], 1)

    def test_expanded_baseline_requires_every_case_to_match(self):
        counts = Counter(readable=13, readable_correct=13)
        self.assertTrue(meets_target("baseline", counts))
        counts["readable_correct"] -= 1
        self.assertFalse(meets_target("baseline", counts))

    def test_thresholds_count_correct_dispositions_and_unsafe_valid_votes(self):
        self.assertFalse(meets_target("baseline", Counter(readable=1, readable_correct=1)))
        for suite, readable, minimum, unreadable in (("baseline", 12, 12, 0), ("webcam", 9, 9, 1),
                                                    ("holdout", 18, 17, 6), ("confirmation", 18, 17, 6)):
            counts = Counter(readable=readable, readable_correct=minimum, retake=unreadable,
                             retake_correct=unreadable)
            with self.subTest(suite=suite):
                self.assertTrue(meets_target(suite, counts))
                for field in ("readable_correct", "retake_correct", "readable", "unsafe"):
                    bad = counts.copy()
                    bad[field] += 1 if field == "unsafe" else -1
                    self.assertFalse(meets_target(suite, bad))

    def test_failed_alignment_calls_the_quality_gate_before_any_vote_detection(self):
        with io.BytesIO() as data:
            template = Image.new("RGB", (8, 8), "white")
            template.save(data, format="PNG")
            data.seek(0)
            layout = SimpleNamespace(template=template, labels=None)
            failed = SimpleNamespace(ok=False, score=.32)
            issue = SimpleNamespace(code="範圍不全", message="請完整入鏡")
            with patch("evaluate_samples.align_to_template", return_value=failed), \
                 patch("evaluate_samples.capture_issue", return_value=issue) as quality, \
                 patch("evaluate_samples.find_marks") as detect:
                observation = evaluate(data, ["1"], layout, False)
        quality.assert_called_once_with(failed, layout)
        detect.assert_not_called()
        self.assertEqual((observation.status, observation.names, observation.marks, observation.retake),
                         (None, (), Counter(), "範圍不全"))

    def test_hash_validation_rejects_changes_to_labels_and_images(self):
        for suite in ("holdout", "confirmation"):
            with self.subTest(suite=suite), TemporaryDirectory() as folder:
                root = Path(folder)
                image = root / suite / "01.jpg"
                image.parent.mkdir()
                image.write_bytes(b"example bytes")
                manifest = image.parent / "cases.json"
                record = {"file": f"{suite}/01.jpg", "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
                manifest.write_text(json.dumps({"cases": [record]}), encoding="utf-8")
                digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
                with patch("evaluate_samples.DATA", root), patch(f"evaluate_samples.{suite.upper()}_SHA256", digest):
                    self.assertEqual(load_cases(suite)[1], [record])
                    image.write_bytes(b"altered image")
                    with self.assertRaisesRegex(ValueError, r"01\.jpg"):
                        load_cases(suite)
                    manifest.write_text("{}", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, r"cases\.json"):
                        load_cases(suite)
