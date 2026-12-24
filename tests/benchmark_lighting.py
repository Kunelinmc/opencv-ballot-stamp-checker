"""Run from the project root: python -m tests.benchmark_lighting path/to/photo.jpg"""
import argparse
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

import alignment
import recognition
from ballot_service import prepare_ballot
from layout import load_layout
from tests.helpers import LAYOUT


def reference_lighting(gray):
    """Original full-frame implementation for pixel comparisons and timings."""
    k = max(15, round(max(gray.shape) / 70)) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.GaussianBlur(
        cv2.morphologyEx(gray, cv2.MORPH_CLOSE, disk), (0, 0), k / 2
    )
    flat = gray.astype(np.float32) / np.maximum(background, 1).astype(np.float32) * 255
    return np.clip(flat, 0, 255).astype(np.uint8)


def make_runner(normalize):
    """Keep all lighting-dependent template data warm for this runner only."""
    def private_cache(original):
        return lru_cache(**original.cache_parameters())(original.__wrapped__)

    return partial(
        measure, normalize=normalize,
        template_plane=private_cache(alignment._template_plane),
        warp_reference=private_cache(alignment._warp_reference),
    )


def measure(path, layout, *, normalize, template_plane, warp_reference):
    lighting = 0.0

    def timed(gray):
        nonlocal lighting
        start = perf_counter()
        result = normalize(gray)
        lighting += perf_counter() - start
        return result

    with (
        patch.object(alignment, "_template_plane", template_plane),
        patch.object(alignment, "_warp_reference", warp_reference),
        patch.object(alignment, "normalize_lighting", timed),
        patch.object(recognition, "normalize_lighting", timed),
    ):
        start = perf_counter()
        ballot = prepare_ballot(path, layout)
        total = perf_counter() - start
    return ballot, (lighting * 1000, total * 1000)


def check_results(before, after):
    np.testing.assert_equal(np.asarray(before.image), np.asarray(after.image))
    np.testing.assert_equal(before.matrix, after.matrix)
    np.testing.assert_equal(before.offsets, after.offsets)
    np.testing.assert_equal(before.alignment.score, after.alignment.score)
    np.testing.assert_equal(before.retake, after.retake)
    np.testing.assert_equal(before.marks, after.marks)
    for old, new in zip(before.marks, after.marks):
        np.testing.assert_equal(old.pixels, new.pixels)
        np.testing.assert_equal(old.template_kind, new.template_kind)
        np.testing.assert_equal(old.polar, new.polar)
    np.testing.assert_equal(before.summary, after.summary)


def main():
    parser = argparse.ArgumentParser(description="Compare lighting and total prepare_ballot times.")
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    layout = load_layout(LAYOUT)
    runners = (make_runner(reference_lighting), make_runner(alignment.normalize_lighting))
    check_results(*(run_method(args.photos[0], layout)[0] for run_method in runners))

    times = np.empty((args.rounds, len(args.photos), 2, 2))
    for run in range(args.rounds):
        for index, path in enumerate(args.photos):
            ballots = [None, None]
            for version in ((0, 1) if (run + index) % 2 == 0 else (1, 0)):
                ballots[version], times[run, index, version] = runners[version](path, layout)
            check_results(*ballots)
        print(f"Round {run + 1}/{args.rounds} matched")

    print("Median milliseconds   lighting before/after   total before/after")
    medians = np.median(times, axis=0)
    for name, values in [*zip(args.photos, medians), ("Mean", medians.mean(axis=0))]:
        print(f"{str(name):25} {values[0, 0]:7.1f} {values[1, 0]:7.1f}    "
              f"{values[0, 1]:7.1f} {values[1, 1]:7.1f}")


if __name__ == "__main__":
    main()
