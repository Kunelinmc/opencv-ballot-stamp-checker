from io import BytesIO
import unittest

import cv2
import numpy as np
from PIL import Image

from detect import Alignment, align_to_template, load_layout
from photo_quality import capture_issue, load_photo
from tests.helpers import CASES, LAYOUT, SAMPLES, example


class PhotoQualityTests(unittest.TestCase):
    def test_photo_loading_honors_orientation_and_white_background(self):
        image = Image.new("RGBA", (2, 1))
        image.putpixel((1, 0), (30, 40, 50, 255))
        exif = Image.Exif()
        exif[274] = 6  # display 90 degrees clockwise
        stream = BytesIO()
        image.save(stream, format="PNG", exif=exif)
        stream.seek(0)
        photo = load_photo(stream)
        self.assertEqual(photo.size, (1, 2))
        self.assertEqual(list(photo.getdata()), [(255, 255, 255), (30, 40, 50)])

    def test_white_stock_and_local_glare_have_different_dispositions(self):
        layout = load_layout(LAYOUT)
        blank = layout.template
        def inspect(page):
            return capture_issue(Alignment(page, np.eye(3), 1., ""), layout)

        self.assertIsNone(inspect(blank))
        for column in (1, 2, 3):
            with self.subTest(column=column):
                pixels = np.array(blank)
                left, top, right, _ = layout.fields()[column - 1].box
                patch = pixels[top-8:top+100, left-8:right+8]
                patch[:] = np.clip(patch * .3 + 205, 0, 255).astype(np.uint8)
                issue = inspect(Image.fromarray(pixels))
                self.assertIsNotNone(issue)
                self.assertEqual(issue.code, "局部過曝")
                self.assertIn(f"第 {column} 欄", issue.message)

    def test_noise_after_clipping_does_not_restore_erased_print(self):
        layout = load_layout(LAYOUT)
        rgb = np.asarray(layout.template) * .92
        patch = rgb[84:222, 615:782]
        patch[:] = np.minimum(patch * .15 + 235, 255)
        noisy = rgb + np.random.default_rng(989).normal(0, 6, rgb.shape)
        page = Image.fromarray(noisy.clip(0, 255).astype(np.uint8))
        issue = capture_issue(Alignment(page, np.eye(3), 1., ""), layout)
        self.assertIsNotNone(issue)
        self.assertEqual(issue.code, "局部過曝")

    def test_glare_between_rules_can_hide_the_second_vote(self):
        layout = load_layout(LAYOUT)
        rgb = np.asarray(example(CASES[2])) * .82
        y, x = np.indices(rgb.shape[:2])
        flare = np.clip((48 - np.hypot(x - 857, y - 152)) / 8, 0, 1)
        clipped = np.minimum(255, rgb + 255 * flare[:, :, None])
        for gain in (1., (1., .98, .93), .94):
            with self.subTest(gain=gain):
                photo = Image.fromarray((clipped * gain).astype(np.uint8))
                issue = capture_issue(Alignment(photo, np.eye(3), 1., ""), layout)
                self.assertIsNotNone(issue)
                self.assertEqual(issue.code, "局部過曝")
                self.assertIn("第 3 欄", issue.message)

    def test_dim_tinted_clipping_erases_rules_on_white_stock(self):
        layout = load_layout(LAYOUT)
        rgb = np.array(layout.template)
        left, top, right, _ = layout.fields()[1].box
        patch = rgb[top-8:top+100, left-8:right+8]
        patch[:] = np.minimum(255, patch * .3 + 205)
        photo = Image.fromarray((rgb * [.94, .92, .88]).astype(np.uint8))
        issue = capture_issue(Alignment(photo, np.eye(3), 1., ""), layout)
        self.assertIsNotNone(issue)
        self.assertEqual(issue.code, "局部過曝")
        self.assertIn("第 2 欄", issue.message)

    def test_uniform_mild_blur_preserves_print_contrast(self):
        layout = load_layout(LAYOUT)
        photo = Image.fromarray(cv2.GaussianBlur(np.asarray(example(CASES[0])), (0, 0), 1.4))
        self.assertIsNone(capture_issue(Alignment(photo, np.eye(3), 1., ""), layout))

    def test_tinted_webcam_highlight_still_requires_a_retake(self):
        layout = load_layout(LAYOUT)
        rgb = np.asarray(load_photo(SAMPLES / "webcam" / "15.jpg"))
        photo = Image.fromarray((rgb * [.94, .92, .88]).astype(np.uint8))
        aligned = align_to_template(photo, layout.template, zones=layout.labels)
        self.assertTrue(aligned.ok)
        issue = capture_issue(aligned, layout)
        self.assertIsNotNone(issue)
        self.assertEqual(issue.code, "局部過曝")
        self.assertIn("第 3 欄", issue.message)

    def test_glare_erasing_most_columns_still_requires_a_retake(self):
        layout = load_layout(LAYOUT)
        rgb = np.array(example(CASES[2]))
        patch = rgb[:, 450:793]
        patch[:] = np.minimum(255, patch * .20 + 215)
        aligned = align_to_template(Image.fromarray(rgb), layout.template, zones=layout.labels)
        self.assertTrue(aligned.ok)
        issue = capture_issue(aligned, layout)
        self.assertIsNotNone(issue)
        self.assertEqual(issue.code, "局部過曝")
        self.assertRegex(issue.message, r"第 [12] 欄")
