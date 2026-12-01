import unittest

from PIL import Image, ImageDraw

from stamp_checker import SAMPLE, SAMPLE_BOX, inspect_image


class StampTests(unittest.TestCase):
    box = (20, 20, 80, 80)

    def test_horizontal_edges(self):
        for end, state, gap, outside in [
            (70, "框內", 10, 0), (78, "需複核", 2, 0),
            (80, "需複核", 0, 0), (82, "需複核", -2, 20), (83, "越界", -3, 30),
        ]:
            with self.subTest(end=end):
                page = Image.new("RGB", (120, 120), "white")
                ImageDraw.Draw(page).rectangle((end - 9, 50, end, 59), fill="red")
                r = inspect_image(page, self.box)
                self.assertEqual((r.state, r.gap, r.outside), (state, gap, outside))

    def test_no_stamp_and_tiny_speck(self):
        page = Image.new("RGB", (120, 120), "white")
        self.assertEqual(inspect_image(page, self.box).state, "印泥不足")
        page.putpixel((60, 60), (255, 0, 0))
        self.assertEqual(inspect_image(page, self.box).state, "印泥不足")

    def test_search_scope_keeps_whole_stamp(self):
        page = Image.new("RGB", (120, 120), "white")
        pen = ImageDraw.Draw(page)
        pen.rectangle((6, 6, 16, 16), fill="red")
        pen.rectangle((50, 50, 60, 60), fill=(210, 4, 32))
        self.assertEqual(inspect_image(page, self.box).state, "越界")
        self.assertEqual(inspect_image(page, self.box, (40, 40, 75, 75)).state, "框內")
        self.assertEqual(inspect_image(page, self.box, (40, 40, 59, 75)).state, "需複核")
        off = inspect_image(page, self.box, (4, 4, 19, 19))
        self.assertEqual((off.state, off.outside), ("越界", off.total))

    def test_boundary_at_top_bottom_left_right(self):
        for x, y in [(14, 40), (77, 40), (40, 14), (40, 77)]:
            page = Image.new("RGB", (120, 120), "white")
            ImageDraw.Draw(page).rectangle((x, y, x + 9, y + 9), fill="red")
            self.assertEqual(inspect_image(page, self.box).gap, -6)

    def test_demo_and_overlay(self):
        with Image.open(SAMPLE) as page:
            r = inspect_image(page, SAMPLE_BOX)
        self.assertEqual(r.state, "越界")
        self.assertLess(r.gap, -10)
        self.assertGreater(r.total, r.outside)
        self.assertGreater(r.outside, 0)
        self.assertEqual(r.overlay.histogram()[255], r.outside)
        self.assertEqual(r.overlay.crop((764, 421, 971, 618)).getbbox(), None)


if __name__ == "__main__":
    unittest.main()
