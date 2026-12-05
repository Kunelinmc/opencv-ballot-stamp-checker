from io import BytesIO
import unittest

from PIL import Image

from photo_quality import load_photo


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
