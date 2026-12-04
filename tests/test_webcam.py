from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from queue import Queue
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app import BallotPanel
from tests.helpers import CASES, NAMES, example, glare_photo, new_test_root, wait_for_ballot


class WebcamTests(unittest.TestCase):
    def setUp(self):
        self.root = new_test_root()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.panel = BallotPanel(self.root)
        wait_for_ballot(self.panel)
        self.device = Mock()
        self.device.isOpened.return_value = True
        self.frame = cv2.cvtColor(np.asarray(example(CASES[0])), cv2.COLOR_RGB2BGR)
        self.device.read.return_value = (True, self.frame)
        self.released = Event()
        self.device.release.side_effect = self.released.set
        factory = patch("cv2.VideoCapture", return_value=self.device)
        self.addCleanup(factory.stop)
        self.open_device = factory.start()

    def wait_for(self, condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.01)
        self.assertTrue(condition())

    def test_capture_uses_full_colour_frame_and_external_ballot_confirmation(self):
        self.panel.webcam_button.invoke()
        dialog = self.panel.webcam
        self.wait_for(lambda: str(dialog.shutter["state"]) == "normal")
        dialog.shutter.invoke()
        self.assertTrue(self.released.wait(2))
        wait_for_ballot(self.panel)
        np.testing.assert_array_equal(np.asarray(self.panel.source_image),
                                      cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
        self.assertEqual(self.panel.state.get(), "待核對欄位")
        self.panel.confirm_button.invoke()
        self.assertEqual(self.panel.result.names, (NAMES[1],))
        self.assertFalse(dialog.winfo_exists())

    def test_cancel_while_camera_is_starting_preserves_ballot_and_can_reopen(self):
        started, resume = Event(), Event()

        def open_slowly(index):
            started.set()
            resume.wait(3)
            return self.device

        self.open_device.side_effect = open_slowly
        original = self.panel.source_image
        self.panel.webcam_button.invoke()
        self.assertTrue(started.wait(2))
        dialog = self.panel.webcam
        self.assertEqual(str(dialog.shutter["state"]), "disabled")
        self.panel.open_webcam()
        self.assertIs(self.panel.webcam, dialog)
        dialog.destroy()
        resume.set()
        self.assertTrue(self.released.wait(2))
        self.assertIs(self.panel.source_image, original)
        self.panel.webcam_button.invoke()
        self.wait_for(lambda: str(self.panel.webcam.shutter["state"]) == "normal")
        self.released.clear()
        self.panel.destroy()
        self.assertTrue(self.released.wait(2))

    def test_glare_from_file_and_camera_requests_retake_then_clears(self):
        panel = self.panel
        panel.install_image("ballot.png", example(CASES[0]))
        wait_for_ballot(panel)
        panel.confirm()
        expected_reading = panel.result
        panel.show_annotations.set(True)
        panel.render()
        self.assertTrue(panel.canvas.find_withtag("rect"))
        photo = glare_photo()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "glare.png"
            photo.save(path)
            panel.load(path)
            wait_for_ballot(panel)
        self.assertIn("局部過曝", panel.reason.get())
        self.assertIn("第 3 欄", panel.reason.get())
        reason = panel.reason.get()
        self.assertFalse(panel.confirm_button.winfo_manager())
        self.assertEqual(panel.marks, [])
        self.assertEqual(panel.result.names, ())
        self.assertEqual(panel.fields, [])
        self.assertFalse(panel.canvas.find_withtag("rect"))
        panel.confirm()
        self.assertFalse(panel.confirmed)

        clipped = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR)
        for frame, expected in ((clipped, "需重拍"), (self.frame, "待核對欄位")):
            self.device.read.return_value = (True, frame)
            self.released.clear()
            panel.webcam_button.invoke()
            dialog = panel.webcam
            self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))
            dialog.shutter.invoke()
            self.assertTrue(self.released.wait(2))
            wait_for_ballot(panel)
            self.assertEqual(panel.state.get(), expected)
            if expected == "需重拍":
                self.assertEqual(panel.reason.get(), reason)
                self.assertFalse(panel.canvas.find_withtag("rect"))
        panel.confirm_button.invoke()
        self.assertEqual(panel.result, expected_reading)
        self.assertEqual(panel.result.names, (NAMES[1],))
        self.assertNotIn("重拍", panel.reason.get())

    def test_camera_warms_up_then_disconnects_without_reusing_stale_frame(self):
        first = True
        disconnected = Event()

        def read_frame():
            nonlocal first
            if first or disconnected.is_set():
                first = False
                return False, None
            return True, self.frame

        self.device.read.side_effect = read_frame
        original = self.panel.source_image
        self.panel.webcam_button.invoke()
        dialog = self.panel.webcam
        self.wait_for(lambda: str(dialog.shutter["state"]) == "normal")
        disconnected.set()
        self.wait_for(lambda: str(dialog.shutter["state"]) == "disabled")
        dialog.shutter.invoke()
        self.assertIs(self.panel.source_image, original)
        self.assertTrue(self.released.wait(2))

    @patch("webcam.monotonic", return_value=100.0)
    def test_stalled_stream_expires_preview_and_rechecks_age_at_capture(self, clock):
        frames = Queue()
        frames.put((True, self.frame))
        self.device.read.side_effect = frames.get
        self.addCleanup(frames.put, (False, None))
        original = self.panel.source_image
        self.panel.open_webcam()
        dialog = self.panel.webcam
        self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))

        clock.return_value += 4
        self.wait_for(lambda: dialog.shutter.instate(["disabled"]))
        self.assertFalse(dialog.preview["image"])

        frames.put((True, self.frame))
        self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))
        clock.return_value += 4
        dialog.shutter.invoke()  # Click before Tk runs the next preview refresh.
        self.assertIs(self.panel.source_image, original)
        self.assertTrue(dialog.shutter.instate(["disabled"]))

    def test_open_failure_or_empty_stream_disables_capture_and_preserves_ballot(self):
        original = self.panel.source_image
        for opened in (False, True):
            with self.subTest(opened=opened):
                self.released.clear()
                self.device.isOpened.return_value = opened
                self.device.read.return_value = (False, None)
                self.panel.webcam_button.invoke()
                dialog = self.panel.webcam
                self.wait_for(lambda: "無法" in str(dialog.preview["text"]))
                self.assertEqual(str(dialog.shutter["state"]), "disabled")
                dialog.shutter.invoke()
                self.assertIs(self.panel.source_image, original)
                self.assertTrue(self.released.wait(2))
                dialog.destroy()


if __name__ == "__main__":
    unittest.main()
