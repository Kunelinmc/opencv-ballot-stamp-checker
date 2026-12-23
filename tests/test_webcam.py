import time
import unittest
from queue import Queue
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app import BallotPanel
from tests.helpers import BLANK_TEMPLATE, new_test_root, wait_for_ballot


class WebcamTests(unittest.TestCase):
    def setUp(self):
        self.root = new_test_root()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.panel = BallotPanel(self.root)
        self.panel.load(BLANK_TEMPLATE)
        wait_for_ballot(self.panel)
        self.original = self.panel.source_image
        self.assertIsNotNone(self.original)
        self.original_result = self.panel.result
        self.device = Mock()
        self.device.isOpened.return_value = True
        self.frame = np.full((48, 64, 3), (10, 60, 200), dtype=np.uint8)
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

    def assert_ballot_preserved(self):
        self.assertFalse(self.panel._jobs.busy)
        self.assertIs(self.panel.source_image, self.original)
        self.assertIs(self.panel.result, self.original_result)
        self.assertEqual(self.panel.document_name.get(), BLANK_TEMPLATE.name)

    def test_capture_passes_full_colour_frame_to_panel(self):
        self.panel.webcam_button.invoke()
        dialog = self.panel.webcam
        self.wait_for(lambda: str(dialog.shutter["state"]) == "normal")
        with patch.object(self.panel, "install_image") as install:
            dialog.shutter.invoke()
        self.assertTrue(self.released.wait(2))
        install.assert_called_once()
        np.testing.assert_array_equal(np.asarray(install.call_args.args[1]),
                                      cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
        self.assertFalse(dialog.winfo_exists())

    def test_cancel_while_camera_is_starting_preserves_ballot_and_can_reopen(self):
        started, resume = Event(), Event()

        def open_slowly(index):
            started.set()
            resume.wait(3)
            return self.device

        self.open_device.side_effect = open_slowly
        self.panel.webcam_button.invoke()
        self.assertTrue(started.wait(2))
        dialog = self.panel.webcam
        self.assertEqual(str(dialog.shutter["state"]), "disabled")
        self.panel.open_webcam()
        self.assertIs(self.panel.webcam, dialog)
        dialog.destroy()
        resume.set()
        self.assertTrue(self.released.wait(2))
        self.assert_ballot_preserved()
        self.panel.webcam_button.invoke()
        self.wait_for(lambda: str(self.panel.webcam.shutter["state"]) == "normal")
        self.released.clear()
        self.panel.destroy()
        self.assertTrue(self.released.wait(2))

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
        self.panel.webcam_button.invoke()
        dialog = self.panel.webcam
        self.wait_for(lambda: str(dialog.shutter["state"]) == "normal")
        disconnected.set()
        self.wait_for(lambda: str(dialog.shutter["state"]) == "disabled")
        dialog.shutter.invoke()
        self.assert_ballot_preserved()
        self.assertTrue(self.released.wait(2))

    @patch("webcam.monotonic", return_value=100.0)
    def test_stalled_stream_expires_preview_and_rechecks_age_at_capture(self, clock):
        frames = Queue()
        frames.put((True, self.frame))
        self.device.read.side_effect = frames.get
        self.addCleanup(frames.put, (False, None))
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
        self.assert_ballot_preserved()
        self.assertTrue(dialog.shutter.instate(["disabled"]))

    def test_open_failure_or_empty_stream_disables_capture_and_preserves_ballot(self):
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
                self.assert_ballot_preserved()
                self.assertTrue(self.released.wait(2))
                dialog.destroy()


if __name__ == "__main__":
    unittest.main()
