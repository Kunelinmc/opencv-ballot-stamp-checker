import time
import unittest
from queue import Queue
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app import BallotPanel
from tests.helpers import BLANK_TEMPLATE, new_test_root, wait_for_ballot
from webcam import _Camera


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
        self.manual = [_Camera(i) for i in range(10)]
        choices = patch("webcam._camera_choices", return_value=self.manual)
        self.addCleanup(choices.stop)
        self.choices = choices.start()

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

    def select_camera(self, dialog, position):
        dialog.selector.current(position)
        dialog.selector.event_generate("<<ComboboxSelected>>")
        self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))

    def test_reload_and_switch_while_previous_read_is_blocked(self):
        blocked, resume = Event(), Event()
        self.addCleanup(resume.set)

        def stall():
            blocked.set()
            resume.wait(15)
            return True, np.zeros_like(self.frame)

        self.device.read.side_effect = stall
        second = Mock()
        second.read.return_value = (True, self.frame)
        self.open_device.side_effect = [self.device, second]
        self.panel.open_webcam()
        dialog = self.panel.webcam
        self.wait_for(lambda: blocked.is_set() and dialog.reload.instate(["!disabled"]))
        dialog.reload.invoke()
        self.wait_for(lambda: dialog.selector.instate(["!disabled"]))
        self.assertTrue(dialog.reload.instate(["!disabled"]))
        self.select_camera(dialog, 2)
        self.open_device.assert_called_with(2, cv2.CAP_ANY)
        self.assertFalse(self.released.is_set())
        resume.set()
        self.assertTrue(self.released.wait(2))
        self.assertEqual(self.open_device.call_count, 2)
        np.testing.assert_array_equal(np.asarray(dialog.frame), self.frame[:, :, ::-1])

    @patch("webcam.REOPEN_TIMEOUT_SECONDS", 0.1)
    def test_same_device_waits_for_release_and_can_retry_after_timeout(self):
        closing, resume = Event(), Event()
        self.addCleanup(resume.set)

        def slow_release():
            closing.set()
            resume.wait(10)
            self.released.set()

        self.device.release.side_effect = slow_release
        self.panel.open_webcam()
        dialog = self.panel.webcam
        self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))
        dialog.reload.invoke()
        self.wait_for(lambda: closing.is_set() and "尚未釋放" in str(dialog.preview["text"]))
        self.open_device.assert_called_once()
        self.assertTrue(dialog.shutter.instate(["disabled"]))
        self.assertTrue(dialog.reload.instate(["!disabled"]))
        resume.set()
        self.assertTrue(self.released.wait(2))
        dialog.reload.invoke()
        self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))
        self.assertEqual(self.open_device.call_count, 2)

    def test_manual_selection_survives_discovery_changes_and_renumbering(self):
        builtin = _Camera(0, "Built in", "internal", cv2.CAP_DSHOW)
        external = _Camera(2, "USB", "usb", cv2.CAP_DSHOW)
        moved = _Camera(3, "USB", "usb", cv2.CAP_DSHOW)
        self.choices.side_effect = [self.manual, [builtin, external], self.manual, [builtin, moved]]
        self.panel.open_webcam()
        dialog = self.panel.webcam
        self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))
        self.select_camera(dialog, 2)
        for expected in (external, self.manual[2], moved):
            dialog.reload.invoke()
            self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))
            self.assertEqual(dialog.selector.get(), expected.label)
            self.open_device.assert_called_with(expected.index, expected.backend)

    def test_temporary_fallback_does_not_replace_preference_on_reopen(self):
        builtin = _Camera(0, "Built in", "internal", cv2.CAP_DSHOW)
        external = _Camera(2, "USB", "usb", cv2.CAP_DSHOW)
        replacement = _Camera(2, "Other", "other", cv2.CAP_DSHOW)
        moved = _Camera(3, "USB", "usb", cv2.CAP_DSHOW)
        self.choices.side_effect = [[builtin, external], [builtin, replacement],
                                    [builtin, replacement, moved], [builtin, replacement, moved]]
        self.panel.open_webcam()
        dialog = self.panel.webcam
        self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))
        self.select_camera(dialog, 1)
        dialog.reload.invoke()
        self.wait_for(lambda: dialog.shutter.instate(["!disabled"]))
        self.assertEqual(dialog.selector.get(), builtin.label)
        dialog.destroy()
        self.panel.open_webcam()
        reopened = self.panel.webcam
        self.wait_for(lambda: reopened.shutter.instate(["!disabled"]))
        self.assertEqual(reopened.selector.get(), moved.label)
        self.open_device.assert_called_with(moved.index, moved.backend)
        self.select_camera(reopened, 1)
        reopened.reload.invoke()
        self.wait_for(lambda: reopened.shutter.instate(["!disabled"]))
        self.assertEqual(reopened.selector.get(), replacement.label)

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

        def open_slowly(index, backend=cv2.CAP_ANY):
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
