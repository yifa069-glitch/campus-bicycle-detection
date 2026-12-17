"""Synthetic geometry and API checks. No research weights required."""

import os
import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import Mock, patch

import numpy as np
from src import hand_roi as roi


class Check(TestCase):
    def setUp(self):
        self.rgb = np.zeros((320, 640, 3), np.uint8)
        self.net = Mock()
        self.net.forward.return_value = np.array(
            [[[160, 161], [320, 320], [60, 60], [60, 60], [0.95, 0.8]]], np.float32
        )
        self.pose = np.full((33, 2), np.nan)
        self.pose[[11, 12, 15, 16]] = [[0.4, 0.2], [0.6, 0.2], [0.75, 0.5], [0.25, 0.5]]
        self.hand = np.linspace([0.15, 0.15], [0.85, 0.85], 21)
        self.hand[0] = 0.5

    def test_letterbox_nms(self):
        boxes = roi.detect(self.net, self.rgb)
        np.testing.assert_allclose(boxes, [[130, 130, 190, 190]])
        self.assertEqual(self.net.setInput.call_args.args[0].shape, (1, 3, 640, 640))

    def test_bad_output(self):
        self.net.forward.return_value = np.zeros((1, 84, 50))
        with self.assertRaises(ValueError):
            roi.detect(self.net, self.rgb)

    def test_edge(self):
        box = roi.crop_box((0, 0, 40, 40), 640, 320)
        self.assertEqual(box, (0, 0, 50, 50))
        np.testing.assert_allclose(
            roi.restore(np.array([0.5, 0.5]), box, (640, 320)), [25 / 640, 25 / 320]
        )
        self.assertIsNone(roi.crop_box((-80, -80, -70, -70), 640, 320))

    def test_crossing(self):
        hands = [np.tile(v, (21, 1)) for v in [[0.25, 0.5], [0.75, 0.5], [0.01, 0.01]]]
        result = roi.pair(self.pose, hands, (640, 320))
        self.assertIs(result[0], hands[1])
        self.assertIs(result[1], hands[0])
        self.assertFalse(roi.pair(self.pose, hands[2:], (640, 320)))

    def test_stride(self):
        track = roi.Tracker(self.net, lambda _: self.hand, 3)
        for i in range(30):
            row = track.step(self.rgb, self.pose, i)
            self.assertEqual(row.shape, (543, 2))
            self.assertEqual(row.dtype, np.float32)
            self.assertTrue(np.isnan(row[33:522]).all())
            self.assertTrue(np.isfinite(row[522:]).all())
        self.assertEqual(track.calls, 10)

    def test_loss(self):
        track = roi.Tracker(self.net, Mock(side_effect=[self.hand, None, self.hand]), 3)
        track.step(self.rgb, self.pose, 0)
        self.assertTrue(np.isnan(track.step(self.rgb, self.pose, 1)[501:]).all())
        track.step(self.rgb, self.pose, 2)
        self.assertEqual(track.calls, 2)

    def test_no_hand(self):
        self.net.forward.return_value[:, -1] = 0
        self.assertEqual(roi.detect(self.net, self.rgb), [])

    def test_fallback(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, HAND_MODE="auto"),
        ):
            model = Path(directory) / "old.task"
            baseline = Mock(return_value=(None, {}))
            self.assertEqual(
                roi.extract("a", baseline, model_path=model)[1]["backend"], "base"
            )
            os.environ["HAND_MODE"] = "roi"
            with self.assertRaises(FileNotFoundError):
                roi.extract("a", baseline, model_path=model)
            baseline.assert_called_once()


if __name__ == "__main__":
    main()
