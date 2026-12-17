# -*- coding: utf-8 -*-
"""界面状态文案、回放关键点还原和模型缺口的无窗口测试。"""

import tempfile
from pathlib import Path
from unittest import TestCase, main

import numpy as np

import demo


class DemoLogicTest(TestCase):
    def test_roi_mode_and_stride(self):
        text = demo.describe_pipeline({'backend': 'roi', 'stride': 3})
        self.assertIn('ROI', text)
        self.assertIn('每 3 帧检手', text)

    def test_fallback_shows_missing_files(self):
        text = demo.describe_pipeline(
            {'backend': 'base', 'missing': ['hand.onnx', 'pose_landmarker_lite.task']})
        self.assertIn('原版 Holistic', text)
        self.assertIn('hand.onnx', text)
        self.assertIn('pose_landmarker_lite.task', text)

    def test_result_line_has_mode_time_and_keywords(self):
        text = demo.format_keyword_result({
            'pipeline': {'backend': 'roi', 'stride': 3},
            'elapsed_seconds': 12.345,
            'keywords': [{'token': '买', 'prob': 0.91}],
        })
        self.assertIn('ROI', text)
        self.assertIn('12.35 秒', text)
        self.assertIn('买 91%', text)

    def test_empty_keywords(self):
        text = demo.format_keyword_result(
            {'pipeline': {'backend': 'base'}, 'elapsed_seconds': 1.0, 'keywords': []})
        self.assertIn('没有达到阈值的词', text)

    def test_preview_restores_left_right_labels(self):
        row = np.full((2, 21, 2), np.nan, dtype=np.float32)
        row[0] = [0.25, 0.5]
        row[1] = [0.75, 0.5]
        hands = demo.hands_from_preview(row, (100, 200))
        self.assertEqual([h['label'] for h in hands], ['左手', '右手'])
        self.assertEqual(hands[0]['box'], [50, 50, 50, 50])
        self.assertEqual(hands[1]['keypoints'][0], [150, 50])

    def test_preview_skips_missing_hand(self):
        row = np.full((2, 21, 2), np.nan, dtype=np.float32)
        row[0] = [0.25, 0.5]
        hands = demo.hands_from_preview(row, (100, 200))
        self.assertEqual([h['label'] for h in hands], ['左手'])

    def test_missing_files_lists_only_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'keyword_model.pt').write_bytes(b'test')
            missing = demo.missing_files(root, demo.REQUIRED_MODEL_FILES)
            self.assertEqual(missing, ['models/holistic_landmarker.task'])


if __name__ == '__main__':
    main()
