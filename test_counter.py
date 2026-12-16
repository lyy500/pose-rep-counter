# -*- coding: utf-8 -*-
"""计数逻辑单元测试（不依赖摄像头/视频，用合成角度序列验证状态机）。

运行：python -m unittest test_counter -v
    或 python test_counter.py
"""

import unittest

from pose_counter import EXERCISES, RepCounter, compute_angle


class TestComputeAngle(unittest.TestCase):
    def test_right_angle(self):
        self.assertAlmostEqual(compute_angle((1, 0), (0, 0), (0, 1)), 90.0, places=5)

    def test_straight_angle(self):
        self.assertAlmostEqual(compute_angle((1, 0), (0, 0), (-1, 0)), 180.0, places=5)

    def test_45_degree(self):
        self.assertAlmostEqual(compute_angle((1, 0), (0, 0), (1, 1)), 45.0, places=5)

    def test_zero_length_returns_zero(self):
        self.assertEqual(compute_angle((0, 0), (0, 0), (0, 0)), 0.0)


class TestRepCounter(unittest.TestCase):
    def _make(self):
        return RepCounter(down_thresh=100, up_thresh=150,
                          down_label="下", up_label="上")

    def test_full_cycle_counts_two(self):
        c = self._make()
        seq = [170, 90, 170, 90, 170]  # 上->下->上->下->上，共 2 次
        reps = [c.update(a) for a in seq]
        self.assertEqual(reps, [0, 0, 1, 1, 2])
        self.assertEqual(c.reps, 2)

    def test_first_frame_initializes_without_counting(self):
        c = self._make()
        # 首帧即使处于低位，也只初始化状态，不计数
        self.assertEqual(c.update(80), 0)
        self.assertEqual(c.stage, "DOWN")

    def test_hysteresis_no_false_count(self):
        c = self._make()
        # 在上下阈值之间抖动，不应计数
        self.assertEqual(c.update(160), 0)  # 初始化 UP
        self.assertEqual(c.update(120), 0)  # 未低于 100，仍 UP
        self.assertEqual(c.update(140), 0)  # 未低于 100，仍 UP
        self.assertEqual(c.reps, 0)

    def test_reset(self):
        c = self._make()
        for a in [170, 90, 170]:
            c.update(a)
        self.assertEqual(c.reps, 1)
        c.reset()
        self.assertEqual(c.reps, 0)
        self.assertEqual(c.stage, "UP")
        self.assertIsNone(c.angle)


class TestExerciseConfig(unittest.TestCase):
    def test_joint_indices_valid(self):
        for name, cfg in EXERCISES.items():
            for triple in cfg["joints"]:
                self.assertEqual(len(triple), 3, name)
                for idx in triple:
                    self.assertTrue(0 <= idx <= 32, "{} 索引越界: {}".format(name, idx))

    def test_thresholds_sane(self):
        for name, cfg in EXERCISES.items():
            self.assertLess(cfg["down_thresh"], cfg["up_thresh"], name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
