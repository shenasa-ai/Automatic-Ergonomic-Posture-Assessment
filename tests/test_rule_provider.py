import os
import sys
import tempfile
import unittest
import numpy as np

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from rule_provider import RuleProvider


class DummyOpenPifPafLikeDetector:
    """Minimal COCO-17 detector stub (no Neck keypoint, matching OpenPifPaf)."""
    Nose = 0
    LEye = 1
    REye = 2
    LEar = 3
    REar = 4
    LShoulder = 5
    RShoulder = 6
    LElbow = 7
    RElbow = 8
    LWrist = 9
    RWrist = 10
    LHip = 11
    RHip = 12
    LKnee = 13
    RKnee = 14
    LAnkle = 15
    RAnkle = 16


class DummyOpenPoseLikeDetector(DummyOpenPifPafLikeDetector):
    """Detector stub with Neck keypoint (matching OpenPose)."""
    Neck = 17


def make_blank_points(n=17):
    return [None] * n


class TestRuleProvider(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.front_csv = os.path.join(self.tmpdir.name, "front.csv")
        self.side_csv = os.path.join(self.tmpdir.name, "side.csv")
        with open(self.front_csv, "w") as f:
            f.write("file name,arm angle,shrogged,neck,trunck\nfront_0,1,1,1,1\n")
        with open(self.side_csv, "w") as f:
            f.write("file name,chair   1-2,back support,monitor\nside_0,1,1,1\n")
        self.img = np.zeros((200, 200, 3), dtype=np.uint8)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_result_is_instance_isolated(self):
        rp1 = RuleProvider(DummyOpenPifPafLikeDetector())
        rp2 = RuleProvider(DummyOpenPifPafLikeDetector())
        rp1.result["image_number"].append("1")
        self.assertEqual(rp2.result["image_number"], [])

    def test_side_chair_back_monitor_normal_and_zero_angles(self):
        det = DummyOpenPifPafLikeDetector()
        rp = RuleProvider(det)
        pts = make_blank_points(17)
        # Left leg 90 deg -> chair=1
        pts[det.LHip] = (100, 100)
        pts[det.LKnee] = (60, 100)
        pts[det.LAnkle] = (60, 150)
        # MidShoulder directly above MidHip -> 90 deg vs [1,0] -> back=1
        pts[det.LShoulder] = (100, 50)
        # LEar directly above LShoulder (0.0 deg vertical!) & LEye level with LEar -> monitor=1
        pts[det.LEar] = (100, 25)
        pts[det.LEye] = (85, 25)
        pts[det.RAnkle] = (70, 150)
        orig_rankle = pts[det.RAnkle]

        rp.get_posture_status(
            self.img.copy(), pts, "side_0.jpg", "side",
            self.tmpdir.name, self.front_csv, self.side_csv, draw_joint_points=False
        )
        self.assertEqual(rp.result["chair"][-1], 1)
        self.assertEqual(rp.result["back"][-1], 1)
        self.assertEqual(rp.result["monitor"][-1], 1)
        self.assertEqual(rp.result["monitor_angle"][-1], 0.0)
        # Must NOT overwrite last keypoint in pts
        self.assertEqual(pts[det.RAnkle], orig_rankle)

    def test_side_monitor_separates_score_2_and_score_3(self):
        det = DummyOpenPifPafLikeDetector()
        # Case 2: Forward flexion (> 25 deg from vertical)
        rp2 = RuleProvider(det)
        pts2 = make_blank_points(17)
        pts2[det.LShoulder] = (100, 100)
        pts2[det.LEar] = (60, 60)   # 45 deg forward flexion
        pts2[det.LEye] = (45, 65)   # looking down
        rp2.get_posture_status(
            self.img.copy(), pts2, "side_0.jpg", "side",
            self.tmpdir.name, self.front_csv, self.side_csv, draw_joint_points=False
        )
        self.assertEqual(rp2.result["monitor"][-1], 2)

        # Case 3: Upward extension (ear-shoulder <= 25 deg, eye higher than ear > 20 deg)
        rp3 = RuleProvider(det)
        pts3 = make_blank_points(17)
        pts3[det.LShoulder] = (100, 100)
        pts3[det.LEar] = (100, 60)  # 0.0 deg ear-shoulder vertical
        pts3[det.LEye] = (85, 45)   # atan2(60-45, 15) = 45 deg upward pitch > 20
        rp3.get_posture_status(
            self.img.copy(), pts3, "side_0.jpg", "side",
            self.tmpdir.name, self.front_csv, self.side_csv, draw_joint_points=False
        )
        self.assertEqual(rp3.result["monitor"][-1], 3)

    def test_front_phone_arm_trunk_zero_angles_and_thresholds(self):
        det = DummyOpenPifPafLikeDetector()
        rp = RuleProvider(det)
        pts = make_blank_points(17)
        # Parallel eyes and shoulders (0.0 deg) -> neck=1
        pts[det.REye] = (90, 40)
        pts[det.LEye] = (110, 40)
        pts[det.RShoulder] = (75, 70)
        pts[det.LShoulder] = (125, 70)
        # Vertical trunk (0.0 deg) -> trunck=1
        pts[det.RHip] = (75, 130)
        pts[det.LHip] = (125, 130)
        # Arms straight down (0.0 deg) -> arm=1
        pts[det.RElbow] = (75, 105)
        pts[det.LElbow] = (125, 105)

        rp.get_posture_status(
            self.img.copy(), pts, "front_0.jpg", "front",
            self.tmpdir.name, self.front_csv, self.side_csv, draw_joint_points=False
        )
        self.assertEqual(rp.result["neck"][-1], 1)
        self.assertEqual(rp.result["neck_angle"][-1], 0.0)
        self.assertEqual(rp.result["arm"][-1], 1)
        self.assertEqual(rp.result["trunck"][-1], 1)

    def test_front_phone_threshold_20_and_arm_none_safe(self):
        det = DummyOpenPifPafLikeDetector()
        rp = RuleProvider(det)
        pts = make_blank_points(17)
        # Eye line tilted 25 deg relative to horizontal shoulder line -> neck=2 (> 20)
        pts[det.REye] = (90, 40)
        pts[det.LEye] = (110, 49)  # atan2(9, 20) = 24.2 deg > 20
        pts[det.RShoulder] = (75, 70)
        pts[det.LShoulder] = (125, 70)
        # Missing elbows/hips -> arm=None without TypeError
        rp.get_posture_status(
            self.img.copy(), pts, "front_0.jpg", "front",
            self.tmpdir.name, self.front_csv, self.side_csv, draw_joint_points=False
        )
        self.assertEqual(rp.result["neck"][-1], 2)
        self.assertIsNone(rp.result["arm"][-1])

    def test_openpose_detector_neck_shrug_supported(self):
        det = DummyOpenPoseLikeDetector()
        rp = RuleProvider(det)
        pts = make_blank_points(18)
        pts[det.RShoulder] = (70, 60)
        pts[det.LShoulder] = (130, 60)
        pts[det.Neck] = (100, 75)  # shrugged shoulders above Neck (< 160 deg)
        pts[det.RHip] = (70, 130)
        pts[det.LHip] = (130, 130)
        pts[det.RElbow] = (70, 100)
        pts[det.LElbow] = (130, 100)
        rp.get_posture_status(
            self.img.copy(), pts, "front_0.jpg", "front",
            self.tmpdir.name, self.front_csv, self.side_csv, draw_joint_points=False
        )
        self.assertEqual(rp.result["arm"][-1], 2)


if __name__ == "__main__":
    unittest.main()
