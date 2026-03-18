"""Tests for hand_eye_calibrator module."""
import numpy as np
import pytest

from src.hand_eye_calibrator import HandEyeCalibrator
from src.pose_converter import euler_to_rotation_matrix, invert_transformation


class TestHandEyeCalibratorInit:
    """Test HandEyeCalibrator initialization."""

    def test_hand_eye_calibrator_initializes(self):
        """Should initialize HandEyeCalibrator instance."""
        calibrator = HandEyeCalibrator()
        assert calibrator is not None


class TestHandEyeCalibratorCalibrate:
    """Test HandEyeCalibrator calibrate method."""

    def _create_valid_input(self, n_poses=3):
        """Create valid input data with varied poses for testing."""
        R_gripper2base = []
        t_gripper2base = []
        R_target2cam = []
        t_target2cam = []

        np.random.seed(123)
        for i in range(n_poses):
            rx, ry, rz = np.random.uniform(-30, 30, 3)
            R_gripper2base.append(euler_to_rotation_matrix(rx, ry, rz, degrees=True))
            t_gripper2base.append(np.random.uniform(0.1, 0.5, (3, 1)))
            R_target2cam.append(euler_to_rotation_matrix(rx * 0.5, ry * 0.5, rz * 0.5, degrees=True))
            t_target2cam.append(np.random.uniform(0.1, 0.3, (3, 1)))

        return R_gripper2base, t_gripper2base, R_target2cam, t_target2cam

    def test_calibrate_returns_rotation_and_translation(self):
        """Should return rotation matrix and translation vector."""
        calibrator = HandEyeCalibrator()

        R_gripper2base, t_gripper2base, R_target2cam, t_target2cam = self._create_valid_input()

        R_cam2gripper, t_cam2gripper = calibrator.calibrate(
            R_gripper2base, t_gripper2base, R_target2cam, t_target2cam
        )

        assert R_cam2gripper is not None
        assert t_cam2gripper is not None
        assert isinstance(R_cam2gripper, np.ndarray)
        assert isinstance(t_cam2gripper, np.ndarray)

    def test_calibrate_returns_valid_rotation_matrix(self):
        """Rotation matrix should be orthogonal with determinant 1."""
        calibrator = HandEyeCalibrator()

        R_gripper2base, t_gripper2base, R_target2cam, t_target2cam = self._create_valid_input()

        R_cam2gripper, _ = calibrator.calibrate(
            R_gripper2base, t_gripper2base, R_target2cam, t_target2cam
        )

        assert R_cam2gripper.shape == (3, 3)
        identity = R_cam2gripper.T @ R_cam2gripper
        np.testing.assert_array_almost_equal(identity, np.eye(3), decimal=6)
        det = np.linalg.det(R_cam2gripper)
        assert np.abs(det - 1.0) < 1e-6

    def test_calibrate_returns_valid_translation(self):
        """Translation should be a 3x1 vector."""
        calibrator = HandEyeCalibrator()

        R_gripper2base, t_gripper2base, R_target2cam, t_target2cam = self._create_valid_input()

        _, t_cam2gripper = calibrator.calibrate(
            R_gripper2base, t_gripper2base, R_target2cam, t_target2cam
        )

        assert t_cam2gripper.shape == (3, 1)
        assert t_cam2gripper.dtype == np.float64


class TestHandEyeCalibratorSynthetic:
    """Test HandEyeCalibrator with synthetic data."""

    def test_calibrate_with_synthetic_data(self):
        """Test calibration with known ground truth transformation.

        Creates a known camera-to-gripper transformation and generates
        multiple robot poses with corresponding marker poses, then
        verifies calibration recovers the known transformation.
        """
        # Define known camera-to-gripper transformation (ground truth)
        R_cam2gripper_true = euler_to_rotation_matrix(30, 45, 60, degrees=True)
        t_cam2gripper_true = np.array([[0.05], [0.03], [0.02]])  # 50mm, 30mm, 20mm in meters

        # Define fixed marker position in base frame
        R_target2base = np.eye(3)
        t_target2base = np.array([[0.4], [0.3], [0.2]])  # Fixed marker position

        # Generate multiple robot poses
        num_poses = 10
        R_gripper2base_list = []
        t_gripper2base_list = []
        R_target2cam_list = []
        t_target2cam_list = []

        # Compute inverse of true transformation for generating target poses
        R_gripper2cam, t_gripper2cam = invert_transformation(
            R_cam2gripper_true, t_cam2gripper_true
        )

        np.random.seed(42)  # For reproducibility
        for i in range(num_poses):
            # Generate random gripper pose (rotation and translation)
            rx = np.random.uniform(-30, 30)
            ry = np.random.uniform(-30, 30)
            rz = np.random.uniform(-30, 30)
            R_gripper2base = euler_to_rotation_matrix(rx, ry, rz, degrees=True)

            # Random translation in reasonable workspace
            t_gripper2base = np.array([
                [np.random.uniform(0.2, 0.5)],
                [np.random.uniform(0.2, 0.5)],
                [np.random.uniform(0.3, 0.6)]
            ])

            R_gripper2base_list.append(R_gripper2base)
            t_gripper2base_list.append(t_gripper2base)

            # Compute target-to-camera transformation
            # T_target2cam = T_cam2gripper^-1 @ T_gripper2base^-1 @ T_target2base
            # T_target2cam = T_gripper2cam @ T_base2gripper @ T_target2base

            # T_base2gripper (inverse of T_gripper2base)
            R_base2gripper, t_base2gripper = invert_transformation(
                R_gripper2base, t_gripper2base
            )

            # T_target2cam = T_gripper2cam @ T_base2gripper @ T_target2base
            # First: T_base2target (inverse of T_target2base)
            R_base2target, t_base2target = invert_transformation(
                R_target2base, t_target2base
            )

            # T_target2cam = T_gripper2cam @ T_base2gripper @ T_target2base
            # = T_gripper2cam @ T_base2gripper @ T_target2base
            # But we need to chain: target -> base -> gripper -> camera
            # target2cam = gripper2cam @ base2gripper @ target2base

            # Actually: T_target2cam = inv(T_cam2gripper) @ inv(T_gripper2base) @ T_target2base
            # where inv(T_cam2gripper) = T_gripper2cam
            # and inv(T_gripper2base) = T_base2gripper

            # T_target2cam = T_gripper2cam @ T_base2gripper @ T_target2base
            # R_target2cam = R_gripper2cam @ R_base2gripper @ R_target2base
            R_target2cam = R_gripper2cam @ R_base2gripper @ R_target2base

            # t_target2cam = R_gripper2cam @ R_base2gripper @ t_target2base
            #                + R_gripper2cam @ t_base2gripper + t_gripper2cam
            t_target2cam = (
                R_gripper2cam @ R_base2gripper @ t_target2base
                + R_gripper2cam @ t_base2gripper
                + t_gripper2cam
            )

            R_target2cam_list.append(R_target2cam)
            t_target2cam_list.append(t_target2cam)

        # Run calibration
        calibrator = HandEyeCalibrator()
        R_cam2gripper, t_cam2gripper = calibrator.calibrate(
            R_gripper2base_list, t_gripper2base_list,
            R_target2cam_list, t_target2cam_list
        )

        # Verify rotation is recovered (allowing for numerical error)
        # Check rotation error using rotation matrix difference
        R_error = R_cam2gripper.T @ R_cam2gripper_true
        # The error rotation should be close to identity
        trace = np.trace(R_error)
        # Maximum trace is 3 (identity), angle error from: trace = 1 + 2*cos(angle)
        angle_error = np.arccos(np.clip((trace - 1) / 2, -1, 1))
        angle_error_deg = np.degrees(angle_error)

        # Allow up to 5 degrees error (PARK method with synthetic data should be accurate)
        assert angle_error_deg < 5.0, (
            f"Rotation error too large: {angle_error_deg:.2f} degrees"
        )

        # Verify translation is recovered
        t_error = np.linalg.norm(t_cam2gripper - t_cam2gripper_true)
        # Allow up to 10mm error (0.01 meters)
        assert t_error < 0.01, (
            f"Translation error too large: {t_error * 1000:.2f} mm"
        )


class TestHandEyeCalibratorValidation:
    """Test input validation for HandEyeCalibrator."""

    def test_calibrate_with_insufficient_poses_raises_error(self):
        """Should raise error with fewer than 3 poses."""
        calibrator = HandEyeCalibrator()

        # Two poses (PARK method requires at least 3)
        R_gripper2base = [np.eye(3), np.eye(3)]
        t_gripper2base = [np.zeros((3, 1)), np.zeros((3, 1))]
        R_target2cam = [np.eye(3), np.eye(3)]
        t_target2cam = [np.zeros((3, 1)), np.zeros((3, 1))]

        with pytest.raises(ValueError, match="at least 3"):
            calibrator.calibrate(
                R_gripper2base, t_gripper2base, R_target2cam, t_target2cam
            )

    def test_calibrate_with_mismatched_lengths_raises_error(self):
        """Should raise error when input lists have different lengths."""
        calibrator = HandEyeCalibrator()

        R_gripper2base = [np.eye(3), np.eye(3), np.eye(3)]
        t_gripper2base = [np.zeros((3, 1)), np.zeros((3, 1))]
        R_target2cam = [np.eye(3), np.eye(3), np.eye(3)]
        t_target2cam = [np.zeros((3, 1)), np.zeros((3, 1)), np.zeros((3, 1))]

        with pytest.raises(ValueError, match="same length"):
            calibrator.calibrate(
                R_gripper2base, t_gripper2base, R_target2cam, t_target2cam
            )