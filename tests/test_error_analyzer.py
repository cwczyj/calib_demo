"""Tests for error analyzer module."""

import numpy as np
import pytest

from src.error_analyzer import (
    calculate_rms_error,
    calculate_max_error,
    analyze_calibration_quality,
)


class TestCalculateRMSError:
    """Tests for calculate_rms_error function."""

    def test_calculate_rms_error_returns_float(self):
        """Test that RMS error returns a float."""
        predictions = np.array([1.0, 2.0, 3.0])
        ground_truth = np.array([1.5, 2.5, 3.5])
        result = calculate_rms_error(predictions, ground_truth)
        assert isinstance(result, float)

    def test_calculate_rms_error_correct_values(self):
        """Test RMS error calculation with known values."""
        predictions = np.array([0.0, 0.0, 0.0])
        ground_truth = np.array([3.0, 4.0, 0.0])
        # RMS = sqrt((9 + 16 + 0) / 3) = sqrt(25/3) ≈ 2.886
        result = calculate_rms_error(predictions, ground_truth)
        expected = np.sqrt(25.0 / 3.0)
        assert np.isclose(result, expected)


class TestCalculateMaxError:
    """Tests for calculate_max_error function."""

    def test_calculate_max_error_returns_float(self):
        """Test that max error returns a float."""
        predictions = np.array([1.0, 2.0, 3.0])
        ground_truth = np.array([1.5, 2.5, 3.5])
        result = calculate_max_error(predictions, ground_truth)
        assert isinstance(result, float)

    def test_calculate_max_error_correct_values(self):
        """Test max error calculation with known values."""
        predictions = np.array([1.0, 2.0, 3.0])
        ground_truth = np.array([1.0, 5.0, 3.0])
        # Max absolute error = |2 - 5| = 3
        result = calculate_max_error(predictions, ground_truth)
        assert result == 3.0


class TestAnalyzeCalibrationQuality:
    """Tests for analyze_calibration_quality function."""

    def test_analyze_calibration_quality_returns_dict(self):
        """Test that analyze_calibration_quality returns a dict."""
        R_cam2gripper = np.eye(3)
        t_cam2gripper = np.zeros(3)
        R_gripper2base_list = [np.eye(3)]
        t_gripper2base_list = [np.zeros(3)]
        R_target2cam_list = [np.eye(3)]
        t_target2cam_list = [np.zeros(3)]

        result = analyze_calibration_quality(
            R_cam2gripper,
            t_cam2gripper,
            R_gripper2base_list,
            t_gripper2base_list,
            R_target2cam_list,
            t_target2cam_list,
        )
        assert isinstance(result, dict)

    def test_analyze_calibration_quality_has_required_keys(self):
        """Test that result dict has required keys."""
        R_cam2gripper = np.eye(3)
        t_cam2gripper = np.zeros(3)
        R_gripper2base_list = [np.eye(3)]
        t_gripper2base_list = [np.zeros(3)]
        R_target2cam_list = [np.eye(3)]
        t_target2cam_list = [np.zeros(3)]

        result = analyze_calibration_quality(
            R_cam2gripper,
            t_cam2gripper,
            R_gripper2base_list,
            t_gripper2base_list,
            R_target2cam_list,
            t_target2cam_list,
        )
        assert "rms_error" in result
        assert "max_error" in result
        assert "per_pose_errors" in result

    def test_analyze_calibration_quality_perfect_calibration(self):
        """Test with perfect calibration data (zero error)."""
        R_cam2gripper = np.eye(3)
        t_cam2gripper = np.zeros(3)

        # Create consistent poses
        R_gripper2base_list = [np.eye(3), np.eye(3)]
        t_gripper2base_list = [np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])]
        R_target2cam_list = [np.eye(3), np.eye(3)]
        t_target2cam_list = [np.array([-1.0, 0.0, 0.0]), np.array([-2.0, 0.0, 0.0])]

        result = analyze_calibration_quality(
            R_cam2gripper,
            t_cam2gripper,
            R_gripper2base_list,
            t_gripper2base_list,
            R_target2cam_list,
            t_target2cam_list,
        )
        assert result["rms_error"] < 1e-10  # Should be near zero
        assert result["max_error"] < 1e-10
