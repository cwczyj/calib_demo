"""Tests for result exporter module."""

import os
import tempfile

import numpy as np
import pytest
import yaml

from src.result_exporter import export_calibration_result


class TestExportCalibrationResult:
    """Test cases for export_calibration_result function."""

    def test_export_calibration_result_creates_file(self):
        """Test that export creates the output file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "result.yaml")
            R = np.eye(3)
            t = np.array([[0.1], [0.2], [0.3]])
            error_metrics = {"rms_error": 0.01, "max_error": 0.05}

            export_calibration_result(output_path, R, t, error_metrics)

            assert os.path.exists(output_path)

    def test_export_contains_rotation_matrix(self):
        """Test that output contains rotation matrix."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "result.yaml")
            R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
            t = np.array([[0.1], [0.2], [0.3]])
            error_metrics = {"rms_error": 0.01, "max_error": 0.05}

            export_calibration_result(output_path, R, t, error_metrics)

            with open(output_path, 'r') as f:
                data = yaml.safe_load(f)

            assert "calibration_result" in data
            assert "rotation_matrix" in data["calibration_result"]
            assert data["calibration_result"]["rotation_matrix"] == R.tolist()

    def test_export_contains_translation(self):
        """Test that output contains translation vector."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "result.yaml")
            R = np.eye(3)
            t = np.array([[0.1], [0.2], [0.3]])
            error_metrics = {"rms_error": 0.01, "max_error": 0.05}

            export_calibration_result(output_path, R, t, error_metrics)

            with open(output_path, 'r') as f:
                data = yaml.safe_load(f)

            assert "calibration_result" in data
            assert "translation_vector" in data["calibration_result"]
            assert data["calibration_result"]["translation_vector"] == [0.1, 0.2, 0.3]

    def test_export_contains_euler_angles(self):
        """Test that output contains Euler angles in degrees."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "result.yaml")
            # 90 degree rotation around X axis
            R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
            t = np.array([[0.1], [0.2], [0.3]])
            error_metrics = {"rms_error": 0.01, "max_error": 0.05}

            export_calibration_result(output_path, R, t, error_metrics)

            with open(output_path, 'r') as f:
                data = yaml.safe_load(f)

            assert "calibration_result" in data
            assert "euler_angles" in data["calibration_result"]
            euler = data["calibration_result"]["euler_angles"]
            assert "rx" in euler
            assert "ry" in euler
            assert "rz" in euler
            # Values should be in degrees
            assert isinstance(euler["rx"], (int, float))
            assert isinstance(euler["ry"], (int, float))
            assert isinstance(euler["rz"], (int, float))

    def test_export_contains_transformation_matrix(self):
        """Test that output contains 4x4 homogeneous transformation matrix."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "result.yaml")
            R = np.eye(3)
            t = np.array([[0.1], [0.2], [0.3]])
            error_metrics = {"rms_error": 0.01, "max_error": 0.05}

            export_calibration_result(output_path, R, t, error_metrics)

            with open(output_path, 'r') as f:
                data = yaml.safe_load(f)

            assert "calibration_result" in data
            assert "transformation_matrix" in data["calibration_result"]
            transform = data["calibration_result"]["transformation_matrix"]
            assert len(transform) == 4
            assert len(transform[0]) == 4
            # Check last row is [0, 0, 0, 1]
            assert transform[3] == [0.0, 0.0, 0.0, 1.0]

    def test_export_contains_error_metrics(self):
        """Test that output contains error metrics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "result.yaml")
            R = np.eye(3)
            t = np.array([[0.1], [0.2], [0.3]])
            error_metrics = {"rms_error": 0.01, "max_error": 0.05}

            export_calibration_result(output_path, R, t, error_metrics)

            with open(output_path, 'r') as f:
                data = yaml.safe_load(f)

            assert "calibration_result" in data
            assert "error_metrics" in data["calibration_result"]
            assert data["calibration_result"]["error_metrics"] == error_metrics

    def test_yaml_is_valid(self):
        """Test that output is valid YAML."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "result.yaml")
            R = np.eye(3)
            t = np.array([[0.1], [0.2], [0.3]])
            error_metrics = {"rms_error": 0.01, "max_error": 0.05}

            export_calibration_result(output_path, R, t, error_metrics)

            # Should be able to load without errors
            with open(output_path, 'r') as f:
                data = yaml.safe_load(f)

            assert data is not None
            assert isinstance(data, dict)
