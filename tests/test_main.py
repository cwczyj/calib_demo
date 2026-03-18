"""Tests for main CLI program."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestMainHelp:
    """Tests for CLI help functionality."""

    def test_main_help_works(self):
        """Test that main.py --help works and shows usage information."""
        result = subprocess.run(
            [sys.executable, "main.py", "--help"],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0
        assert "usage:" in result.stdout.lower()
        assert "--data-dir" in result.stdout
        assert "--output-dir" in result.stdout
        assert "--camera-params" in result.stdout


class TestCLIArguments:
    """Tests for CLI argument parsing."""

    def test_cli_arguments_parsed_correctly(self):
        """Test that CLI arguments are parsed correctly."""
        from main import parse_args

        # Test with defaults
        args = parse_args([])
        assert args.data_dir == "data/"
        assert args.output_dir == "output/"
        assert args.camera_params == "data/sample_camera_params.yaml"

        # Test with custom values
        args = parse_args([
            "--data-dir", "/custom/data",
            "--output-dir", "/custom/output",
            "--camera-params", "/custom/camera.yaml",
        ])
        assert args.data_dir == "/custom/data"
        assert args.output_dir == "/custom/output"
        assert args.camera_params == "/custom/camera.yaml"


class TestMainPipeline:
    """Tests for main pipeline execution."""

    @patch("main.load_camera_params")
    @patch("main.load_poses")
    @patch("main.Path.exists")
    @patch("main.load_image")
    @patch("main.ArucoDetector")
    @patch("main.estimate_marker_pose")
    @patch("main.transform_robot_poses")
    @patch("main.HandEyeCalibrator")
    @patch("main.analyze_calibration_quality")
    @patch("main.export_calibration_result")
    def test_main_with_sample_data_runs(
        self,
        mock_export,
        mock_analyze,
        mock_calibrator_class,
        mock_transform,
        mock_estimate_pose,
        mock_detector_class,
        mock_load_image,
        mock_exists,
        mock_load_poses,
        mock_load_camera_params,
    ):
        """Test that main pipeline runs successfully with sample data."""
        # Setup mocks
        mock_camera_matrix = np.eye(3)
        mock_dist_coeffs = np.zeros(5)
        mock_load_camera_params.return_value = (mock_camera_matrix, mock_dist_coeffs)

        # 3 poses
        mock_load_poses.return_value = [
            (100.0, 200.0, 300.0, 0.0, 0.0, 0.0),
            (150.0, 250.0, 350.0, 10.0, 5.0, 15.0),
            (200.0, 300.0, 400.0, 20.0, 10.0, 30.0),
        ]

        # Mock image exists check and loading
        mock_exists.return_value = True
        mock_load_image.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Mock detector
        mock_detector = MagicMock()
        mock_detector.detect_marker.return_value = (np.array([[[0, 0], [100, 0], [100, 100], [0, 100]]]), np.array([0]))
        mock_detector_class.return_value = mock_detector

        # Mock pose estimation
        mock_rvec = np.array([[0.0], [0.0], [0.0]])
        mock_tvec = np.array([[0.1], [0.1], [0.5]])
        mock_estimate_pose.return_value = (mock_rvec, mock_tvec)

        # Mock pose transformer
        mock_R_list = [np.eye(3) for _ in range(3)]
        mock_t_list = [np.zeros((3, 1)) for _ in range(3)]
        mock_transform.return_value = (mock_R_list, mock_t_list)

        # Mock calibrator
        mock_calibrator = MagicMock()
        mock_calibrator.calibrate.return_value = (np.eye(3), np.zeros((3, 1)))
        mock_calibrator_class.return_value = mock_calibrator

        # Mock error analyzer
        mock_analyze.return_value = {
            "rms_error": 1.5,
            "max_error": 2.0,
            "per_pose_errors": [1.0, 1.5, 2.0],
        }

        # Run main
        from main import main

        exit_code = main([
            "--data-dir", "data/",
            "--output-dir", "output/",
            "--camera-params", "data/sample_camera_params.yaml",
        ])

        # Verify
        assert exit_code == 0
        mock_load_camera_params.assert_called_once_with("data/sample_camera_params.yaml")
        mock_load_poses.assert_called_once()
        mock_export.assert_called_once()

    @patch("main.load_camera_params")
    def test_main_handles_missing_camera_params(self, mock_load_camera_params):
        """Test that main handles missing camera params file gracefully."""
        mock_load_camera_params.side_effect = FileNotFoundError("Camera params not found")

        from main import main

        exit_code = main(["--camera-params", "nonexistent.yaml"])

        assert exit_code == 1

    @patch("main.load_camera_params")
    @patch("main.load_poses")
    def test_main_handles_missing_poses_file(self, mock_load_poses, mock_load_camera_params):
        """Test that main handles missing poses file gracefully."""
        mock_load_camera_params.return_value = (np.eye(3), np.zeros(5))
        mock_load_poses.side_effect = FileNotFoundError("Poses file not found")

        from main import main

        exit_code = main(["--data-dir", "data/"])

        assert exit_code == 1

    @patch("main.load_camera_params")
    @patch("main.load_poses")
    @patch("main.Path.exists")
    @patch("main.load_image")
    @patch("main.ArucoDetector")
    def test_main_skips_failed_detections(
        self,
        mock_detector_class,
        mock_load_image,
        mock_exists,
        mock_load_poses,
        mock_load_camera_params,
    ):
        """Test that main skips poses with failed marker detection."""
        # Setup mocks
        mock_load_camera_params.return_value = (np.eye(3), np.zeros(5))
        mock_load_poses.return_value = [
            (100.0, 200.0, 300.0, 0.0, 0.0, 0.0),
            (150.0, 250.0, 350.0, 10.0, 5.0, 15.0),
            (200.0, 300.0, 400.0, 20.0, 10.0, 30.0),
        ]

        mock_exists.return_value = True
        mock_load_image.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Mock detector - returns None for second pose (detection failure)
        mock_detector = MagicMock()
        mock_detector.detect_marker.side_effect = [
            (np.array([[[0, 0], [100, 0], [100, 100], [0, 100]]]), np.array([0])),
            (None, None),  # Failed detection
            (np.array([[[0, 0], [100, 0], [100, 100], [0, 100]]]), np.array([0])),
        ]
        mock_detector_class.return_value = mock_detector

        from main import main

        # Should not crash, just skip the failed detection
        exit_code = main([])

        # Should return error since we don't have enough valid poses
        assert exit_code == 1
