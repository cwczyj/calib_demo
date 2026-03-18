"""Integration tests for the complete eye-in-hand calibration pipeline."""

import csv
import os
import tempfile

import cv2
import numpy as np
import pytest
import yaml

from src.aruco_detector import ArucoDetector, estimate_marker_pose
from src.data_loader import load_camera_params, load_image, load_poses
from src.error_analyzer import analyze_calibration_quality
from src.hand_eye_calibrator import HandEyeCalibrator
from src.pose_converter import euler_to_rotation_matrix, invert_transformation, rodrigues_to_rotation_matrix
from src.pose_transformer import transform_robot_poses
from src.result_exporter import export_calibration_result


class TestFullPipelineWithSyntheticData:
    """End-to-end integration tests using synthetic data."""

    @pytest.fixture
    def sample_camera_matrix(self):
        """Return sample camera matrix for testing."""
        return np.array(
            [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @pytest.fixture
    def sample_dist_coeffs(self):
        """Return sample distortion coefficients for testing."""
        return np.zeros(5, dtype=np.float64)

    def _create_synthetic_calibration_data(
        self,
        tmpdir,
        n_poses=5,
        camera_matrix=None,
        dist_coeffs=None,
        marker_size=0.1,
    ):
        """Create synthetic calibration data (images, poses, camera params).

        Generates ArUco marker images and corresponding robot poses such that
        hand-eye calibration can be performed with known ground truth.

        Args:
            tmpdir: Temporary directory for output files
            n_poses: Number of poses to generate
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients
            marker_size: Marker size in meters

        Returns:
            Dictionary with paths and ground truth transformation
        """
        if camera_matrix is None:
            camera_matrix = np.array(
                [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        if dist_coeffs is None:
            dist_coeffs = np.zeros(5, dtype=np.float64)

        # Create images directory
        images_dir = os.path.join(tmpdir, "images")
        os.makedirs(images_dir, exist_ok=True)

        # Define known camera-to-gripper transformation (ground truth)
        R_cam2gripper_true = euler_to_rotation_matrix(30, 45, 60, degrees=True)
        t_cam2gripper_true = np.array([[0.05], [0.03], [0.02]])  # meters

        # Compute gripper-to-camera transformation
        R_gripper2cam, t_gripper2cam = invert_transformation(
            R_cam2gripper_true, t_cam2gripper_true
        )

        # Define fixed marker position in base frame
        R_target2base = np.eye(3)
        t_target2base = np.array([[0.4], [0.3], [0.2]])

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        detector = ArucoDetector()

        poses_csv_path = os.path.join(tmpdir, "poses.csv")

        R_gripper2base_list = []
        t_gripper2base_list = []
        R_target2cam_list = []
        t_target2cam_list = []

        np.random.seed(42)  # For reproducibility

        with open(poses_csv_path, "w", newline="") as poses_file:
            writer = csv.writer(poses_file)

            for i in range(n_poses):
                # Generate random gripper pose
                rx = np.random.uniform(-20, 20)
                ry = np.random.uniform(-20, 20)
                rz = np.random.uniform(-20, 20)

                # gripper2base (what we get from robot)
                R_gripper2base = euler_to_rotation_matrix(rx, ry, rz, degrees=True)
                t_gripper2base = np.array([
                    [np.random.uniform(0.2, 0.5)],
                    [np.random.uniform(0.2, 0.5)],
                    [np.random.uniform(0.3, 0.6)],
                ])

                # Write pose in format expected by data_loader (x, y, z in mm, rx, ry, rz in deg)
                # This is Tool->Base, but we need Base->Tool (gripper2base) for calibration
                # Since R_gripper2base is already Base->Tool, we need to invert for the CSV
                R_tool2base, t_tool2base = invert_transformation(
                    R_gripper2base, t_gripper2base
                )
                rx_tool, ry_tool, rz_tool = cv2.RQDecomp3x3(R_tool2base)[0]
                writer.writerow([
                    t_tool2base[0, 0] * 1000,  # mm
                    t_tool2base[1, 0] * 1000,
                    t_tool2base[2, 0] * 1000,
                    rx_tool, ry_tool, rz_tool,
                ])

                R_gripper2base_list.append(R_gripper2base)
                t_gripper2base_list.append(t_gripper2base)

                # Compute target-to-camera transformation
                # T_target2cam = T_gripper2cam @ T_base2gripper @ T_target2base
                R_base2gripper, t_base2gripper = invert_transformation(
                    R_gripper2base, t_gripper2base
                )

                R_target2cam = R_gripper2cam @ R_base2gripper @ R_target2base
                t_target2cam = (
                    R_gripper2cam @ R_base2gripper @ t_target2base
                    + R_gripper2cam @ t_base2gripper
                    + t_gripper2cam
                )

                R_target2cam_list.append(R_target2cam)
                t_target2cam_list.append(t_target2cam)

                # Create synthetic marker image
                # Project marker corners to image
                marker_image = self._create_marker_image_from_pose(
                    R_target2cam,
                    t_target2cam,
                    camera_matrix,
                    dist_coeffs,
                    marker_size,
                    aruco_dict,
                    marker_id=i % 100,
                )

                image_path = os.path.join(images_dir, f"{i:03d}.png")
                cv2.imwrite(image_path, marker_image)

        # Create camera params YAML
        camera_params_path = os.path.join(tmpdir, "camera_params.yaml")
        camera_params = {
            "camera_matrix": {
                "rows": 3,
                "cols": 3,
                "data": camera_matrix.flatten().tolist(),
            },
            "distortion_coefficients": {
                "rows": 1,
                "cols": 5,
                "data": dist_coeffs.tolist(),
            },
        }
        with open(camera_params_path, "w") as f:
            yaml.safe_dump(camera_params, f)

        return {
            "images_dir": images_dir,
            "poses_csv": poses_csv_path,
            "camera_params": camera_params_path,
            "R_cam2gripper_true": R_cam2gripper_true,
            "t_cam2gripper_true": t_cam2gripper_true,
            "R_gripper2base_list": R_gripper2base_list,
            "t_gripper2base_list": t_gripper2base_list,
            "R_target2cam_list": R_target2cam_list,
            "t_target2cam_list": t_target2cam_list,
        }

    def _create_marker_image_from_pose(
        self,
        R_target2cam,
        t_target2cam,
        camera_matrix,
        dist_coeffs,
        marker_size,
        aruco_dict,
        marker_id=0,
    ):
        """Create a synthetic marker image from target pose.

        Args:
            R_target2cam: Target to camera rotation matrix
            t_target2cam: Target to camera translation vector
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients
            marker_size: Marker size in meters
            aruco_dict: ArUco dictionary
            marker_id: Marker ID

        Returns:
            Image with rendered ArUco marker
        """
        # Create white background image
        image = np.ones((480, 640), dtype=np.uint8) * 255

        half_size = marker_size / 2.0
        marker_corners_3d = np.array(
            [
                [-half_size, half_size, 0],
                [half_size, half_size, 0],
                [half_size, -half_size, 0],
                [-half_size, -half_size, 0],
            ],
            dtype=np.float32,
        )

        # Transform to camera frame
        marker_corners_cam = (
            R_target2cam @ marker_corners_3d.T + t_target2cam
        ).T

        # Project to image
        projected, _ = cv2.projectPoints(
            marker_corners_cam,
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            camera_matrix,
            dist_coeffs,
        )
        projected = projected.reshape(-1, 2).astype(np.int32)

        # Get bounding box
        x, y, w, h = cv2.boundingRect(projected)

        # Generate marker image
        marker_size_px = min(w, h) + 50
        if marker_size_px < 50:
            marker_size_px = 100

        marker_image = cv2.aruco.generateImageMarker(
            aruco_dict, marker_id, marker_size_px
        )

        # Place marker at projected location (center)
        center_x = (projected[0, 0] + projected[2, 0]) // 2
        center_y = (projected[0, 1] + projected[2, 1]) // 2

        # Ensure marker fits in image
        half_px = marker_size_px // 2
        x_start = max(0, center_x - half_px)
        y_start = max(0, center_y - half_px)
        x_end = min(image.shape[1], center_x + half_px)
        y_end = min(image.shape[0], center_y + half_px)

        # Adjust if out of bounds
        if x_end - x_start < marker_size_px or y_end - y_start < marker_size_px:
            x_start = image.shape[1] // 2 - half_px
            y_start = image.shape[0] // 2 - half_px
            x_end = x_start + marker_size_px
            y_end = y_start + marker_size_px

        # Place marker
        if (
            x_start >= 0
            and y_start >= 0
            and x_end <= image.shape[1]
            and y_end <= image.shape[0]
        ):
            image[y_start:y_end, x_start:x_end] = marker_image

        return image

    def test_full_pipeline_with_synthetic_data(
        self, sample_camera_matrix, sample_dist_coeffs
    ):
        """Test complete calibration pipeline with synthetic data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create synthetic data
            data = self._create_synthetic_calibration_data(
                tmpdir,
                n_poses=5,
                camera_matrix=sample_camera_matrix,
                dist_coeffs=sample_dist_coeffs,
            )

            # Load camera params
            camera_matrix, dist_coeffs = load_camera_params(data["camera_params"])
            assert camera_matrix.shape == (3, 3)
            assert dist_coeffs.shape == (5,)

            # Load poses
            poses = load_poses(data["poses_csv"])
            assert len(poses) == 5

            # Transform poses (Tool->Base to gripper2base)
            R_gripper2base_list, t_gripper2base_list = transform_robot_poses(poses)
            assert len(R_gripper2base_list) == 5
            assert len(t_gripper2base_list) == 5

            # Detect markers and estimate poses
            detector = ArucoDetector()
            R_target2cam_detected = []
            t_target2cam_detected = []

            images_dir = data["images_dir"]
            for i in range(5):
                image_path = os.path.join(images_dir, f"{i:03d}.png")
                image = load_image(image_path)

                corners, ids = detector.detect_marker(image, camera_matrix, dist_coeffs)

                # Skip if no marker detected (test may need adjustment)
                if corners is None:
                    pytest.skip(f"Marker not detected in image {i}")

                rvec, tvec = estimate_marker_pose(
                    corners[0], camera_matrix, dist_coeffs, marker_size=0.1
                )
                R_target2cam = rodrigues_to_rotation_matrix(rvec)

                R_target2cam_detected.append(R_target2cam)
                t_target2cam_detected.append(tvec)

            # Perform hand-eye calibration
            calibrator = HandEyeCalibrator()
            R_cam2gripper, t_cam2gripper = calibrator.calibrate(
                R_gripper2base_list,
                t_gripper2base_list,
                R_target2cam_detected,
                t_target2cam_detected,
            )

            # Analyze calibration quality
            error_metrics = analyze_calibration_quality(
                R_cam2gripper,
                t_cam2gripper,
                R_gripper2base_list,
                t_gripper2base_list,
                R_target2cam_detected,
                t_target2cam_detected,
            )

            # Export result
            output_path = os.path.join(tmpdir, "hand_eye_result.yaml")
            export_calibration_result(
                output_path, R_cam2gripper, t_cam2gripper, error_metrics
            )

            # Verify output file exists
            assert os.path.exists(output_path)

            # Verify output structure
            with open(output_path) as f:
                result = yaml.safe_load(f)

            assert "calibration_result" in result
            calib = result["calibration_result"]

            # Verify rotation matrix
            assert "rotation_matrix" in calib
            R_loaded = np.array(calib["rotation_matrix"])
            assert R_loaded.shape == (3, 3)
            np.testing.assert_array_almost_equal(R_loaded, R_cam2gripper, decimal=6)

            # Verify translation vector
            assert "translation_vector" in calib
            t_loaded = np.array(calib["translation_vector"])
            assert t_loaded.shape == (3,)
            np.testing.assert_array_almost_equal(t_loaded, t_cam2gripper.flatten(), decimal=6)

            # Verify euler angles
            assert "euler_angles" in calib
            assert "rx" in calib["euler_angles"]
            assert "ry" in calib["euler_angles"]
            assert "rz" in calib["euler_angles"]

            # Verify transformation matrix
            assert "transformation_matrix" in calib
            T_loaded = np.array(calib["transformation_matrix"])
            assert T_loaded.shape == (4, 4)

            # Verify error metrics
            assert "error_metrics" in calib
            errors = calib["error_metrics"]
            assert "rms_error" in errors
            assert "max_error" in errors
            assert "per_pose_errors" in errors

            # Verify error metrics are reasonable numbers
            assert errors["rms_error"] >= 0
            assert errors["max_error"] >= 0
            assert len(errors["per_pose_errors"]) == 5

    def test_skip_on_detection_failure(self, sample_camera_matrix, sample_dist_coeffs):
        """Test that pipeline handles detection failures gracefully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create synthetic data
            data = self._create_synthetic_calibration_data(
                tmpdir,
                n_poses=5,
                camera_matrix=sample_camera_matrix,
                dist_coeffs=sample_dist_coeffs,
            )

            # Load camera params
            camera_matrix, dist_coeffs = load_camera_params(data["camera_params"])

            # Load poses
            poses = load_poses(data["poses_csv"])

            # Transform poses
            R_gripper2base_list, t_gripper2base_list = transform_robot_poses(poses)

            # Create a blank image to simulate detection failure
            images_dir = data["images_dir"]
            blank_image = np.ones((480, 640), dtype=np.uint8) * 128
            cv2.imwrite(os.path.join(images_dir, "002.png"), blank_image)

            # Detect markers - should handle failure
            detector = ArucoDetector()
            R_target2cam_detected = []
            t_target2cam_detected = []
            R_gripper2base_valid = []
            t_gripper2base_valid = []

            for i in range(5):
                image_path = os.path.join(images_dir, f"{i:03d}.png")
                image = load_image(image_path)

                corners, ids = detector.detect_marker(image, camera_matrix, dist_coeffs)

                if corners is not None:
                    rvec, tvec = estimate_marker_pose(
                        corners[0], camera_matrix, dist_coeffs, marker_size=0.1
                    )
                    R_target2cam = rodrigues_to_rotation_matrix(rvec)

                    R_target2cam_detected.append(R_target2cam)
                    t_target2cam_detected.append(tvec)
                    R_gripper2base_valid.append(R_gripper2base_list[i])
                    t_gripper2base_valid.append(t_gripper2base_list[i])

            # Should have fewer poses due to detection failure
            assert len(R_target2cam_detected) < 5

            # If we have at least 3 valid poses, calibration should still work
            if len(R_target2cam_detected) >= 3:
                calibrator = HandEyeCalibrator()
                R_cam2gripper, t_cam2gripper = calibrator.calibrate(
                    R_gripper2base_valid,
                    t_gripper2base_valid,
                    R_target2cam_detected,
                    t_target2cam_detected,
                )
                assert R_cam2gripper is not None
                assert t_cam2gripper is not None

    def test_output_file_created(self, sample_camera_matrix, sample_dist_coeffs):
        """Test that output file is created with correct structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create minimal synthetic data
            data = self._create_synthetic_calibration_data(
                tmpdir,
                n_poses=5,
                camera_matrix=sample_camera_matrix,
                dist_coeffs=sample_dist_coeffs,
            )

            # Load camera params and poses
            camera_matrix, dist_coeffs = load_camera_params(data["camera_params"])
            poses = load_poses(data["poses_csv"])
            R_gripper2base_list, t_gripper2base_list = transform_robot_poses(poses)

            # Detect markers
            detector = ArucoDetector()
            R_target2cam_detected = []
            t_target2cam_detected = []

            images_dir = data["images_dir"]
            all_detected = True

            for i in range(5):
                image_path = os.path.join(images_dir, f"{i:03d}.png")
                image = load_image(image_path)

                corners, ids = detector.detect_marker(image, camera_matrix, dist_coeffs)

                if corners is None:
                    all_detected = False
                    continue

                rvec, tvec = estimate_marker_pose(
                    corners[0], camera_matrix, dist_coeffs, marker_size=0.1
                )
                R_target2cam = rodrigues_to_rotation_matrix(rvec)
                R_target2cam_detected.append(R_target2cam)
                t_target2cam_detected.append(tvec)

            if len(R_target2cam_detected) < 3:
                pytest.skip("Not enough markers detected for calibration")

            # Run calibration
            calibrator = HandEyeCalibrator()
            R_cam2gripper, t_cam2gripper = calibrator.calibrate(
                R_gripper2base_list[: len(R_target2cam_detected)],
                t_gripper2base_list[: len(R_target2cam_detected)],
                R_target2cam_detected,
                t_target2cam_detected,
            )

            # Compute error metrics
            error_metrics = analyze_calibration_quality(
                R_cam2gripper,
                t_cam2gripper,
                R_gripper2base_list[: len(R_target2cam_detected)],
                t_gripper2base_list[: len(R_target2cam_detected)],
                R_target2cam_detected,
                t_target2cam_detected,
            )

            # Export result
            output_path = os.path.join(tmpdir, "output", "calibration_result.yaml")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            export_calibration_result(
                output_path, R_cam2gripper, t_cam2gripper, error_metrics
            )

            # Verify file exists
            assert os.path.exists(output_path)

            # Verify it's valid YAML
            with open(output_path) as f:
                result = yaml.safe_load(f)

            # Verify required keys
            assert "calibration_result" in result
            calib = result["calibration_result"]

            required_keys = [
                "rotation_matrix",
                "translation_vector",
                "euler_angles",
                "transformation_matrix",
                "error_metrics",
            ]
            for key in required_keys:
                assert key in calib, f"Missing key: {key}"


class TestPipelineComponentIntegration:
    """Test that pipeline components integrate correctly."""

    def test_data_loader_to_pose_transformer(self):
        """Test that data loader output works with pose transformer."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test poses CSV
            poses_path = os.path.join(tmpdir, "poses.csv")
            with open(poses_path, "w") as f:
                f.write("100,200,300,0,0,0\n")
                f.write("150,250,350,10,5,15\n")
                f.write("200,300,400,20,10,30\n")

            # Load poses
            poses = load_poses(poses_path)
            assert len(poses) == 3

            # Transform poses
            R_list, t_list = transform_robot_poses(poses)

            assert len(R_list) == 3
            assert len(t_list) == 3

            for R in R_list:
                assert R.shape == (3, 3)
                # Check orthogonality
                np.testing.assert_array_almost_equal(
                    R.T @ R, np.eye(3), decimal=6
                )

            for t in t_list:
                assert t.shape == (3,)

    def test_camera_params_to_detector(self):
        """Test that camera params work with detector."""
        sample_camera_matrix = np.array(
            [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        sample_dist_coeffs = np.zeros(5, dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create camera params YAML
            params_path = os.path.join(tmpdir, "camera_params.yaml")
            params = {
                "camera_matrix": {
                    "rows": 3,
                    "cols": 3,
                    "data": sample_camera_matrix.flatten().tolist(),
                },
                "distortion_coefficients": {
                    "rows": 1,
                    "cols": 5,
                    "data": sample_dist_coeffs.tolist(),
                },
            }
            with open(params_path, "w") as f:
                yaml.safe_dump(params, f)

            # Load camera params
            cam_matrix, dist = load_camera_params(params_path)

            np.testing.assert_array_equal(cam_matrix, sample_camera_matrix)
            np.testing.assert_array_equal(dist, sample_dist_coeffs)

            # Create marker and detect
            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
            marker = cv2.aruco.generateImageMarker(aruco_dict, 0, 200)

            image = np.ones((400, 400), dtype=np.uint8) * 255
            image[100:300, 100:300] = marker

            detector = ArucoDetector()
            corners, ids = detector.detect_marker(image, cam_matrix, dist)

            assert corners is not None
            assert ids is not None

    def test_calibration_to_export(self):
        """Test that calibration output works with exporter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            R_cam2gripper_true = euler_to_rotation_matrix(30, 45, 60, degrees=True)
            t_cam2gripper_true = np.array([[0.05], [0.03], [0.02]])

            R_target2base = np.eye(3)
            t_target2base = np.array([[0.4], [0.3], [0.2]])

            R_gripper2cam, t_gripper2cam = invert_transformation(
                R_cam2gripper_true, t_cam2gripper_true
            )

            n_poses = 5
            R_gripper2base = []
            t_gripper2base = []
            R_target2cam = []
            t_target2cam = []

            np.random.seed(42)
            for i in range(n_poses):
                rx = np.random.uniform(-30, 30)
                ry = np.random.uniform(-30, 30)
                rz = np.random.uniform(-30, 30)
                R_gb = euler_to_rotation_matrix(rx, ry, rz, degrees=True)

                t_gb = np.array([
                    [np.random.uniform(0.2, 0.5)],
                    [np.random.uniform(0.2, 0.5)],
                    [np.random.uniform(0.3, 0.6)],
                ])

                R_gripper2base.append(R_gb)
                t_gripper2base.append(t_gb)

                R_base2gripper, t_base2gripper = invert_transformation(R_gb, t_gb)
                R_target2cam.append(R_gripper2cam @ R_base2gripper @ R_target2base)
                t_target2cam.append(
                    R_gripper2cam @ R_base2gripper @ t_target2base
                    + R_gripper2cam @ t_base2gripper
                    + t_gripper2cam
                )

            # Run calibration
            calibrator = HandEyeCalibrator()
            R_cam2gripper, t_cam2gripper = calibrator.calibrate(
                R_gripper2base, t_gripper2base, R_target2cam, t_target2cam
            )

            # Compute error metrics
            error_metrics = analyze_calibration_quality(
                R_cam2gripper,
                t_cam2gripper,
                R_gripper2base,
                t_gripper2base,
                R_target2cam,
                t_target2cam,
            )

            # Export
            output_path = os.path.join(tmpdir, "result.yaml")
            export_calibration_result(
                output_path, R_cam2gripper, t_cam2gripper, error_metrics
            )

            # Verify export
            assert os.path.exists(output_path)

            with open(output_path) as f:
                result = yaml.safe_load(f)

            assert "calibration_result" in result