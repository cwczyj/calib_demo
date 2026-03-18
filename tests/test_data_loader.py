"""Tests for data_loader module."""

import pytest
import numpy as np
from pathlib import Path


class TestLoadPoses:
    """Tests for load_poses function."""

    def test_load_poses_returns_list_of_tuples(self):
        """Test that load_poses returns a list of 6-element tuples."""
        from src.data_loader import load_poses

        csv_path = Path("data/sample_poses.csv")
        poses = load_poses(str(csv_path))

        assert isinstance(poses, list)
        assert len(poses) == 3
        for pose in poses:
            assert isinstance(pose, tuple)
            assert len(pose) == 6
            for value in pose:
                assert isinstance(value, float)

    def test_load_poses_raises_on_missing_file(self):
        """Test that load_poses raises FileNotFoundError for non-existent file."""
        from src.data_loader import load_poses

        with pytest.raises(FileNotFoundError):
            load_poses("data/nonexistent.csv")


class TestLoadCameraParams:
    """Tests for load_camera_params function."""

    def test_load_camera_params_returns_tuple(self):
        """Test that load_camera_params returns a tuple of two arrays."""
        from src.data_loader import load_camera_params

        yaml_path = Path("data/sample_camera_params.yaml")
        camera_matrix, dist_coeffs = load_camera_params(str(yaml_path))

        assert isinstance(camera_matrix, np.ndarray)
        assert isinstance(dist_coeffs, np.ndarray)

    def test_load_camera_params_returns_correct_shapes(self):
        """Test that camera_matrix is 3x3 and dist_coeffs is (5,)."""
        from src.data_loader import load_camera_params

        yaml_path = Path("data/sample_camera_params.yaml")
        camera_matrix, dist_coeffs = load_camera_params(str(yaml_path))

        assert camera_matrix.shape == (3, 3)
        assert dist_coeffs.shape == (5,)


class TestLoadImage:
    """Tests for load_image function."""

    def test_load_image_returns_numpy_array(self):
        """Test that load_image returns a numpy array."""
        from src.data_loader import load_image

        # Create a simple test image using OpenCV
        import cv2
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a simple 10x10 RGB image
            test_image = np.zeros((10, 10, 3), dtype=np.uint8)
            image_path = os.path.join(tmpdir, "test_image.png")
            cv2.imwrite(image_path, test_image)

            loaded = load_image(image_path)

            assert isinstance(loaded, np.ndarray)
            assert loaded.shape == (10, 10, 3)
