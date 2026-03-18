"""Pytest fixtures for eye-in-hand calibration tests."""

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def test_data_dir() -> Path:
    """Return path to test data directory."""
    return Path("data")


@pytest.fixture
def sample_camera_params(test_data_dir: Path) -> dict:
    """Return sample camera parameters for testing.

    Loads from data/sample_camera_params.yaml if available.
    Returns default parameters if file doesn't exist.
    """
    params_file = test_data_dir / "sample_camera_params.yaml"
    if params_file.exists():
        with open(params_file) as f:
            return yaml.safe_load(f)
    return {
        "camera_matrix": [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
        "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        "image_width": 640,
        "image_height": 480,
    }


@pytest.fixture
def sample_poses(test_data_dir: Path) -> list[tuple[float, float, float, float, float, float]]:
    """Return sample robot poses for testing.

    Loads from data/sample_poses.csv if available.
    Returns default poses if file doesn't exist.

    Returns:
        List of (x, y, z, rx, ry, rz) tuples in mm and degrees.
    """
    poses_file = test_data_dir / "sample_poses.csv"
    if poses_file.exists():
        poses = []
        with open(poses_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    values = [float(v) for v in line.split(",")]
                    poses.append(tuple(values))
        return poses
    return [
        (100.0, 200.0, 300.0, 0.0, 0.0, 0.0),
        (150.0, 250.0, 350.0, 10.0, 5.0, 15.0),
    ]
