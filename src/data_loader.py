"""Data loader module for eye-in-hand calibration."""

import csv
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import yaml


def load_poses(csv_path: str) -> List[Tuple[float, float, float, float, float, float]]:
    """Load robot poses from a CSV file.

    Args:
        csv_path: Path to CSV file without header, format: x,y,z,rx,ry,rz

    Returns:
        List of (x, y, z, rx, ry, rz) tuples

    Raises:
        FileNotFoundError: If the file does not exist
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {csv_path}")

    poses = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) == 6:
                pose = tuple(float(val) for val in row)
                poses.append(pose)

    return poses


def load_camera_params(yaml_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load camera parameters from OpenCV-style YAML file.

    Args:
        yaml_path: Path to YAML file with camera_matrix and distortion_coefficients

    Returns:
        Tuple of (camera_matrix 3x3, dist_coeffs shape (5,))

    Raises:
        FileNotFoundError: If the file does not exist
    """
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {yaml_path}")

    with open(path, "r") as f:
        data = yaml.safe_load(f)

    camera_data = data["camera_matrix"]["data"]
    camera_matrix = np.array(camera_data).reshape(3, 3)

    dist_data = data["distortion_coefficients"]["data"]
    dist_coeffs = np.array(dist_data)

    return camera_matrix, dist_coeffs


def load_image(image_path: str) -> np.ndarray:
    """Load an image from file.

    Args:
        image_path: Path to image file

    Returns:
        Image as numpy array

    Raises:
        FileNotFoundError: If the file does not exist
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {image_path}")

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    return image
