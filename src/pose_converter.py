from typing import Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R


def euler_to_rotation_matrix(rx: float, ry: float, rz: float, degrees: bool = True) -> np.ndarray:
    """Convert Euler angles to rotation matrix.

    Args:
        rx: Rotation around X axis
        ry: Rotation around Y axis
        rz: Rotation around Z axis
        degrees: If True, angles are in degrees; if False, angles are in radians

    Returns:
        3x3 rotation matrix
    """
    return R.from_euler("xyz", [rx, ry, rz], degrees=degrees).as_matrix()


def rotation_matrix_to_euler(R_mat: np.ndarray, degrees: bool = True) -> Tuple[float, float, float]:
    """Convert rotation matrix to Euler angles.

    Args:
        R_mat: 3x3 rotation matrix
        degrees: If True, return angles in degrees; if False, return angles in radians

    Returns:
        Tuple of (rx, ry, rz) rotation angles
    """
    return tuple(R.from_matrix(R_mat).as_euler("xyz", degrees=degrees))


def rotation_matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to Rodrigues rotation vector.

    Args:
        R: 3x3 rotation matrix

    Returns:
        3x1 Rodrigues rotation vector
    """
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    return rvec


def rodrigues_to_rotation_matrix(rvec: np.ndarray) -> np.ndarray:
    """Convert Rodrigues rotation vector to rotation matrix.

    Args:
        rvec: 3x1 Rodrigues rotation vector

    Returns:
        3x3 rotation matrix
    """
    R, _ = cv2.Rodrigues(rvec.astype(np.float64))
    return R


def invert_transformation(R: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Invert a rigid transformation (R, t).

    For a transformation T = [R | t], the inverse is:
    T_inv = [R^T | -R^T @ t]

    Args:
        R: 3x3 rotation matrix
        t: 3x1 translation vector

    Returns:
        Tuple of (R_inv, t_inv) where R_inv is the inverse rotation
        and t_inv is the inverse translation
    """
    R_inv = R.T
    t_inv = -R_inv @ t
    return R_inv, t_inv
