"""ArUco marker detector module."""

import cv2
import numpy as np


class ArucoDetector:
    """ArUco marker detector using DICT_5X5_100 dictionary."""

    def __init__(self):
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        self._detector = cv2.aruco.ArucoDetector(
            self.dictionary, cv2.aruco.DetectorParameters()
        )

    def detect_marker(
        self, image: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray
    ) -> tuple:
        """Detect ArUco marker in image.

        Args:
            image: Input image (grayscale or BGR)
            camera_matrix: 3x3 camera intrinsic matrix
            dist_coeffs: Distortion coefficients

        Returns:
            Tuple of (corners, ids) or (None, None) if no marker found
        """
        corners, ids, _ = self._detector.detectMarkers(image)

        if ids is None or len(ids) == 0:
            return None, None

        return corners, ids


def estimate_marker_pose(
    corners: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    marker_size: float = 0.1,
) -> tuple:
    """Estimate 3D pose of an ArUco marker from its corners.

    Uses cv2.solvePnP with SOLVEPNP_IPPE_SQUARE algorithm optimized for
    planar square markers like ArUco.

    Args:
        corners: Marker corners from detectMarkers (shape: (1, 4, 2))
        camera_matrix: 3x3 camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        marker_size: Size of the marker in meters (default: 0.1m = 100mm)

    Returns:
        Tuple of (rvec, tvec) where:
        - rvec: Rotation vector (3x1) in Rodrigues format
        - tvec: Translation vector (3x1) in meters
    """
    # Define 3D object points for the marker corners (in marker coordinate frame)
    # OpenCV ArUco corner order: top-left, top-right, bottom-right, bottom-left
    half_size = marker_size / 2.0
    obj_points = np.array([
        [-half_size, half_size, 0],   # top-left
        [half_size, half_size, 0],    # top-right
        [half_size, -half_size, 0],   # bottom-right
        [-half_size, -half_size, 0],  # bottom-left
    ], dtype=np.float32)

    # Use SOLVEPNP_IPPE_SQUARE which is optimized for planar square markers
    success, rvec, tvec = cv2.solvePnP(
        obj_points, corners[0], camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE
    )

    return rvec, tvec
