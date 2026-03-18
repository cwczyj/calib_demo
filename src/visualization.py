"""Visualization module for ArUco detection and calibration results."""

from pathlib import Path
from typing import List

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Use non-interactive backend to avoid GUI requirements
matplotlib.use("Agg")


def draw_detected_marker(
    image: np.ndarray, corners: list, ids: np.ndarray | None
) -> np.ndarray:
    """Draw detected ArUco markers on an image.

    Args:
        image: Input image (BGR format)
        corners: List of marker corners from detectMarkers
        ids: Array of marker IDs

    Returns:
        Image with markers drawn on it
    """
    result = image.copy()
    cv2.aruco.drawDetectedMarkers(result, corners, ids)
    return result


def draw_coordinate_axes(
    image: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    axis_length: float = 0.05,
) -> np.ndarray:
    """Draw coordinate axes on an image using pose information.

    Args:
        image: Input image (BGR format)
        rvec: Rotation vector (3x1) in Rodrigues format
        tvec: Translation vector (3x1) in meters
        camera_matrix: 3x3 camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        axis_length: Length of the axes to draw in meters (default: 0.05)

    Returns:
        Image with coordinate axes drawn on it
    """
    result = image.copy()
    cv2.drawFrameAxes(result, camera_matrix, dist_coeffs, rvec, tvec, axis_length)
    return result


def save_visualization(image: np.ndarray, output_path: str) -> None:
    """Save visualization image to file.

    Args:
        image: Image to save (BGR format)
        output_path: Path to save the image to
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def create_error_plot(errors: list[float], output_path: str) -> None:
    """Create a bar chart of calibration errors and save to file.

    Args:
        errors: List of error values
        output_path: Path to save the plot to
    """
    plt.figure(figsize=(10, 6))

    if errors:
        plt.bar(range(len(errors)), errors)
        plt.xlabel("Sample Index")
        plt.ylabel("Error (m)")
        plt.title("Calibration Errors")
    else:
        plt.text(0.5, 0.5, "No errors to display", ha="center", va="center")
        plt.title("Calibration Errors (Empty)")

    plt.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def draw_robot_base_frame(
    image: np.ndarray,
    R_base2cam: np.ndarray,
    t_base2cam: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    axis_length: float = 0.1,
) -> np.ndarray:
    """Draw robot base coordinate frame axes on an image.

    Args:
        image: Input image (BGR format)
        R_base2cam: 3x3 rotation matrix from base to camera frame
        t_base2cam: 3x1 translation vector from base to camera frame (in meters)
        camera_matrix: 3x3 camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        axis_length: Length of the axes to draw in meters

    Returns:
        Image with base frame axes drawn on it
    """
    result = image.copy()

    # Convert rotation matrix to Rodrigues vector
    rvec, _ = cv2.Rodrigues(R_base2cam.astype(np.float64))

    # Draw the coordinate axes
    cv2.drawFrameAxes(result, camera_matrix, dist_coeffs, rvec, t_base2cam, axis_length, thickness=2)

    return result


def draw_robot_base_points(
    image: np.ndarray,
    R_base2cam: np.ndarray,
    t_base2cam: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    base_points: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Draw robot base points on an image.

    Args:
        image: Input image (BGR format)
        R_base2cam: 3x3 rotation matrix from base to camera frame
        t_base2cam: 3x1 translation vector from base to camera frame (in meters)
        camera_matrix: 3x3 camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        base_points: Dictionary of point names and their 3D positions in base frame (in meters)
                     Default is corners of a 200mm x 200mm base plate

    Returns:
        Image with base points drawn on it
    """
    result = image.copy()

    if base_points is None:
        # Default: 200mm x 200mm base plate corners
        half_size = 0.1  # 100mm
        base_points = {
            "origin": np.array([0, 0, 0], dtype=np.float32),
            "front_right": np.array([half_size, -half_size, 0], dtype=np.float32),
            "front_left": np.array([-half_size, -half_size, 0], dtype=np.float32),
            "back_right": np.array([half_size, half_size, 0], dtype=np.float32),
            "back_left": np.array([-half_size, half_size, 0], dtype=np.float32),
        }

    # Transform points to camera frame
    points_cam = []
    for name, point in base_points.items():
        point_cam = R_base2cam @ point + t_base2cam
        points_cam.append(point_cam)

    points_cam = np.array(points_cam, dtype=np.float64).reshape(-1, 1, 3)

    # Project points to image plane
    projected_points, _ = cv2.projectPoints(
        points_cam, np.zeros((3, 1)), np.zeros((3, 1)), camera_matrix, dist_coeffs
    )
    projected_points = projected_points.reshape(-1, 2)

    # Draw points
    colors = {
        "origin": (0, 255, 0),  # Green
        "front_right": (0, 0, 255),  # Blue
        "front_left": (255, 0, 0),  # Red
        "back_right": (255, 255, 0),  # Cyan
        "back_left": (255, 0, 255),  # Magenta
    }

    for i, (name, point) in enumerate(base_points.items()):
        pt = projected_points[i].astype(int)
        color = colors.get(name, (0, 255, 255))  # Yellow for unknown
        cv2.circle(result, tuple(pt), 5, color, -1)
        cv2.putText(result, name, tuple(pt + (10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    return result


def save_calibrated_frame_visualization(
    image: np.ndarray,
    R_base2cam: np.ndarray,
    t_base2cam: np.ndarray,
    R_target2cam: np.ndarray,
    t_target2cam: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    output_path: str,
    marker_size: float = 0.1,
) -> None:
    """Create comprehensive visualization with all coordinate frames.

    Args:
        image: Input image (BGR format)
        R_base2cam: 3x3 rotation matrix from base to camera frame
        t_base2cam: 3x1 translation vector from base to camera frame
        R_target2cam: 3x3 rotation matrix from target to camera frame
        t_target2cam: 3x1 translation vector from target to camera frame
        camera_matrix: 3x3 camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        output_path: Path to save the visualization
        marker_size: Size of the marker in meters
    """
    vis_image = image.copy()

    # Draw base frame axes (green, larger)
    rvec_base, _ = cv2.Rodrigues(R_base2cam.astype(np.float64))
    cv2.drawFrameAxes(vis_image, camera_matrix, dist_coeffs, rvec_base, t_base2cam, 0.15, thickness=3)

    # Draw target/marker frame axes (red)
    rvec_target, _ = cv2.Rodrigues(R_target2cam.astype(np.float64))
    cv2.drawFrameAxes(vis_image, camera_matrix, dist_coeffs, rvec_target, t_target2cam, 0.05, thickness=2)

    # Draw base points
    half_size = 0.1  # 100mm base plate
    base_points = {
        "origin": np.array([0, 0, 0], dtype=np.float32),
        "FR": np.array([half_size, -half_size, 0], dtype=np.float32),
        "FL": np.array([-half_size, -half_size, 0], dtype=np.float32),
        "BR": np.array([half_size, half_size, 0], dtype=np.float32),
        "BL": np.array([-half_size, half_size, 0], dtype=np.float32),
    }

    points_cam = []
    for name, point in base_points.items():
        point_cam = R_base2cam @ point + t_base2cam
        points_cam.append(point_cam)

    points_cam = np.array(points_cam, dtype=np.float64).reshape(-1, 1, 3)
    projected_points, _ = cv2.projectPoints(
        points_cam, np.zeros((3, 1)), np.zeros((3, 1)), camera_matrix, dist_coeffs
    )
    projected_points = projected_points.reshape(-1, 2)

    colors = {"origin": (0, 255, 0), "FR": (0, 0, 255), "FL": (255, 0, 0),
              "BR": (255, 255, 0), "BL": (255, 0, 255)}

    for i, (name, point) in enumerate(base_points.items()):
        pt = projected_points[i].astype(int)
        if 0 <= pt[0] < vis_image.shape[1] and 0 <= pt[1] < vis_image.shape[0]:
            color = colors.get(name, (0, 255, 255))
            cv2.circle(vis_image, tuple(pt), 4, color, -1)

    # Draw lines connecting base points (base plate outline)
    point_order = ["FR", "FL", "BL", "BR", "FR"]
    for i in range(len(point_order) - 1):
        idx1 = list(base_points.keys()).index(point_order[i])
        idx2 = list(base_points.keys()).index(point_order[i + 1])
        pt1 = projected_points[idx1].astype(int)
        pt2 = projected_points[idx2].astype(int)
        if (0 <= pt1[0] < vis_image.shape[1] and 0 <= pt1[1] < vis_image.shape[0] and
            0 <= pt2[0] < vis_image.shape[1] and 0 <= pt2[1] < vis_image.shape[0]):
            cv2.line(vis_image, tuple(pt1), tuple(pt2), (255, 165, 0), 1)  # Orange

    save_visualization(vis_image, output_path)


def save_marker_in_base_visualization(
    image: np.ndarray,
    R_base2cam: np.ndarray,
    t_base2cam: np.ndarray,
    R_target2cam: np.ndarray,
    t_target2cam: np.ndarray,
    target_point_in_base: np.ndarray,
    detected_marker_center: np.ndarray | None,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    output_path: str,
    marker_size: float = 0.1,
) -> None:
    """Create visualization showing the fixed marker point in base frame projected to image.

    This visualizes the concept: for Eye-in-Hand configuration, the marker is fixed in
    world space. After calibration, we can compute where the marker is in the base frame,
    and then project it back to each image using the robot poses.

    Args:
        image: Input image (BGR format)
        R_base2cam: 3x3 rotation matrix from base to camera frame (for this frame)
        t_base2cam: 3x1 translation vector from base to camera frame
        R_target2cam: 3x3 rotation matrix from target to camera frame (detected)
        t_target2cam: 3x1 translation vector from target to camera frame (detected)
        target_point_in_base: 3D position of target (marker) origin in base frame
        detected_marker_center: 2D position of detected marker center in image (or None)
        camera_matrix: 3x3 camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        output_path: Path to save the visualization
        marker_size: Size of the marker in meters
    """
    vis_image = image.copy()

    # Draw detected target/marker frame axes (blue)
    rvec_target, _ = cv2.Rodrigues(R_target2cam.astype(np.float64))
    cv2.drawFrameAxes(vis_image, camera_matrix, dist_coeffs, rvec_target, t_target2cam, 0.05, thickness=2)

    # Transform target point from base frame to camera frame
    # point_cam = R_base2cam @ target_point_in_base + t_base2cam
    target_point_cam = R_base2cam @ target_point_in_base.reshape(3, 1) + t_base2cam.reshape(3, 1)

    # Project to image plane
    projected_target, _ = cv2.projectPoints(
        target_point_cam.reshape(1, 1, 3).astype(np.float64),
        np.zeros((3, 1)),
        np.zeros((3, 1)),
        camera_matrix,
        dist_coeffs
    )
    projected_target = projected_target[0, 0].astype(int)

    # Draw the computed marker position (from base frame transform) as a green circle
    if 0 <= projected_target[0] < vis_image.shape[1] and 0 <= projected_target[1] < vis_image.shape[0]:
        cv2.circle(vis_image, tuple(projected_target), 8, (0, 255, 0), -1)  # Green circle
        cv2.putText(vis_image, "Marker (from Base)", (projected_target[0] + 10, projected_target[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Draw detected marker center for comparison (red circle)
    if detected_marker_center is not None:
        marker_center = detected_marker_center.astype(int)
        if 0 <= marker_center[0] < vis_image.shape[1] and 0 <= marker_center[1] < vis_image.shape[0]:
            cv2.circle(vis_image, tuple(marker_center), 5, (0, 0, 255), -1)  # Red circle
            cv2.putText(vis_image, "Detected", (marker_center[0] + 10, marker_center[1] + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    save_visualization(vis_image, output_path)
