"""Result exporter module for calibration results."""

import numpy as np
import yaml

from src.pose_converter import rotation_matrix_to_euler


def export_calibration_result(
    output_path: str,
    R_cam2gripper: np.ndarray,
    t_cam2gripper: np.ndarray,
    error_metrics: dict
) -> None:
    """Export calibration result to YAML file.

    Args:
        output_path: Path to output YAML file
        R_cam2gripper: 3x3 rotation matrix from camera to gripper
        t_cam2gripper: 3x1 translation vector from camera to gripper (in meters)
        error_metrics: Dictionary containing error metrics (rms_error, max_error, etc.)
    """
    rx, ry, rz = rotation_matrix_to_euler(R_cam2gripper, degrees=True)

    t_flat = t_cam2gripper.flatten()

    T_homogeneous = _create_homogeneous_matrix(R_cam2gripper, t_cam2gripper)

    result = {
        "calibration_result": {
            "rotation_matrix": R_cam2gripper.tolist(),
            "translation_vector": t_flat.tolist(),
            "euler_angles": {
                "rx": float(rx),
                "ry": float(ry),
                "rz": float(rz)
            },
            "transformation_matrix": T_homogeneous.tolist(),
            "error_metrics": error_metrics
        }
    }

    with open(output_path, 'w') as f:
        yaml.safe_dump(result, f, default_flow_style=False)


def _create_homogeneous_matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Create 4x4 homogeneous transformation matrix from R and t.

    Args:
        R: 3x3 rotation matrix
        t: 3x1 or 3 translation vector

    Returns:
        4x4 homogeneous transformation matrix
    """
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.flatten()
    return T
