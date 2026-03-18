"""Error analyzer module for calibration quality metrics."""

import numpy as np
from typing import List, Dict


def calculate_rms_error(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
    """Calculate Root Mean Square Error.

    RMS = sqrt(mean((predictions - ground_truth)^2))

    Args:
        predictions: Predicted values
        ground_truth: Ground truth values

    Returns:
        RMS error as a float
    """
    return float(np.sqrt(np.mean((predictions - ground_truth) ** 2)))


def calculate_max_error(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
    """Calculate maximum absolute error.

    Max error = max(|predictions - ground_truth|)

    Args:
        predictions: Predicted values
        ground_truth: Ground truth values

    Returns:
        Maximum absolute error as a float
    """
    return float(np.max(np.abs(predictions - ground_truth)))


def analyze_calibration_quality(
    R_cam2gripper: np.ndarray,
    t_cam2gripper: np.ndarray,
    R_gripper2base_list: List[np.ndarray],
    t_gripper2base_list: List[np.ndarray],
    R_target2cam_list: List[np.ndarray],
    t_target2cam_list: np.ndarray,
) -> Dict:
    """Analyze calibration quality by computing reprojection-like errors.

    For fixed marker, T_target2base should be constant across all poses.
    T_target2base = T_gripper2base @ T_cam2gripper @ T_target2cam

    Args:
        R_cam2gripper: Camera to gripper rotation (3x3)
        t_cam2gripper: Camera to gripper translation (3,)
        R_gripper2base_list: List of gripper to base rotations
        t_gripper2base_list: List of gripper to base translations
        R_target2cam_list: List of target to camera rotations
        t_target2cam_list: List of target to camera translations

    Returns:
        Dictionary with:
            - rms_error: Root mean square error across all poses
            - max_error: Maximum error across all poses
            - per_pose_errors: List of errors for each pose
    """
    target2base_positions = []

    for R_gb, t_gb, R_tc, t_tc in zip(
        R_gripper2base_list,
        t_gripper2base_list,
        R_target2cam_list,
        t_target2cam_list,
    ):
        # Compute T_target2base = T_gripper2base @ T_cam2gripper @ T_target2cam
        # For position: t_target2base = R_gb @ (R_cg @ t_tc + t_cg) + t_gb
        t_target2base = R_gb @ (R_cam2gripper @ t_tc + t_cam2gripper) + t_gb
        target2base_positions.append(t_target2base)

    # For fixed marker, all positions should be the same
    # Use mean position as reference
    reference_position = np.mean(target2base_positions, axis=0)

    # Calculate errors as deviation from reference
    per_pose_errors = [
        float(np.linalg.norm(pos - reference_position))
        for pos in target2base_positions
    ]

    predictions = np.array(per_pose_errors)
    ground_truth = np.zeros_like(predictions)

    return {
        "rms_error": calculate_rms_error(predictions, ground_truth),
        "max_error": calculate_max_error(predictions, ground_truth),
        "per_pose_errors": per_pose_errors,
    }
