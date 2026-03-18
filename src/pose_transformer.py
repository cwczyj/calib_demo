from typing import List, Tuple

import numpy as np

from src.pose_converter import euler_to_rotation_matrix, invert_transformation


def transform_robot_poses(
    poses: List[Tuple[float, float, float, float, float, float]]
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Transform robot poses from Tool→Base to gripper2base (Base→Tool).

    The input poses are in the format (x, y, z, rx, ry, rz) where:
    - x, y, z are in millimeters (translation from base to tool in base frame)
    - rx, ry, rz are in degrees (euler angles representing Tool→Base rotation)

    This represents the Tool→Base transformation. For hand-eye calibration,
    we need the inverse: Base→Tool (which is gripper2base in OpenCV terminology).

    Args:
        poses: List of poses, each as (x, y, z, rx, ry, rz) tuple

    Returns:
        Tuple of (R_list, t_list) where:
        - R_list: List of 3x3 rotation matrices (Base→Tool, i.e., gripper2base)
        - t_list: List of 3x1 translation vectors in meters (Base→Tool)
    """
    R_list = []
    t_list = []

    for pose in poses:
        x, y, z, rx, ry, rz = pose

        R_tool2base = euler_to_rotation_matrix(rx, ry, rz, degrees=True)
        t_tool2base = np.array([x, y, z]) / 1000.0

        R_base2tool, t_base2tool = invert_transformation(R_tool2base, t_tool2base)

        R_list.append(R_base2tool)
        t_list.append(t_base2tool)

    return R_list, t_list
