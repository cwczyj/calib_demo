from typing import List, Tuple

import cv2
import numpy as np


class HandEyeCalibrator:
    """Hand-eye calibration using OpenCV's calibrateHandEye with PARK method."""

    def calibrate(
        self,
        R_gripper2base: List[np.ndarray],
        t_gripper2base: List[np.ndarray],
        R_target2cam: List[np.ndarray],
        t_target2cam: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Perform hand-eye calibration to find camera-to-gripper transformation.

        Args:
            R_gripper2base: List of 3x3 rotation matrices (gripper to base)
            t_gripper2base: List of 3x1 translation vectors (gripper to base)
            R_target2cam: List of 3x3 rotation matrices (target to camera)
            t_target2cam: List of 3x1 translation vectors (target to camera)

        Returns:
            Tuple of (R_cam2gripper, t_cam2gripper) where:
            - R_cam2gripper: 3x3 rotation matrix (camera to gripper)
            - t_cam2gripper: 3x1 translation vector (camera to gripper)

        Raises:
            ValueError: If input validation fails
        """
        self._validate_inputs(
            R_gripper2base, t_gripper2base, R_target2cam, t_target2cam
        )

        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            R_gripper2base,
            t_gripper2base,
            R_target2cam,
            t_target2cam,
            method=cv2.CALIB_HAND_EYE_PARK,
        )

        return R_cam2gripper, t_cam2gripper

    def _validate_inputs(
        self,
        R_gripper2base: List[np.ndarray],
        t_gripper2base: List[np.ndarray],
        R_target2cam: List[np.ndarray],
        t_target2cam: List[np.ndarray],
    ) -> None:
        """Validate input data for calibration.

        Args:
            R_gripper2base: List of 3x3 rotation matrices
            t_gripper2base: List of 3x1 translation vectors
            R_target2cam: List of 3x3 rotation matrices
            t_target2cam: List of 3x1 translation vectors

        Raises:
            ValueError: If inputs are invalid
        """
        n_poses = len(R_gripper2base)

        if n_poses < 3:
            raise ValueError(
                f"PARK method requires at least 3 poses, got {n_poses}"
            )

        lengths = [
            len(R_gripper2base),
            len(t_gripper2base),
            len(R_target2cam),
            len(t_target2cam),
        ]
        if len(set(lengths)) != 1:
            raise ValueError(
                f"All input lists must have same length, got {lengths}"
            )