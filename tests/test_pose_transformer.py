"""Tests for pose_transformer module."""

import numpy as np
import pytest

from src.pose_transformer import transform_robot_poses


class TestTransformRobotPoses:
    """Test suite for transform_robot_poses function."""

    def test_transform_robot_poses_returns_lists(self):
        """Test that function returns lists of rotation matrices and translation vectors."""
        # Single pose: (x, y, z, rx, ry, rz) in mm and degrees
        poses = [(100.0, 200.0, 300.0, 30.0, 45.0, 60.0)]

        R_list, t_list = transform_robot_poses(poses)

        assert isinstance(R_list, list)
        assert isinstance(t_list, list)
        assert len(R_list) == 1
        assert len(t_list) == 1

    def test_transform_returns_correct_rotation_matrices(self):
        """Test that rotation matrices are correctly computed from euler angles."""
        # Zero rotation should give identity matrix
        poses = [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]

        R_list, t_list = transform_robot_poses(poses)

        R_expected = np.eye(3)
        np.testing.assert_array_almost_equal(R_list[0], R_expected, decimal=10)

    def test_transform_returns_correct_translation_vectors(self):
        """Test that translation vectors are correctly converted and inverted."""
        # Translation only, no rotation - after inversion, translation is negated
        poses = [(100.0, 200.0, 300.0, 0.0, 0.0, 0.0)]

        R_list, t_list = transform_robot_poses(poses)

        # With no rotation, inversion negates translation (mm to m, then negated)
        t_expected = np.array([-0.1, -0.2, -0.3])
        np.testing.assert_array_almost_equal(t_list[0], t_expected, decimal=10)

    def test_transform_multiple_poses(self):
        """Test that function handles multiple poses correctly."""
        poses = [
            (100.0, 200.0, 300.0, 30.0, 45.0, 60.0),
            (50.0, 100.0, 150.0, 10.0, 20.0, 30.0),
        ]

        R_list, t_list = transform_robot_poses(poses)

        assert len(R_list) == 2
        assert len(t_list) == 2

        # Verify rotations are valid (orthogonal with det=1)
        for R in R_list:
            np.testing.assert_array_almost_equal(R @ R.T, np.eye(3), decimal=10)
            assert np.abs(np.linalg.det(R) - 1.0) < 1e-10

        # Verify translations are 3D vectors
        for t in t_list:
            assert t.shape == (3,)
            assert np.all(np.abs(t) < 10)  # Reasonable range after mm->m conversion

    def test_inversion_is_correct(self):
        """Test that the transformation inversion produces correct result.

        The input is Tool→Base transformation. The output should be the inverse
        (Base→Tool), which is what calibrateHandEye expects as gripper2base.
        """
        # Simple case: translation only along x-axis
        poses = [(1000.0, 0.0, 0.0, 0.0, 0.0, 0.0)]  # 1m along x in Tool→Base

        R_list, t_list = transform_robot_poses(poses)

        # After inversion (Base→Tool), we should have -1m along x
        t_expected = np.array([-1.0, 0.0, 0.0])
        np.testing.assert_array_almost_equal(t_list[0], t_expected, decimal=10)

    def test_rotation_matrix_properties(self):
        """Test that returned rotation matrices are valid orthogonal matrices."""
        poses = [(100.0, 200.0, 300.0, 30.0, 45.0, 60.0)]

        R_list, t_list = transform_robot_poses(poses)
        R = R_list[0]

        # Check that R is orthogonal: R @ R.T = I
        np.testing.assert_array_almost_equal(R @ R.T, np.eye(3), decimal=10)
        # Check that det(R) = 1 (proper rotation)
        assert np.abs(np.linalg.det(R) - 1.0) < 1e-10

    def test_empty_input(self):
        """Test that empty input returns empty lists."""
        poses = []

        R_list, t_list = transform_robot_poses(poses)

        assert R_list == []
        assert t_list == []
