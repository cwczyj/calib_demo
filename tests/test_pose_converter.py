"""Tests for pose_converter module."""
import numpy as np
import pytest

from src.pose_converter import (
    euler_to_rotation_matrix,
    rotation_matrix_to_euler,
    rotation_matrix_to_rodrigues,
    rodrigues_to_rotation_matrix,
    invert_transformation,
)


class TestEulerToRotationMatrix:
    """Test euler_to_rotation_matrix function."""

    def test_returns_3x3_array(self):
        """Should return a 3x3 numpy array."""
        result = euler_to_rotation_matrix(0, 0, 0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (3, 3)

    def test_zero_angles_returns_identity(self):
        """Zero angles should return identity matrix."""
        result = euler_to_rotation_matrix(0, 0, 0)
        np.testing.assert_array_almost_equal(result, np.eye(3))

    def test_is_orthogonal(self):
        """Rotation matrix should be orthogonal (R.T @ R = I)."""
        result = euler_to_rotation_matrix(45, 30, 60)
        identity = result.T @ result
        np.testing.assert_array_almost_equal(identity, np.eye(3))

    def test_determinant_is_one(self):
        """Rotation matrix should have determinant 1."""
        result = euler_to_rotation_matrix(45, 30, 60)
        assert np.abs(np.linalg.det(result) - 1.0) < 1e-10

    def test_x_rotation_90_degrees(self):
        """90 degree rotation about X axis."""
        result = euler_to_rotation_matrix(90, 0, 0)
        expected = np.array([
            [1, 0, 0],
            [0, 0, -1],
            [0, 1, 0]
        ])
        np.testing.assert_array_almost_equal(result, expected)

    def test_y_rotation_90_degrees(self):
        """90 degree rotation about Y axis."""
        result = euler_to_rotation_matrix(0, 90, 0)
        expected = np.array([
            [0, 0, 1],
            [0, 1, 0],
            [-1, 0, 0]
        ])
        np.testing.assert_array_almost_equal(result, expected)

    def test_z_rotation_90_degrees(self):
        """90 degree rotation about Z axis."""
        result = euler_to_rotation_matrix(0, 0, 90)
        expected = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ])
        np.testing.assert_array_almost_equal(result, expected)

    def test_radians_mode(self):
        """Test with radians instead of degrees."""
        result_deg = euler_to_rotation_matrix(90, 0, 0, degrees=True)
        result_rad = euler_to_rotation_matrix(np.pi/2, 0, 0, degrees=False)
        np.testing.assert_array_almost_equal(result_deg, result_rad)


class TestRotationMatrixToEuler:
    """Test rotation_matrix_to_euler function."""

    def test_returns_tuple_of_three_floats(self):
        """Should return a tuple of three floats."""
        R = np.eye(3)
        result = rotation_matrix_to_euler(R)
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert all(isinstance(x, (int, float, np.floating)) for x in result)

    def test_identity_returns_zero_angles(self):
        """Identity matrix should return zero angles."""
        R = np.eye(3)
        result = rotation_matrix_to_euler(R)
        np.testing.assert_array_almost_equal(result, [0, 0, 0])

    def test_radians_mode(self):
        """Test with radians instead of degrees."""
        R = euler_to_rotation_matrix(45, 30, 60, degrees=True)
        result_deg = rotation_matrix_to_euler(R, degrees=True)
        result_rad = rotation_matrix_to_euler(R, degrees=False)
        np.testing.assert_array_almost_equal(
            np.array(result_deg) * np.pi / 180,
            result_rad
        )


class TestRoundTripConversion:
    """Test round-trip conversions."""

    @pytest.mark.parametrize("rx, ry, rz", [
        (0, 0, 0),
        (45, 30, 60),
        (90, 0, 0),
        (0, 90, 0),
        (0, 0, 90),
        (-45, 30, -60),
        (180, 90, 0),
    ])
    def test_euler_to_matrix_to_euler(self, rx, ry, rz):
        """Euler -> Matrix -> Euler should give original angles."""
        R_mat = euler_to_rotation_matrix(rx, ry, rz)
        rx_back, ry_back, rz_back = rotation_matrix_to_euler(R_mat)
        np.testing.assert_array_almost_equal(
            [rx, ry, rz],
            [rx_back, ry_back, rz_back]
        )

    @pytest.mark.parametrize("rx, ry, rz", [
        (0, 0, 0),
        (45, 30, 60),
        (90, 0, 0),
    ])
    def test_matrix_to_euler_to_matrix(self, rx, ry, rz):
        """Original Matrix -> Euler -> Matrix should give same matrix."""
        R_orig = euler_to_rotation_matrix(rx, ry, rz)
        euler_angles = rotation_matrix_to_euler(R_orig)
        R_back = euler_to_rotation_matrix(*euler_angles)
        np.testing.assert_array_almost_equal(R_orig, R_back)


class TestRotationMatrixToRodrigues:
    """Tests for rotation_matrix_to_rodrigues function."""

    def test_rotation_matrix_to_rodrigues_returns_3x1(self):
        """Test that rotation_matrix_to_rodrigues returns a 3x1 array."""
        # Identity rotation
        R = np.eye(3, dtype=np.float64)
        rvec = rotation_matrix_to_rodrigues(R)

        assert rvec.shape == (3, 1), f"Expected shape (3, 1), got {rvec.shape}"
        assert rvec.dtype == np.float64


class TestRodriguesToRotationMatrix:
    """Tests for rodrigues_to_rotation_matrix function."""

    def test_rodrigues_to_rotation_matrix_returns_3x3(self):
        """Test that rodrigues_to_rotation_matrix returns a 3x3 array."""
        # Zero rotation vector
        rvec = np.zeros((3, 1), dtype=np.float64)
        R = rodrigues_to_rotation_matrix(rvec)

        assert R.shape == (3, 3), f"Expected shape (3, 3), got {R.shape}"
        assert R.dtype == np.float64


class TestRodriguesRoundTrip:
    """Tests for Rodrigues conversion round-trip."""

    def test_rodrigues_round_trip(self):
        """Test that R -> rvec -> R round-trip preserves rotation."""
        # Create a random rotation matrix
        angle = np.pi / 4  # 45 degrees
        axis = np.array([1, 1, 1], dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        rvec_original = axis * angle
        rvec_original = rvec_original.reshape(3, 1)

        # Convert to rotation matrix
        R = rodrigues_to_rotation_matrix(rvec_original)

        # Convert back to Rodrigues vector
        rvec_recovered = rotation_matrix_to_rodrigues(R)

        # Should be the same (or equivalent - opposite direction is also valid)
        assert rvec_recovered.shape == (3, 1)
        # Check if either the vector or its negative matches (both represent same rotation)
        is_same = np.allclose(rvec_recovered, rvec_original, atol=1e-6)
        is_opposite = np.allclose(rvec_recovered, -rvec_original, atol=1e-6)
        assert is_same or is_opposite, "Round-trip failed"


class TestInvertTransformation:
    """Tests for invert_transformation function."""

    def test_invert_transformation_returns_tuple(self):
        """Test that invert_transformation returns a tuple of two arrays."""
        R = np.eye(3, dtype=np.float64)
        t = np.array([1, 2, 3], dtype=np.float64).reshape(3, 1)

        result = invert_transformation(R, t)

        assert isinstance(result, tuple)
        assert len(result) == 2
        R_inv, t_inv = result
        assert R_inv.shape == (3, 3)
        assert t_inv.shape == (3, 1)

    def test_invert_transformation_correct_values(self):
        """Test that invert_transformation produces correct inverse."""
        # Identity rotation with translation
        R = np.eye(3, dtype=np.float64)
        t = np.array([1, 2, 3], dtype=np.float64).reshape(3, 1)

        R_inv, t_inv = invert_transformation(R, t)

        # For identity: R_inv = I.T = I, t_inv = -I.T @ t = -t
        expected_R_inv = np.eye(3, dtype=np.float64)
        expected_t_inv = -t

        assert np.allclose(R_inv, expected_R_inv, atol=1e-10)
        assert np.allclose(t_inv, expected_t_inv, atol=1e-10)
