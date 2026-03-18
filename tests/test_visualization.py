"""Tests for visualization module."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest


class TestDrawDetectedMarker:
    """Tests for draw_detected_marker function."""

    @pytest.fixture
    def sample_image(self):
        """Create a sample image for testing."""
        return np.ones((400, 400, 3), dtype=np.uint8) * 255

    @pytest.fixture
    def sample_corners(self):
        """Create sample marker corners for testing."""
        # Corners format: list of arrays with shape (1, 4, 2)
        corners = [
            np.array(
                [[[100, 100], [200, 100], [200, 200], [100, 200]]], dtype=np.float32
            )
        ]
        return corners

    @pytest.fixture
    def sample_ids(self):
        """Create sample marker IDs for testing."""
        return np.array([[0]], dtype=np.int32)

    def test_draw_detected_marker_returns_image(
        self, sample_image, sample_corners, sample_ids
    ):
        """Test that draw_detected_marker returns an image."""
        from src.visualization import draw_detected_marker

        result = draw_detected_marker(sample_image, sample_corners, sample_ids)

        assert result is not None
        assert isinstance(result, np.ndarray)
        assert result.shape == sample_image.shape

    def test_draw_detected_marker_preserves_image_dimensions(
        self, sample_corners, sample_ids
    ):
        """Test that output image has same dimensions as input."""
        from src.visualization import draw_detected_marker

        # Test different image sizes
        for height, width in [(400, 400), (480, 640), (720, 1280)]:
            image = np.ones((height, width, 3), dtype=np.uint8) * 255
            result = draw_detected_marker(image, sample_corners, sample_ids)
            assert result.shape == (height, width, 3)


class TestDrawCoordinateAxes:
    """Tests for draw_coordinate_axes function."""

    @pytest.fixture
    def sample_image(self):
        """Create a sample image for testing."""
        return np.ones((400, 400, 3), dtype=np.uint8) * 255

    @pytest.fixture
    def sample_camera_matrix(self):
        """Return sample camera matrix for testing."""
        return np.array(
            [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @pytest.fixture
    def sample_dist_coeffs(self):
        """Return sample distortion coefficients for testing."""
        return np.zeros(5, dtype=np.float64)

    @pytest.fixture
    def sample_rvec(self):
        """Return sample rotation vector for testing."""
        return np.array([[0.0], [0.0], [0.0]], dtype=np.float64)

    @pytest.fixture
    def sample_tvec(self):
        """Return sample translation vector for testing."""
        return np.array([[0.0], [0.0], [1.0]], dtype=np.float64)

    def test_draw_coordinate_axes_returns_image(
        self, sample_image, sample_rvec, sample_tvec, sample_camera_matrix, sample_dist_coeffs
    ):
        """Test that draw_coordinate_axes returns an image."""
        from src.visualization import draw_coordinate_axes

        result = draw_coordinate_axes(
            sample_image, sample_rvec, sample_tvec, sample_camera_matrix, sample_dist_coeffs
        )

        assert result is not None
        assert isinstance(result, np.ndarray)
        assert result.shape == sample_image.shape

    def test_draw_coordinate_axes_with_custom_axis_length(
        self, sample_image, sample_rvec, sample_tvec, sample_camera_matrix, sample_dist_coeffs
    ):
        """Test that draw_coordinate_axes works with custom axis length."""
        from src.visualization import draw_coordinate_axes

        for axis_length in [0.01, 0.05, 0.1, 0.2]:
            result = draw_coordinate_axes(
                sample_image,
                sample_rvec,
                sample_tvec,
                sample_camera_matrix,
                sample_dist_coeffs,
                axis_length=axis_length,
            )
            assert result is not None
            assert isinstance(result, np.ndarray)


class TestSaveVisualization:
    """Tests for save_visualization function."""

    @pytest.fixture
    def sample_image(self):
        """Create a sample image for testing."""
        return np.ones((400, 400, 3), dtype=np.uint8) * 255

    def test_save_visualization_creates_file(self, sample_image):
        """Test that save_visualization creates a file."""
        from src.visualization import save_visualization

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_output.png"
            save_visualization(sample_image, str(output_path))
            assert output_path.exists()

    def test_save_visualization_creates_valid_image(self, sample_image):
        """Test that saved file is a valid image."""
        from src.visualization import save_visualization

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_output.png"
            save_visualization(sample_image, str(output_path))

            # Verify the file can be read back as an image
            loaded_image = cv2.imread(str(output_path))
            assert loaded_image is not None
            assert loaded_image.shape == sample_image.shape


class TestCreateErrorPlot:
    """Tests for create_error_plot function."""

    @pytest.fixture
    def sample_errors(self):
        """Create sample error data for testing."""
        return [0.001, 0.002, 0.0015, 0.003, 0.0025]

    def test_create_error_plot_creates_file(self, sample_errors):
        """Test that create_error_plot creates a file."""
        from src.visualization import create_error_plot

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "error_plot.png"
            create_error_plot(sample_errors, str(output_path))
            assert output_path.exists()

    def test_create_error_plot_creates_non_empty_file(self, sample_errors):
        """Test that created file is non-empty."""
        from src.visualization import create_error_plot

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "error_plot.png"
            create_error_plot(sample_errors, str(output_path))
            assert output_path.stat().st_size > 0

    def test_create_error_plot_with_empty_errors(self):
        """Test that create_error_plot handles empty error list."""
        from src.visualization import create_error_plot

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "error_plot.png"
            create_error_plot([], str(output_path))
            assert output_path.exists()
