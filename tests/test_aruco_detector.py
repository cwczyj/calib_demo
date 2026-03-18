"""Tests for ArUco detector module."""

import pytest
import numpy as np
import cv2


class TestArucoDetectorInitialization:
    """Tests for ArucoDetector initialization."""

    def test_aruco_detector_initializes(self):
        """Test that ArucoDetector initializes with DICT_5X5_100."""
        from src.aruco_detector import ArucoDetector

        detector = ArucoDetector()

        assert detector is not None
        assert detector.dictionary is not None

    def test_uses_dict_5x5_100(self):
        """Test that ArucoDetector uses DICT_5X5_100 dictionary."""
        from src.aruco_detector import ArucoDetector

        detector = ArucoDetector()

        # Verify the dictionary is 5X5_100 by checking we can generate marker ID 99
        # (DICT_5X5_100 has markers 0-99)
        marker_image = cv2.aruco.generateImageMarker(detector.dictionary, 99, 200)
        assert marker_image is not None
        assert marker_image.shape == (200, 200)


class TestArucoDetectorDetection:
    """Tests for ArUco marker detection."""

    @pytest.fixture
    def detector(self):
        """Create an ArucoDetector instance."""
        from src.aruco_detector import ArucoDetector

        return ArucoDetector()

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
    def synthetic_marker_image(self, detector):
        """Create a synthetic ArUco marker image for testing."""
        marker_image = cv2.aruco.generateImageMarker(detector.dictionary, 0, 200)
        # Add white border around marker for better detection
        image = np.ones((400, 400), dtype=np.uint8) * 255
        image[100:300, 100:300] = marker_image
        return image

    def test_detect_marker_returns_corners_and_ids(
        self, detector, synthetic_marker_image, sample_camera_matrix, sample_dist_coeffs
    ):
        """Test that detect_marker returns corners and ids when marker is present."""
        corners, ids = detector.detect_marker(
            synthetic_marker_image, sample_camera_matrix, sample_dist_coeffs
        )

        assert corners is not None
        assert ids is not None
        assert len(corners) == 1  # One marker detected
        assert len(ids) == 1  # One ID
        assert ids[0] == 0  # Marker ID 0

    def test_detect_marker_returns_none_when_not_found(
        self, detector, sample_camera_matrix, sample_dist_coeffs
    ):
        """Test that detect_marker returns (None, None) when no marker is found."""
        # Create a blank white image with no marker
        blank_image = np.ones((400, 400, 3), dtype=np.uint8) * 255

        corners, ids = detector.detect_marker(
            blank_image, sample_camera_matrix, sample_dist_coeffs
        )

        assert corners is None
        assert ids is None

    def test_detect_marker_corners_shape(self, detector, synthetic_marker_image, sample_camera_matrix, sample_dist_coeffs):
        """Test that detected corners have correct shape (1, 4, 2)."""
        corners, ids = detector.detect_marker(
            synthetic_marker_image, sample_camera_matrix, sample_dist_coeffs
        )

        assert corners is not None
        # corners should be a list with one element, each element is (1, 4, 2)
        assert corners[0].shape == (1, 4, 2)


class TestEstimateMarkerPose:
    """Tests for estimate_marker_pose function."""

    @pytest.fixture
    def detector(self):
        """Create an ArucoDetector instance."""
        from src.aruco_detector import ArucoDetector

        return ArucoDetector()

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
    def synthetic_marker_image_with_corners(self, detector):
        """Create a synthetic ArUco marker and return image with corners."""
        marker_image = cv2.aruco.generateImageMarker(detector.dictionary, 0, 200)
        # Add white border around marker for better detection
        image = np.ones((400, 400), dtype=np.uint8) * 255
        image[100:300, 100:300] = marker_image

        # Detect corners
        corners, ids, _ = detector._detector.detectMarkers(image)
        return corners, ids

    def test_estimate_marker_pose_returns_rvec_tvec(
        self, synthetic_marker_image_with_corners, sample_camera_matrix, sample_dist_coeffs
    ):
        """Test that estimate_marker_pose returns rvec and tvec."""
        from src.aruco_detector import estimate_marker_pose

        corners, ids = synthetic_marker_image_with_corners

        rvec, tvec = estimate_marker_pose(
            corners[0], sample_camera_matrix, sample_dist_coeffs, marker_size=0.1
        )

        assert rvec is not None
        assert tvec is not None

    def test_estimate_marker_pose_correct_shapes(
        self, synthetic_marker_image_with_corners, sample_camera_matrix, sample_dist_coeffs
    ):
        """Test that rvec and tvec have correct shapes (3x1)."""
        from src.aruco_detector import estimate_marker_pose

        corners, ids = synthetic_marker_image_with_corners

        rvec, tvec = estimate_marker_pose(
            corners[0], sample_camera_matrix, sample_dist_coeffs, marker_size=0.1
        )

        assert rvec.shape == (3, 1)
        assert tvec.shape == (3, 1)

    def test_estimate_marker_pose_with_known_marker(
        self, synthetic_marker_image_with_corners, sample_camera_matrix, sample_dist_coeffs
    ):
        """Test pose estimation with a known synthetic marker."""
        from src.aruco_detector import estimate_marker_pose

        corners, ids = synthetic_marker_image_with_corners

        # Test with different marker sizes
        for marker_size in [0.05, 0.1, 0.2]:
            rvec, tvec = estimate_marker_pose(
                corners[0], sample_camera_matrix, sample_dist_coeffs, marker_size=marker_size
            )

            assert rvec is not None
            assert tvec is not None
            assert rvec.shape == (3, 1)
            assert tvec.shape == (3, 1)
            # Translation vector should be finite and reasonable
            assert np.all(np.isfinite(tvec))
            assert np.all(np.isfinite(rvec))