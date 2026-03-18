#!/usr/bin/env python3
"""Main CLI program for eye-in-hand calibration."""

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from src.aruco_detector import ArucoDetector, estimate_marker_pose
from src.data_loader import load_camera_params, load_image, load_poses
from src.error_analyzer import analyze_calibration_quality
from src.hand_eye_calibrator import HandEyeCalibrator
from src.pose_transformer import transform_robot_poses
from src.result_exporter import export_calibration_result
from src.visualization import (
    create_error_plot,
    draw_coordinate_axes,
    draw_detected_marker,
    save_marker_in_base_visualization,
    save_visualization,
)


def parse_args(args: List[str] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Eye-in-hand calibration using ArUco markers and OpenCV"
    )
    parser.add_argument(
        "--data-dir",
        default="data/",
        help="Directory containing input data (images/, poses.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="output/",
        help="Directory for output files",
    )
    parser.add_argument(
        "--camera-params",
        default="data/sample_camera_params.yaml",
        help="Path to camera parameters YAML file",
    )
    return parser.parse_args(args)


def main(args: List[str] = None) -> int:
    """Run the calibration pipeline.

    Args:
        args: Command line arguments (defaults to sys.argv if None)

    Returns:
        Exit code (0 for success, 1 for error)
    """
    parsed_args = parse_args(args)

    data_dir = Path(parsed_args.data_dir)
    output_dir = Path(parsed_args.output_dir)
    camera_params_path = parsed_args.camera_params

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        print("=" * 60)
        print("Eye-in-Hand Calibration Pipeline")
        print("=" * 60)

        print("\n[1/7] Loading camera parameters...")
        camera_matrix, dist_coeffs = load_camera_params(camera_params_path)
        print(f"  Camera matrix shape: {camera_matrix.shape}")
        print(f"  Distortion coeffs: {dist_coeffs}")

        print("\n[2/7] Loading robot poses...")
        poses_file = data_dir / "sample_poses.csv"
        poses = load_poses(str(poses_file))
        print(f"  Loaded {len(poses)} poses")

        print("\n[3/7] Processing images and detecting markers...")
        images_dir = data_dir / "images"
        vis_dir = output_dir / "visualization"
        vis_dir.mkdir(parents=True, exist_ok=True)

        marker_size = 0.1  # 100mm in meters
        detector = ArucoDetector()

        R_target2cam_list = []
        t_target2cam_list = []
        successful_indices = []
        rep_errors = []  # Reprojection errors for visualization

        for i, pose in enumerate(poses, start=1):
            image_path = images_dir / f"{i:03d}.png"

            if not image_path.exists():
                print(f"  [{i:03d}] WARNING: Image not found: {image_path}")
                continue

            try:
                image = load_image(str(image_path))
                corners, ids = detector.detect_marker(image, camera_matrix, dist_coeffs)

                if corners is None or ids is None:
                    print(f"  [{i:03d}] WARNING: No marker detected")
                    continue

                rvec, tvec = estimate_marker_pose(
                    corners[0], camera_matrix, dist_coeffs, marker_size
                )

                # Visualize detected markers and coordinate axes
                vis_image = draw_detected_marker(image.copy(), corners, ids)
                vis_image = draw_coordinate_axes(
                    vis_image, rvec, tvec, camera_matrix, dist_coeffs, axis_length=0.05
                )
                save_visualization(vis_image, str(vis_dir / f"{i:03d}_detection.png"))

                # Calculate reprojection error for visualization
                half_size = marker_size / 2.0
                obj_points = np.array([
                    [-half_size, half_size, 0],
                    [half_size, half_size, 0],
                    [half_size, -half_size, 0],
                    [-half_size, -half_size, 0],
                ], dtype=np.float32)
                projected_corners, _ = cv2.projectPoints(
                    obj_points.reshape(-1, 1, 3), rvec, tvec, camera_matrix, dist_coeffs
                )
                error = np.sqrt(np.sum((corners[0] - projected_corners) ** 2)) / 4
                rep_errors.append(error)

                R_target2cam, _ = cv2.Rodrigues(rvec)
                t_target2cam = tvec.flatten()

                R_target2cam_list.append(R_target2cam)
                t_target2cam_list.append(t_target2cam)
                successful_indices.append(i)

                print(f"  [{i:03d}] Marker detected and pose estimated")

            except Exception as e:
                print(f"  [{i:03d}] WARNING: Failed to process image: {e}")
                continue

        print(f"  Successfully processed {len(successful_indices)}/{len(poses)} poses")

        if len(successful_indices) < 3:
            print("\nERROR: At least 3 successful detections required for calibration")
            return 1

        print("\n[4/7] Transforming robot poses...")
        R_gripper2base, t_gripper2base = transform_robot_poses(
            [poses[i - 1] for i in successful_indices]
        )
        print(f"  Transformed {len(R_gripper2base)} poses to gripper2base frame")

        print("\n[5/7] Running hand-eye calibration...")
        calibrator = HandEyeCalibrator()
        R_cam2gripper, t_cam2gripper = calibrator.calibrate(
            R_gripper2base,
            [t.reshape(3, 1) for t in t_gripper2base],
            R_target2cam_list,
            [t.reshape(3, 1) for t in t_target2cam_list],
        )
        print("  Calibration completed successfully")

        print("\n[6/7] Analyzing calibration quality...")
        error_metrics = analyze_calibration_quality(
            R_cam2gripper,
            t_cam2gripper.flatten(),
            R_gripper2base,
            [t.reshape(3, 1) for t in t_gripper2base],
            R_target2cam_list,
            t_target2cam_list,
        )
        print(f"  RMS Error: {error_metrics['rms_error']:.4f} m ({error_metrics['rms_error'] * 1000:.2f} mm)")
        print(f"  Max Error: {error_metrics['max_error']:.4f} m ({error_metrics['max_error'] * 1000:.2f} mm)")

        print("\n[7/7] Exporting results and visualizations...")
        output_path = output_dir / "hand_eye_result.yaml"
        export_calibration_result(
            str(output_path),
            R_cam2gripper,
            t_cam2gripper,
            error_metrics,
        )
        print(f"  Results saved to: {output_path}")

        # Create error plot
        error_plot_path = output_dir / "visualization" / "error_plot.png"
        create_error_plot(rep_errors, str(error_plot_path))
        print(f"  Error plot saved to: {error_plot_path}")

        # Compute marker position in base frame for each frame
        # The marker is fixed in world space, so its position in base frame should be constant
        print("\n[8/8] Computing marker position in base frame...")
        target_points_in_base = []

        for idx in range(len(successful_indices)):
            # Compute cam2base = gripper2base @ cam2gripper
            # cam2gripper is the calibration result
            R_cam2base = R_gripper2base[idx] @ R_cam2gripper
            t_cam2base = R_gripper2base[idx] @ t_cam2gripper + t_gripper2base[idx].reshape(3, 1)

            # Transform target origin from camera frame to base frame
            # target2base = cam2base @ target2cam
            t_target_in_base = R_cam2base @ t_target2cam_list[idx].reshape(3, 1) + t_cam2base
            target_points_in_base.append(t_target_in_base.copy())

        # Compute average marker position in base frame
        target_points_array = np.array([p.flatten() for p in target_points_in_base])
        target_point_in_base_avg = np.mean(target_points_array, axis=0).reshape(3, 1)
        print(f"  Average marker position in base frame: {target_point_in_base_avg.flatten()}")

        # Visualize: project the average marker position back to each image
        print("\n[9/9] Visualizing marker position projected to images...")
        marker_vis_dir = output_dir / "visualization" / "marker_projection"
        marker_vis_dir.mkdir(parents=True, exist_ok=True)

        for idx, frame_idx in enumerate(successful_indices):
            image_path = images_dir / f"{frame_idx:03d}.png"
            if not image_path.exists():
                continue

            image = load_image(str(image_path))

            # Compute cam2base for this frame
            # Ensure t_gripper2base[idx] is (3, 1) shape
            t_gb = t_gripper2base[idx].reshape(3, 1)
            R_cam2base = R_gripper2base[idx] @ R_cam2gripper
            t_cam2base = R_gripper2base[idx] @ t_cam2gripper + t_gb

            # Invert to get base2cam
            R_base2cam = R_cam2base.T
            t_base2cam = -R_base2cam @ t_cam2base

            # Compute detected marker center in image
            # (we need to reload corners or pass them, for simplicity compute from t_target2cam)
            # The marker center in camera frame is t_target2cam
            projected_center, _ = cv2.projectPoints(
                t_target2cam_list[idx].reshape(1, 1, 3).astype(np.float64),
                np.zeros((3, 1)),
                np.zeros((3, 1)),
                camera_matrix,
                dist_coeffs
            )
            detected_center = projected_center[0, 0]

            # Create visualization
            vis_output_path = str(marker_vis_dir / f"{frame_idx:03d}_marker_proj.png")
            save_marker_in_base_visualization(
                image,
                R_base2cam,
                t_base2cam.flatten(),
                R_target2cam_list[idx],
                t_target2cam_list[idx].reshape(3, 1),
                target_point_in_base_avg,
                detected_center,
                camera_matrix,
                dist_coeffs,
                vis_output_path,
                marker_size,
            )

        print(f"  Marker projection images saved to: {marker_vis_dir}")

        print("\n" + "=" * 60)
        print("Calibration Complete!")
        print("=" * 60)
        print(f"\nOutput file: {output_path}")
        print(f"RMS Error: {error_metrics['rms_error'] * 1000:.2f} mm")
        print(f"Max Error: {error_metrics['max_error'] * 1000:.2f} mm")

        if error_metrics['rms_error'] * 1000 < 2.0:
            print("\nStatus: PASSED (RMS < 2mm threshold)")
        else:
            print("\nStatus: WARNING (RMS >= 2mm threshold)")

        return 0

    except FileNotFoundError as e:
        print(f"\nERROR: File not found - {e}")
        return 1
    except ValueError as e:
        print(f"\nERROR: Invalid data - {e}")
        return 1
    except Exception as e:
        print(f"\nERROR: Unexpected error - {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
