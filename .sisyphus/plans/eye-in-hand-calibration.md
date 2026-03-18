# Eye-in-Hand Calibration Program

## TL;DR

> **Quick Summary**: 开发机械臂眼在手上外参标定程序，使用OpenCV的PARK方法和ArUco标定板，实现从图像和机器人姿态数据到相机-法兰变换矩阵的完整标定流程。
> 
> **Deliverables**:
> - ArUco检测模块 (src/aruco_detector.py)
> - 姿态转换模块 (src/pose_converter.py)
> - 眼在手上标定模块 (src/hand_eye_calibrator.py)
> - 可视化模块 (src/visualization.py)
> - CLI主程序 (main.py)
> - 完整单元测试套件 (tests/)
> - 标定结果输出 (output/hand_eye_result.yaml)

> **Estimated Effort**: Medium
> **Parallel Execution**: YES - 4 waves
> **Critical Path**: Setup → Data Loading → ArUco Detection → Calibration → Visualization

---

## Context

### Original Request
开发机械臂（眼在手上）外参标定程序，使用ArUco 5x5 (ID=0, 100mm)标定板，通过2D相机PNG图片和机器人姿态数据计算相机到法兰末端的变换矩阵。

### Interview Summary
**Key Discussions**:
- **语言/依赖**: Python + OpenCV
- **标定板**: ArUco DICT_5X5_100, ID=0, 尺寸100mm
- **数据来源**: CSV文件(无表头) + 序号命名PNG图片
- **相机内参**: 已有YAML文件(OpenCV格式)
- **坐标系**: CSV数据为Tool→Base，需转换
- **单位**: mm + degree
- **可视化**: 完整可视化(ArUco检测、坐标轴、结果)
- **输出**: YAML文件 + 误差分析
- **测试**: TDD开发模式
- **误差阈值**: RMS < 2mm
- **失败处理**: 跳过失败数据组

**Research Findings**:
- **ArUco检测**: 使用 `cv2.aruco.ArucoDetector` + `cv2.solvePnP`
- **标定方法**: `cv.CALIB_HAND_EYE_PARK` 最可靠
- **欧拉角转换**: `scipy.spatial.transform.Rotation` (X-Y-Z extrinsic)

### Metis Review
**Identified Gaps** (addressed):
- **坐标系约定**: 确认为Tool→Base，需要取逆转换为gripper2base
- **误差阈值**: 确定RMS < 2mm为可接受
- **CSV格式**: 无表头，纯数据
- **失败处理**: 跳过继续策略
- **边界情况**: 需要处理检测失败、数据不足等情况

---

## Work Objectives

### Core Objective
实现完整的眼在手上标定流程：读取数据 → ArUco检测 → 姿态估计 → 标定计算 → 误差分析 → 结果输出

### Concrete Deliverables
- `src/aruco_detector.py` - ArUco检测和姿态估计
- `src/pose_converter.py` - 欧拉角与旋转矩阵转换
- `src/data_loader.py` - CSV/YAML数据加载
- `src/hand_eye_calibrator.py` - 眼在手上标定核心
- `src/error_analyzer.py` - 误差分析模块
- `src/visualization.py` - 可视化模块
- `main.py` - CLI主程序
- `tests/` - 完整测试套件
- `output/hand_eye_result.yaml` - 标定结果

### Definition of Done
- [ ] 所有单元测试通过 (`pytest tests/ -v`)
- [ ] 标定结果RMS误差 < 2mm
- [ ] 输出YAML文件包含变换矩阵和误差指标
- [ ] 可视化图片保存到output目录

### Must Have
- ArUco检测功能 (ID=0, 100mm)
- 眼在手上标定计算 (PARK方法)
- 误差分析 (RMS, 最大误差)
- 可视化 (检测结果, 坐标轴)
- YAML输出
- 单元测试 (TDD)

### Must NOT Have (Guardrails)
- 不处理3D点云数据
- 不实现实时标定
- 不支持多标定板/多相机
- 不创建GUI界面
- 不做相机内参标定
- 不支持其他标定方法 (只PARK)

---

## Verification Strategy (MANDATORY)

> **ZERO HUMAN INTERVENTION** — ALL verification is agent-executed.

### Test Decision
- **Infrastructure exists**: NO (新项目)
- **Automated tests**: TDD (测试驱动开发)
- **Framework**: pytest
- **TDD Workflow**: RED (failing test) → GREEN (minimal impl) → REFACTOR

### QA Policy
Every task includes agent-executed QA scenarios.
Evidence saved to `.sisyphus/evidence/task-{N}-{scenario-slug}.{ext}`.

- **Library/Module**: Use Bash (pytest, python REPL) — Run tests, import modules, verify outputs
- **CLI**: Use Bash — Run main.py, check exit codes, validate output files
- **Visualization**: Use Bash — Verify output images exist, check file sizes

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Start Immediately — foundation + scaffolding):
├── Task 1: Project structure + pyproject.toml [quick]
├── Task 2: Test framework setup (pytest + fixtures) [quick]
├── Task 3: Sample test data creation [quick]
└── Task 4: Data loader module + tests [quick]

Wave 2 (After Wave 1 — core detection modules):
├── Task 5: Euler angle converter + tests [quick]
├── Task 6: Rotation matrix utilities + tests [quick]
├── Task 7: ArUco detector module + tests [deep]
└── Task 8: Pose estimator (solvePnP wrapper) + tests [quick]

Wave 3 (After Wave 2 — calibration core):
├── Task 9: Robot pose transformer (Tool→Base inversion) + tests [quick]
├── Task 10: Hand-eye calibrator core + tests [deep]
├── Task 11: Error analyzer module + tests [quick]
└── Task 12: Result exporter (YAML output) + tests [quick]

Wave 4 (After Wave 3 — visualization + integration):
├── Task 13: Visualization module + tests [visual-engineering]
├── Task 14: Main CLI program [quick]
├── Task 15: Integration test with sample data [deep]
└── Task 16: Documentation (README + usage) [writing]

Wave FINAL (After ALL tasks — verification):
├── Task F1: Plan compliance audit (oracle)
├── Task F2: Code quality review (unspecified-high)
├── Task F3: Real end-to-end QA (unspecified-high)
└── Task F4: Scope fidelity check (deep)
```

### Dependency Matrix

| Task | Depends On | Blocks |
|------|------------|--------|
| 1 | — | 2,3,4,5,6,7,8 |
| 2 | 1 | 3,7,10,15 |
| 3 | 1,2 | 7,15 |
| 4 | 1,2 | 9,10 |
| 5 | 1 | 6,9 |
| 6 | 5 | 9,10 |
| 7 | 1,2,3 | 8,10 |
| 8 | 7 | 10 |
| 9 | 4,5,6 | 10 |
| 10 | 4,6,7,8,9 | 11,12,15 |
| 11 | 10 | 12,15 |
| 12 | 10,11 | 14,15 |
| 13 | 7,10 | 14 |
| 14 | 10,11,12,13 | 15 |
| 15 | 1-14 | F1-F4 |

### Agent Dispatch Summary

- **Wave 1 (4 tasks)**: T1-T3 → `quick`, T4 → `quick`
- **Wave 2 (4 tasks)**: T5-T6 → `quick`, T7 → `deep`, T8 → `quick`
- **Wave 3 (4 tasks)**: T9 → `quick`, T10 → `deep`, T11-T12 → `quick`
- **Wave 4 (4 tasks)**: T13 → `visual-engineering`, T14 → `quick`, T15 → `deep`, T16 → `writing`
- **Final (4 tasks)**: F1 → `oracle`, F2 → `unspecified-high`, F3 → `unspecified-high`, F4 → `deep`

---

## TODOs

- [x] 1. Project Structure + pyproject.toml

  **What to do**:
  - Create project directory structure: src/, tests/, data/, output/
  - Create pyproject.toml with dependencies: opencv-python, numpy, scipy, pyyaml, pytest, ruff, mypy
  - Create requirements.txt for easy installation
  - Create src/__init__.py

  **Must NOT do**:
  - Add unnecessary dependencies
  - Create complex configuration

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Simple file creation and configuration
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (blocks all other tasks)
  - **Parallel Group**: Wave 1
  - **Blocks**: 2, 3, 4, 5, 6, 7, 8
  - **Blocked By**: None

  **References**:
  - Python packaging: `pyproject.toml` standard format

  **Acceptance Criteria**:
  - [ ] Directory structure created
  - [ ] pyproject.toml valid TOML with all dependencies
  - [ ] `pip install -e .` succeeds

  **QA Scenarios**:
  ```
  Scenario: Verify project structure
    Tool: Bash
    Steps:
      1. ls -la src/ tests/ data/ output/
      2. cat pyproject.toml | grep -E "opencv|numpy|scipy|pytest"
      3. pip install -e . && echo "Install OK"
    Expected Result: All directories exist, dependencies listed, install succeeds
    Evidence: .sisyphus/evidence/task-01-structure.txt
  ```

  **Commit**: YES
  - Message: `setup: initial project structure and dependencies`
  - Files: All new files

- [x] 2. Test Framework Setup (pytest + fixtures)

  **What to do**:
  - Create tests/conftest.py with pytest fixtures
  - Create pytest.ini configuration
  - Add sample fixture for test data paths
  - Create tests/__init__.py

  **Must NOT do**:
  - Create complex fixture logic (keep simple)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Standard pytest setup
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Task 3)
  - **Parallel Group**: Wave 1
  - **Blocks**: 3, 7, 10, 15
  - **Blocked By**: 1

  **References**:
  - pytest documentation: fixtures and configuration

  **Acceptance Criteria**:
  - [ ] pytest.ini created
  - [ ] conftest.py with basic fixtures
  - [ ] `pytest --collect-only` succeeds

  **QA Scenarios**:
  ```
  Scenario: Verify pytest setup
    Tool: Bash
    Steps:
      1. pytest --collect-only
      2. pytest --version
    Expected Result: No errors, pytest version shown
    Evidence: .sisyphus/evidence/task-02-pytest.txt
  ```

  **Commit**: YES
  - Message: `test: setup pytest framework and fixtures`
  - Files: tests/conftest.py, pytest.ini

- [x] 3. Sample Test Data Creation

  **What to do**:
  - Create data/images/ directory
  - Create sample_poses.csv with 3 test rows (synthetic data for testing)
  - Create sample_camera_params.yaml with dummy intrinsics
  - Create tests/fixtures/ directory for unit test data

  **Must NOT do**:
  - Use real proprietary data
  - Create too many samples (just 3 for testing)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Simple data file creation
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Task 2)
  - **Parallel Group**: Wave 1
  - **Blocks**: 7, 15
  - **Blocked By**: 1

  **References**:
  - CSV format: x,y,z,rx,ry,rz (mm, degrees), no header
  - YAML format: OpenCV camera_matrix and distortion_coefficients

  **Acceptance Criteria**:
  - [ ] data/sample_poses.csv with 3 rows
  - [ ] data/sample_camera_params.yaml valid
  - [ ] tests/fixtures/ exists

  **QA Scenarios**:
  ```
  Scenario: Verify test data
    Tool: Bash
    Steps:
      1. wc -l data/sample_poses.csv (expect 3 lines)
      2. python -c "import yaml; yaml.safe_load(open('data/sample_camera_params.yaml'))"
    Expected Result: CSV has 3 lines, YAML parses successfully
    Evidence: .sisyphus/evidence/task-03-data.txt
  ```

  **Commit**: YES
  - Message: `test: add sample test data for development`

- [x] 4. Data Loader Module + Tests

  **What to do**:
  - Create src/data_loader.py with functions:
    - load_poses(csv_path) -> List[Pose]
    - load_camera_params(yaml_path) -> Tuple[camera_matrix, dist_coeffs]
    - load_image(image_path) -> np.ndarray
  - Create tests/test_data_loader.py with TDD tests
  - Handle file not found errors gracefully

  **Must NOT do**:
  - Add unnecessary validation (keep focused on loading)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Straightforward file I/O
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 2, 3)
  - **Parallel Group**: Wave 1
  - **Blocks**: 9, 10
  - **Blocked By**: 1

  **References**:
  - OpenCV YAML format: cv2.FileStorage
  - CSV parsing: Python csv module

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] load_poses returns list of (x,y,z,rx,ry,rz) tuples
  - [ ] load_camera_params returns (3x3 matrix, 1x5 coeffs)
  - [ ] pytest tests/test_data_loader.py passes

  **QA Scenarios**:
  ```
  Scenario: Verify data loader functions
    Tool: Bash
    Steps:
      1. pytest tests/test_data_loader.py -v
      2. python -c "from src.data_loader import load_poses; print(len(load_poses('data/sample_poses.csv')))"
    Expected Result: All tests pass, returns 3 poses
    Evidence: .sisyphus/evidence/task-04-loader.txt
  ```

  **Commit**: YES
  - Message: `feat(loader): add data loading utilities with tests`

- [x] 5. Euler Angle Converter + Tests

  **What to do**:
  - Create src/pose_converter.py with functions:
    - euler_to_rotation_matrix(rx, ry, rz, degrees=True) -> np.ndarray (3x3)
    - rotation_matrix_to_euler(R, degrees=True) -> Tuple[rx, ry, rz]
  - Use scipy.spatial.transform.Rotation for implementation
  - Create tests/test_pose_converter.py with TDD tests
  - Test XYZ extrinsic rotation order

  **Must NOT do**:
  - Implement custom rotation math (use scipy)
  - Support other rotation orders

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Simple wrapper around scipy
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 6, 7, 8)
  - **Parallel Group**: Wave 2
  - **Blocks**: 6, 9
  - **Blocked By**: 1

  **References**:
  - scipy docs: `scipy.spatial.transform.Rotation.from_euler("xyz", ...)`
  - Research finding: X-Y-Z extrinsic (fixed-axis) rotation

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] euler_to_rotation_matrix returns valid 3x3 orthogonal matrix
  - [ ] Round-trip conversion: euler → matrix → euler matches input
  - [ ] pytest tests/test_pose_converter.py passes

  **QA Scenarios**:
  ```
  Scenario: Verify euler conversion
    Tool: Bash
    Steps:
      1. pytest tests/test_pose_converter.py -v
      2. python -c "from src.pose_converter import euler_to_rotation_matrix; import numpy as np; R = euler_to_rotation_matrix(30, 45, 60); print(R.shape, np.allclose(R.T @ R, np.eye(3)))"
    Expected Result: Tests pass, shape (3,3), True (orthogonal)
    Evidence: .sisyphus/evidence/task-05-euler.txt
  ```

  **Commit**: YES
  - Message: `feat(converter): add euler angle to rotation matrix conversion`

- [x] 6. Rotation Matrix Utilities + Tests

  **What to do**:
  - Add to src/pose_converter.py:
    - rotation_matrix_to_rodrigues(R) -> rvec (for OpenCV)
    - rodrigues_to_rotation_matrix(rvec) -> R
    - invert_transformation(R, t) -> (R_inv, t_inv)
  - Create tests for these utilities
  - Test transformation inversion

  **Must NOT do**:
  - Implement complex matrix operations manually

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Simple utility functions
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 5, 7, 8)
  - **Parallel Group**: Wave 2
  - **Blocks**: 9, 10
  - **Blocked By**: 1, 5

  **References**:
  - OpenCV: cv2.Rodrigues()
  - Transformation inversion: R_inv = R.T, t_inv = -R.T @ t

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] Rodrigues conversion works both ways
  - [ ] invert_transformation correctly inverts (R, t)
  - [ ] pytest tests pass

  **QA Scenarios**:
  ```
  Scenario: Verify rotation utilities
    Tool: Bash
    Steps:
      1. pytest tests/test_pose_converter.py -v -k "rodrigues or invert"
      2. python -c "from src.pose_converter import invert_transformation; import numpy as np; R = np.eye(3); t = np.array([1,2,3]); R_inv, t_inv = invert_transformation(R, t); print(t_inv)"
    Expected Result: Tests pass, t_inv = [-1, -2, -3]
    Evidence: .sisyphus/evidence/task-06-rotation.txt
  ```

  **Commit**: YES
  - Message: `feat(converter): add rotation matrix utilities and inversion`

- [x] 7. ArUco Detector Module + Tests

  **What to do**:
  - Create src/aruco_detector.py with:
    - ArucoDetector class
    - detect_marker(image, camera_matrix, dist_coeffs, marker_size=0.1) -> (corners, ids)
    - Uses cv2.aruco.DICT_5X5_100, marker ID=0
  - Create tests/test_aruco_detector.py with TDD tests
  - Handle case when marker not detected

  **Must NOT do**:
  - Support multiple markers
  - Support other dictionaries

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Core detection logic, needs careful implementation
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 5, 6, 8)
  - **Parallel Group**: Wave 2
  - **Blocks**: 8, 10
  - **Blocked By**: 1, 2, 3

  **References**:
  - Research: cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
  - Research: cv2.aruco.ArucoDetector(dictionary, parameters)
  - Research: detector.detectMarkers(image)

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] DICT_5X5_100 dictionary used
  - [ ] detect_marker returns corners and ids
  - [ ] Returns None/empty when marker not found
  - [ ] pytest tests pass

  **QA Scenarios**:
  ```
  Scenario: Verify ArUco detector
    Tool: Bash
    Steps:
      1. pytest tests/test_aruco_detector.py -v
      2. python -c "from src.aruco_detector import ArucoDetector; print('Import OK')"
    Expected Result: Tests pass, import succeeds
    Evidence: .sisyphus/evidence/task-07-aruco.txt
  ```

  **Commit**: YES
  - Message: `feat(detector): add ArUco marker detection module`

- [x] 8. Pose Estimator (solvePnP wrapper) + Tests

  **What to do**:
  - Add to src/aruco_detector.py:
    - estimate_marker_pose(corners, camera_matrix, dist_coeffs, marker_size) -> (rvec, tvec)
    - Uses cv2.solvePnP() with object points for square marker
  - Create tests for pose estimation
  - Return rotation and translation vectors

  **Must NOT do**:
  - Implement custom PnP algorithm
  - Support non-square markers

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Simple wrapper around cv2.solvePnP
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 5, 6, 7)
  - **Parallel Group**: Wave 2
  - **Blocks**: 10
  - **Blocked By**: 7

  **References**:
  - Research: cv2.solvePnP(objPoints, corners, camMatrix, distCoeffs, rvec, tvec)
  - Object points: [[-s/2, s/2, 0], [s/2, s/2, 0], [s/2, -s/2, 0], [-s/2, -s/2, 0]]

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] estimate_marker_pose returns rvec (3x1) and tvec (3x1)
  - [ ] Marker size used correctly (0.1m for 100mm)
  - [ ] pytest tests pass

  **QA Scenarios**:
  ```
  Scenario: Verify pose estimation
    Tool: Bash
    Steps:
      1. pytest tests/test_aruco_detector.py -v -k "pose"
    Expected Result: All pose tests pass
    Evidence: .sisyphus/evidence/task-08-pose.txt
  ```

  **Commit**: YES
  - Message: `feat(detector): add marker pose estimation with solvePnP`

- [x] 9. Robot Pose Transformer (Tool→Base inversion) + Tests

  **What to do**:
  - Create src/pose_transformer.py:
    - transform_robot_poses(poses: List[Pose]) -> Tuple[List[R], List[t]]
    - Convert (x,y,z,rx,ry,rz) Tool→Base to R_gripper2base, t_gripper2base
    - Uses euler_to_rotation_matrix and invert_transformation
  - Create tests/test_pose_transformer.py
  - Handle the coordinate system transformation correctly

  **Must NOT do**:
  - Assume different coordinate conventions

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Mathematical transformation, straightforward
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 10, 11, 12)
  - **Parallel Group**: Wave 3
  - **Blocks**: 10
  - **Blocked By**: 4, 5, 6

  **References**:
  - User confirmed: CSV data is Tool→Base
  - calibrateHandEye needs: gripper2base (Base→Tool)
  - Formula: gripper2base = invert(tool2base)

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] Convert pose tuple to (R, t) correctly
  - [ ] Invert transformation from Tool→Base to Base→Tool
  - [ ] pytest tests pass

  **QA Scenarios**:
  ```
  Scenario: Verify pose transformation
    Tool: Bash
    Steps:
      1. pytest tests/test_pose_transformer.py -v
      2. python -c "from src.pose_transformer import transform_robot_poses; print('Import OK')"
    Expected Result: Tests pass, import succeeds
    Evidence: .sisyphus/evidence/task-09-transform.txt
  ```

  **Commit**: YES
  - Message: `feat(transformer): add robot pose transformation utilities`

- [x] 10. Hand-Eye Calibrator Core + Tests

  **What to do**:
  - Create src/hand_eye_calibrator.py:
    - HandEyeCalibrator class
    - calibrate(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam) -> (R_cam2gripper, t_cam2gripper)
    - Uses cv2.calibrateHandEye with CALIB_HAND_EYE_PARK
  - Create tests/test_hand_eye_calibrator.py
  - Test with synthetic data (known transformation)

  **Must NOT do**:
  - Support other calibration methods
  - Skip validation of input data

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Core algorithm, requires careful implementation
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on many tasks)
  - **Parallel Group**: Wave 3 (sequential within wave)
  - **Blocks**: 11, 12, 15
  - **Blocked By**: 4, 6, 7, 8, 9

  **References**:
  - Research: cv2.calibrateHandEye(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam, method=cv.CALIB_HAND_EYE_PARK)
  - Research: PARK method is most reliable

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] calibrate returns valid (R, t) transformation
  - [ ] R is 3x3 orthogonal matrix
  - [ ] t is 3x1 vector
  - [ ] pytest tests pass

  **QA Scenarios**:
  ```
  Scenario: Verify hand-eye calibration
    Tool: Bash
    Steps:
      1. pytest tests/test_hand_eye_calibrator.py -v
      2. python -c "from src.hand_eye_calibrator import HandEyeCalibrator; print('Import OK')"
    Expected Result: Tests pass, import succeeds
    Evidence: .sisyphus/evidence/task-10-calibrator.txt
  ```

  **Commit**: YES
  - Message: `feat(calibrator): add hand-eye calibration core with PARK method`

- [x] 11. Error Analyzer Module + Tests

  **What to do**:
  - Create src/error_analyzer.py:
    - calculate_rms_error(predictions, ground_truth) -> float
    - calculate_max_error(predictions, ground_truth) -> float
    - analyze_calibration_quality(R_cam2gripper, t_cam2gripper, poses, marker_poses) -> dict
  - Create tests/test_error_analyzer.py
  - Compute per-pose error and overall statistics

  **Must NOT do**:
  - Over-complicate metrics (keep RMS and max)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Statistical calculations
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 9, 12)
  - **Parallel Group**: Wave 3
  - **Blocks**: 12, 15
  - **Blocked By**: 10

  **References**:
  - RMS error: sqrt(mean((pred - gt)^2))
  - User requirement: RMS < 2mm acceptable

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] RMS error calculation correct
  - [ ] Max error calculation correct
  - [ ] Returns dict with all metrics
  - [ ] pytest tests pass

  **QA Scenarios**:
  ```
  Scenario: Verify error analysis
    Tool: Bash
    Steps:
      1. pytest tests/test_error_analyzer.py -v
      2. python -c "from src.error_analyzer import calculate_rms_error; import numpy as np; print(calculate_rms_error(np.array([1,2,3]), np.array([1.1,2.1,3.1])))"
    Expected Result: Tests pass, prints ~0.1
    Evidence: .sisyphus/evidence/task-11-error.txt
  ```

  **Commit**: YES
  - Message: `feat(analyzer): add calibration error analysis module`

- [x] 12. Result Exporter (YAML output) + Tests

  **What to do**:
  - Create src/result_exporter.py:
    - export_calibration_result(output_path, R_cam2gripper, t_cam2gripper, error_metrics)
    - Save to YAML format with rotation matrix, translation, euler angles, error metrics
  - Create tests/test_result_exporter.py
  - Include all relevant data in output

  **Must NOT do**:
  - Create binary formats
  - Omit error metrics from output

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: File output formatting
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 9, 11)
  - **Parallel Group**: Wave 3
  - **Blocks**: 14, 15
  - **Blocked By**: 10, 11

  **References**:
  - YAML format: Use PyYAML safe_dump
  - Include: transformation matrix, R, t, euler angles, RMS, max error

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] YAML file created successfully
  - [ ] Contains R_cam2gripper, t_cam2gripper
  - [ ] Contains euler angles (human-readable)
  - [ ] Contains error metrics
  - [ ] pytest tests pass

  **QA Scenarios**:
  ```
  Scenario: Verify result export
    Tool: Bash
    Steps:
      1. pytest tests/test_result_exporter.py -v
      2. python -c "from src.result_exporter import export_calibration_result; import numpy as np; export_calibration_result('test.yaml', np.eye(3), np.zeros((3,1)), {'rms': 1.5}); print('OK')"
    Expected Result: Tests pass, YAML file created
    Evidence: .sisyphus/evidence/task-12-export.txt
  ```

  **Commit**: YES
  - Message: `feat(exporter): add calibration result YAML export`

- [x] 13. Visualization Module + Tests

  **What to do**:
  - Create src/visualization.py:
    - draw_detected_marker(image, corners, ids) -> image_with_overlay
    - draw_coordinate_axes(image, rvec, tvec, camera_matrix, dist_coeffs, axis_length=0.05) -> image_with_axes
    - save_visualization(image, output_path)
    - create_error_plot(errors, output_path) - bar chart of per-pose errors
  - Create tests/test_visualization.py
  - Use OpenCV drawing functions

  **Must NOT do**:
  - Create interactive visualizations
  - Require GUI at runtime

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Image visualization and plotting
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 14, 15, 16)
  - **Parallel Group**: Wave 4
  - **Blocks**: 14
  - **Blocked By**: 7, 10

  **References**:
  - cv2.aruco.drawDetectedMarkers()
  - cv2.drawFrameAxes() for coordinate axes
  - matplotlib for error plots

  **Acceptance Criteria**:
  - [ ] TDD: Write failing tests first
  - [ ] draw_detected_marker overlays marker outline
  - [ ] draw_coordinate_axes shows X,Y,Z axes
  - [ ] create_error_plot generates PNG
  - [ ] pytest tests pass

  **QA Scenarios**:
  ```
  Scenario: Verify visualization
    Tool: Bash
    Steps:
      1. pytest tests/test_visualization.py -v
      2. python -c "from src.visualization import draw_detected_marker; print('Import OK')"
    Expected Result: Tests pass, import succeeds
    Evidence: .sisyphus/evidence/task-13-viz.txt
  ```

  **Commit**: YES
  - Message: `feat(viz): add detection and error visualization module`

- [x] 14. Main CLI Program

  **What to do**:
  - Create main.py:
    - CLI argument parsing (argparse)
    - Arguments: --data-dir, --output-dir, --camera-params
    - Main pipeline: load data → detect markers → calibrate → analyze errors → export results
    - Progress logging
    - Skip failed detections
  - Create tests/test_main.py (integration test helper)
  - Handle all error cases

  **Must NOT do**:
  - Create complex CLI framework
  - Require configuration files

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Integration and CLI
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 13, 15, 16)
  - **Parallel Group**: Wave 4
  - **Blocks**: 15
  - **Blocked By**: 10, 11, 12, 13

  **References**:
  - argparse: standard library
  - Pipeline: data_loader → aruco_detector → pose_transformer → calibrator → error_analyzer → result_exporter

  **Acceptance Criteria**:
  - [ ] CLI accepts --data-dir, --output-dir, --camera-params
  - [ ] Progress messages printed
  - [ ] Handles missing files gracefully
  - [ ] Output YAML generated
  - [ ] python main.py --help works

  **QA Scenarios**:
  ```
  Scenario: Verify CLI
    Tool: Bash
    Steps:
      1. python main.py --help
      2. python main.py --data-dir data/ --output-dir output/ --camera-params data/sample_camera_params.yaml
      3. ls output/hand_eye_result.yaml
    Expected Result: Help shown, pipeline runs, output created
    Evidence: .sisyphus/evidence/task-14-cli.txt
  ```

  **Commit**: YES
  - Message: `feat(cli): add main program with command-line interface`

- [x] 15. Integration Test with Sample Data

  **What to do**:
  - Create tests/test_integration.py:
    - End-to-end test with sample data
    - Verify complete pipeline runs without errors
    - Check output file exists and has valid content
    - Validate error metrics are computed
  - Use sample data from data/ directory
  - Test skip-on-failure behavior

  **Must NOT do**:
  - Use real proprietary data
  - Require external dependencies

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Full system validation
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 13, 14, 16)
  - **Parallel Group**: Wave 4
  - **Blocks**: F1-F4
  - **Blocked By**: 1-14

  **References**:
  - Sample data: data/sample_poses.csv, data/sample_camera_params.yaml
  - Expected output: output/hand_eye_result.yaml

  **Acceptance Criteria**:
  - [ ] Integration test runs full pipeline
  - [ ] Output YAML created and valid
  - [ ] Error metrics present in output
  - [ ] pytest tests/test_integration.py passes

  **QA Scenarios**:
  ```
  Scenario: Run integration test
    Tool: Bash
    Steps:
      1. pytest tests/test_integration.py -v
    Expected Result: All tests pass
    Evidence: .sisyphus/evidence/task-15-integration.txt
  ```

  **Commit**: YES
  - Message: `test: add integration test for complete pipeline`

- [x] 16. Documentation (README + usage)

  **What to do**:
  - Create README.md with:
    - Project description
    - Installation instructions
    - Usage examples with CLI commands
    - Input data format specification
    - Output format description
  - Add usage example with sample command
  - Document error thresholds and interpretation

  **Must NOT do**:
  - Create extensive API documentation
  - Add unnecessary sections

  **Recommended Agent Profile**:
  - **Category**: `writing`
    - Reason: Documentation writing
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 13, 14, 15)
  - **Parallel Group**: Wave 4
  - **Blocks**: None
  - **Blocked By**: None (can start anytime after Wave 1)

  **References**:
  - Input format: CSV (x,y,z,rx,ry,rz mm+deg, no header), PNG images (001.png, 002.png...)
  - Output format: YAML with R_cam2gripper, t_cam2gripper, error metrics

  **Acceptance Criteria**:
  - [ ] README.md exists
  - [ ] Installation instructions clear
  - [ ] Usage example provided
  - [ ] Input/output formats documented

  **QA Scenarios**:
  ```
  Scenario: Verify documentation
    Tool: Bash
    Steps:
      1. cat README.md | grep -E "Installation|Usage|Input|Output"
    Expected Result: All sections present
    Evidence: .sisyphus/evidence/task-16-docs.txt
  ```

  **Commit**: YES
  - Message: `docs: add README with installation and usage instructions`

---

## Final Verification Wave (MANDATORY)

- [x] F1. **Plan Compliance Audit** — `oracle`
  Verify all "Must Have" implemented, all "Must NOT Have" absent. Check evidence files.

- [x] F2. **Code Quality Review** — `unspecified-high`
  Run `pytest`, `ruff check`, `mypy`. Review for code smells and AI slop patterns.

- [x] F3. **Real End-to-End QA** — `unspecified-high`
  Run complete pipeline with sample data, verify output files, check error metrics.

- [x] F4. **Scope Fidelity Check** — `deep`
  Verify each task matches spec, no scope creep, no cross-task contamination.

---

## Commit Strategy

- **Atomic commits** after each task completion
- **Format**: `type(scope): description`
- **Types**: setup, feat, test, fix, docs

---

## Success Criteria

### Verification Commands
```bash
pytest tests/ -v                    # All tests pass
python main.py --help               # CLI works
python main.py --data data/         # Full pipeline runs
cat output/hand_eye_result.yaml     # Output exists
```

### Final Checklist
- [ ] All "Must Have" present
- [ ] All "Must NOT Have" absent
- [ ] All tests pass
- [ ] RMS error < 2mm
- [ ] Output YAML valid