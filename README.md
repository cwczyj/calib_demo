# Eye-in-Hand Calibration

## Description

Eye-in-hand calibration is a computer vision technique used in robotics to determine the spatial relationship between a camera mounted on a robot arm (the "hand") and the gripper or end effector. This calibration is essential for tasks requiring the robot to interact with objects based on visual information.

This program computes the transformation matrix from the camera coordinate system to the gripper coordinate system. It uses OpenCV's hand-eye calibration with the PARK method, which requires at least 3 poses with corresponding robot positions and marker detections.

### Use Cases

- Pick-and-place operations with visual guidance
- Object manipulation using camera feedback
- Hand-eye coordination for assembly tasks
- Visual servoing applications

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Install from Source

1. Clone or download the repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Install the package in editable mode:

```bash
pip install -e .
```

### Development Installation (Optional)

For development with testing and linting tools:

```bash
pip install -e ".[dev]"
```

## Usage

### Basic Usage

Run the calibration with the required arguments:

```bash
python -m src.main --data-dir data/ --output-dir output/
```

### Required Arguments

| Argument | Description |
|----------|-------------|
| `--data-dir` | Directory containing pose CSV and images |
| `--output-dir` | Directory for calibration results |

### Example

```bash
python -m src.main \
    --data-dir ./my_data/ \
    --output-dir ./calibration_results/
```

### Input Directory Structure

```
data/
├── poses.csv          # Robot poses (x,y,z,rx,ry,rz)
├── camera_params.yaml # Camera intrinsic parameters
├── 001.png           # Image corresponding to pose 1
├── 002.png           # Image corresponding to pose 2
├── 003.png           # Image corresponding to pose 3
└── ...
```

## Input Format

### Robot Poses (CSV)

The poses file must be a CSV without header, with each row containing:

```
x,y,z,rx,ry,rz
```

Where:
- `x, y, z`: Position in millimeters (mm)
- `rx, ry, rz`: Euler angles in degrees

**Example** (`poses.csv`):
```
100.0,200.0,300.0,0.0,0.0,0.0
150.0,250.0,350.0,10.0,5.0,15.0
200.0,300.0,400.0,20.0,10.0,30.0
```

**Requirements:**
- At least 3 poses required for calibration
- No header row
- Values separated by commas
- Row order must match image file numbering

### Images

Images must be named sequentially to match the CSV row order:

- `001.png` corresponds to row 1 of CSV
- `002.png` corresponds to row 2 of CSV
- `003.png` corresponds to row 3 of CSV
- etc.

Supported formats: PNG, JPG, JPEG

### Camera Parameters (YAML)

OpenCV-style YAML file containing camera intrinsic parameters:

```yaml
camera_matrix:
  rows: 3
  cols: 3
  data: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
distortion_coefficients:
  rows: 1
  cols: 5
  data: [k1, k2, p1, p2, k3]
```

Where:
- `fx, fy`: Focal lengths in pixels
- `cx, cy`: Principal point (optical center)
- `k1, k2, k3`: Radial distortion coefficients
- `p1, p2`: Tangential distortion coefficients

## Output Format

The calibration result is saved as a YAML file with the following structure:

```yaml
calibration_result:
  rotation_matrix:
    - [r11, r12, r13]
    - [r21, r22, r23]
    - [r31, r32, r33]
  translation_vector: [tx, ty, tz]
  euler_angles:
    rx: rotation_x_degrees
    ry: rotation_y_degrees
    rz: rotation_z_degrees
  transformation_matrix:
    - [r11, r12, r13, tx]
    - [r21, r22, r23, ty]
    - [r31, r32, r33, tz]
    - [0.0, 0.0, 0.0, 1.0]
  error_metrics:
    rms_error: root_mean_square_error
    max_error: maximum_error
```

### Output Fields

| Field | Description |
|-------|-------------|
| `rotation_matrix` | 3x3 rotation matrix (camera to gripper) |
| `translation_vector` | Translation in meters (camera to gripper) |
| `euler_angles` | Rotation angles in degrees (rx, ry, rz) |
| `transformation_matrix` | 4x4 homogeneous transformation matrix |
| `error_metrics.rms_error` | Root mean square calibration error |
| `error_metrics.max_error` | Maximum calibration error |

## ArUco Marker

The program uses ArUco markers for pose estimation. The marker specifications are:

| Parameter | Value |
|-----------|-------|
| Dictionary | DICT_5X5_100 |
| Marker ID | 0 |
| Size | 100mm (0.1m) |

### Marker Dictionary

- **Type**: 5x5 marker grid
- **Capacity**: 100 unique markers (IDs 0-99)
- **Detection**: Uses OpenCV ArUco detector with default parameters

### Requirements

- Place the marker on a flat, rigid surface
- Ensure good lighting for reliable detection
- Marker must be fully visible in all images
- Maintain consistent marker size (100mm)

### Generating the Marker

You can generate the marker using OpenCV:

```python
import cv2

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
marker_image = cv2.aruco.generateImageMarker(dictionary, 0, 200)
cv2.imwrite("marker_0.png", marker_image)
```

Print the marker at exactly 100mm x 100mm for accurate calibration.
