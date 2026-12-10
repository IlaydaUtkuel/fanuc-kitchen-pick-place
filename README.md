# FANUC Robotic Pick and Place

## Demonstration Video

Watch the complete automated FANUC pick-and-place cycle,
including grasping, lifting, linear transfer, placement,
release and return to Home.

[▶ Watch the demonstration video](media/demo.mp4)

## Project Overview

A modular, collision-aware industrial robotic pick-and-place
application developed in Python using the RoboDK API.

The project demonstrates reference-based robot programming,
kinematics, trajectory validation, dynamic collision management,
automated object handling and process orchestration.

## Hardware Models and Software

- FANUC LR Mate 200iD
- RobotiQ 2F-85 Gripper
- RoboDK Simulation
- Python
- Visual Studio Code
- Git and GitHub

## Key Features

- Fully automated pick-and-place sequence
- Forward and inverse kinematics
- Alternative IK configuration selection
- Joint limit validation
- MoveJ and MoveL programming
- Cartesian trajectory validation
- Sample-based trajectory verification
- Dynamic collision pair management
- Reference-based target calculation
- TCP calibration
- Automated gripper control
- Object attachment and release
- Process state management
- Exception handling and logging
- Automated simulation reset
- Repeatability testing and CSV export

## Software Architecture

| Module | Responsibility |
|---|---|
| main.py | Process orchestration and station validation |
| motion.py | Kinematics, trajectory planning and motion validation |
| gripper.py | Gripper control, object handling and contact management |

## Process Sequence

1. Station initialization
2. Station and target validation
3. Simulation reset when required
4. MoveJ to Home
5. MoveJ to Approach Pick
6. MoveL to Pick
7. Gripper closing and object attachment
8. Vertical lifting
9. Linear transfer
10. Linear placement
11. Object release and gripper opening
12. Vertical retract
13. Return to Home
14. Final validation

## Technical Parameters

| Parameter | Value |
|---|---|
| Robot axes | 6 |
| Workpiece dimensions | 50 x 50 x 50 mm |
| Open gripper width | 85 mm |
| Grasp width | 50 mm |
| Approach height | 100 mm |
| Nominal transfer distance | 450 mm |
| Joint speed | 20 deg/s |
| Linear transfer speed | 100 mm/s |
| Approach speed | 40 mm/s |
| TCP X | 0 mm |
| TCP Y | 6 mm |
| TCP Z | 140.101 mm |

## Validation and Test Results

### Automated Pick and Place

| Test | Result |
|---|---|
| Initial motion validation | PASS |
| Grasp and lift | PASS |
| Linear transfer | PASS |
| Place and release | PASS |
| Return Home | PASS |
| Complete automated cycle | PASS |
| Automated simulation reset | PASS |

### Repeatability Test

| Metric | Result |
|---|---|
| Number of cycles | 10 |
| Successful cycles | 10 |
| Success rate | 100% |
| Maximum position error | 0.0000 mm |
| Maximum orientation error | 0.0000 deg |
| Mean execution time | 32.51 s |
| Minimum execution time | 18.16 s |
| Maximum execution time | 37.36 s |
| Standard deviation | 7.0361 s |
| Total test duration | 332.28 s |

Simulation speed was changed during the repeatability test.
Execution times are therefore not a standardized performance
benchmark.

Raw test data is available in the results directory.

### Dynamic Target Validation

All coordinates are relative to Table_Frame in millimeters.

| Test | Pick X/Y | Place X/Y | Result |
|---|---|---|---|
| Baseline | 100 / 550 | 550 / 550 | PASS |
| Dynamic Test 01 | 150 / 550 | 550 / 550 | PASS |
| Dynamic Test 02 | 150 / 550 | 500 / 500 | PASS |

No Python source code modifications were required.

### Reference Frame Validation

The complete robotic cell was translated by 100 mm along
both world X and Y axes and rotated by 20 degrees around Z.

Result: PASS.

### Negative Testing

| Test | Result |
|---|---|
| Unreachable target rejection | PASS |
| Incorrect initial Home position | PASS |
| Incorrect workpiece position | Not tested |
| Incorrect gripper opening | Not tested |
| Obstacle rejection | Not tested |

## Collision Management

The application dynamically manages collision pairs
associated with intentional gripper-workpiece and
workpiece-table contact.

Unrelated active collision checks remain enabled.

Trajectory validation combines RoboDK motion tests with
additional sample-based verification when required.

## Error Handling

The application rejects invalid configurations and aborts
the process when validation fails.

No automatic recovery movement or uncontrolled object
release is performed after a process error.

## Requirements

- Python 3
- RoboDK
- RoboDK Python API

Install the Python dependency:

    pip install robodk

## Execution

1. Open the configured FANUC station in RoboDK.
2. Ensure the robot is at Home_Joint.
3. Ensure the gripper is open.
4. Configure the application for full-cycle execution.
5. Run main.py using the RoboDK Python environment.

The configured RoboDK station is required.

## Limitations

This project is intended for simulation only.

Reported position errors represent numerical simulation
results, not physical robot accuracy.

Object attachment is simulated and does not model actual
grasping forces or friction.

Collision checking is discrete and does not constitute
certified industrial robot safety validation.

The project has not been validated on physical FANUC hardware.

## Future Improvements

- 100-cycle endurance testing
- Standardized performance benchmarking
- Extended negative testing
- Physical robot integration
- FANUC controller-specific program generation
- Sensor-based object localization
- Advanced trajectory optimization

## Author

Ilayda Utkuel

Mechanical Engineering and Mechatronics Engineering
Technical University of Munich (TUM)

Developed as an independent robotics engineering
portfolio project.

