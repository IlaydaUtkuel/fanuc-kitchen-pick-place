"""
FANUC Robotic Pick and Place
===========================

Motion control module for a FANUC robotic cell.

Robot:
    FANUC LR Mate 200iD

Gripper:
    RobotiQ 2F-85

Simulation:
    RoboDK

Responsibilities:
    - Reference-frame transformations
    - Table-relative Cartesian movements
    - Dynamic approach and retract poses
    - Forward and inverse kinematics
    - Alternative IK configuration selection
    - Joint limit validation
    - Joint and linear movements
    - Collision-aware trajectory validation
    - Detailed collision diagnostics
    - TCP position and orientation verification
    - Exception handling and logging

All Cartesian movements are expressed relative
to the Table_Frame reference coordinate system.

No hard-coded world coordinates are used.

This module is intended for simulation only.
"""

import logging
import math

from dataclasses import dataclass

from robodk.robolink import (
    COLLISION_ON,
    ITEM_TYPE_OBJECT,
    RUNMODE_SIMULATE
)

from robodk.robomath import transl


logger = logging.getLogger(__name__)


# ==================================================
# 1. CUSTOM EXCEPTIONS
# ==================================================

class MotionError(RuntimeError):
    """Base exception for robot motion errors."""


class KinematicsError(MotionError):
    """Raised when no valid IK solution exists."""


class PathValidationError(MotionError):
    """Raised when a motion path is invalid."""


class CollisionError(PathValidationError):
    """Raised when a collision is detected."""


class PositionError(MotionError):
    """Raised when a target is not reached."""


# ==================================================
# 2. MOTION CONFIGURATION
# ==================================================

@dataclass(frozen=True)
class MotionConfig:

    # Cartesian speed in mm/s.
    linear_speed: float = 100.0

    # Joint speed in degrees/s.
    joint_speed: float = 20.0

    # Reduced speed near the workpiece.
    approach_speed: float = 40.0

    # Horizontal transport speed.
    transfer_speed: float = 100.0

    # Vertical offset relative to Table_Frame.
    approach_height: float = 100.0

    # Collision test resolution.
    joint_test_step: float = 1.0
    linear_test_step: float = 2.0
    contact_test_step: float = 0.25

    # Exact stopping at targets.
    rounding: float = 0.0

    # Final target verification tolerances.
    position_tolerance: float = 0.5
    orientation_tolerance: float = 0.5
    joint_tolerance: float = 0.1


# ==================================================
# 3. ROBOT MOTION CONTROLLER
# ==================================================

class RobotMotion:

    def __init__(
        self,
        rdk,
        robot,
        tcp,
        table_frame,
        config=None
    ):

        self.rdk = rdk
        self.robot = robot
        self.tcp = tcp
        self.table_frame = table_frame

        self.config = config or MotionConfig()

        self.dof = len(
            self.robot.Joints().list()
        )

        self.lower_limits = []
        self.upper_limits = []

        self.initialize()

    # ==============================================
    # INITIALIZATION
    # ==============================================

    def initialize(self):

        self.require_simulation_mode()

        if not self.robot.Valid():

            raise MotionError(
                "Invalid robot item"
            )

        if not self.tcp.Valid():

            raise MotionError(
                "Invalid TCP item"
            )

        if not self.table_frame.Valid():

            raise MotionError(
                "Invalid table reference frame"
            )

        if self.dof != 6:

            raise MotionError(
                "Expected a 6-axis robot. "
                f"Detected axes: {self.dof}"
            )

        self.validate_configuration()

        self.refresh_reference()

        self.robot.setSpeed(
            self.config.linear_speed,
            self.config.joint_speed
        )

        self.robot.setRounding(
            self.config.rounding
        )

        self.rdk.setCollisionActive(
            COLLISION_ON
        )

        self.refresh_joint_limits()

        logger.info(
            "Motion controller initialized"
        )

        logger.info(
            "Robot: %s",
            self.robot.Name()
        )

        logger.info(
            "Reference frame: %s",
            self.table_frame.Name()
        )

        logger.info(
            "Active TCP: %s",
            self.tcp.Name()
        )

        logger.info(
            "Collision checking enabled"
        )

    # ==============================================
    # SIMULATION MODE VALIDATION
    # ==============================================

    def require_simulation_mode(self):

        if self.rdk.RunMode() != RUNMODE_SIMULATE:

            raise MotionError(
                "Motion rejected: "
                "simulation mode is required"
            )

    # ==============================================
    # CONFIGURATION VALIDATION
    # ==============================================

    def validate_configuration(self):

        positive_parameters = {
            "linear_speed":
                self.config.linear_speed,

            "joint_speed":
                self.config.joint_speed,

            "approach_speed":
                self.config.approach_speed,

            "transfer_speed":
                self.config.transfer_speed,

            "approach_height":
                self.config.approach_height,

            "joint_test_step":
                self.config.joint_test_step,

            "linear_test_step":
                self.config.linear_test_step,

            "contact_test_step": self.config.contact_test_step,

            "position_tolerance":
                self.config.position_tolerance,

            "orientation_tolerance":
                self.config.orientation_tolerance,

            "joint_tolerance":
                self.config.joint_tolerance
        }

        for name, value in positive_parameters.items():

            if not math.isfinite(value) or value <= 0:

                raise MotionError(
                    f"Invalid configuration: "
                    f"{name} = {value}"
                )

        # Exact target stopping is required.
        if self.config.rounding != 0:

            raise MotionError(
                "Rounding must be zero "
                "for the current pick and place process"
            )

    # ==============================================
    # REFERENCE FRAME MANAGEMENT
    # ==============================================

    def refresh_reference(self):
        """
        Activate the calibrated TCP and Table_Frame.

        The table can be repositioned between
        simulation cycles without modifying
        the programmed Cartesian targets.
        """

        self.robot.setPoseFrame(
            self.table_frame
        )

        self.robot.setPoseTool(
            self.tcp
        )

        logger.debug(
            "Reference and TCP refreshed"
        )

    # ==============================================
    # COORDINATE TRANSFORMATIONS
    # ==============================================

    def world_to_table(self, world_pose):
        """
        Transform a world pose into Table_Frame.
        """

        return (
            self.table_frame.PoseAbs().inv()
            * world_pose
        )

    def table_to_world(self, table_pose):
        """
        Transform a table-relative pose
        into world coordinates.
        """

        return (
            self.table_frame.PoseAbs()
            * table_pose
        )

    def table_to_robot_base(self, table_pose):
        """
        Transform a table-relative pose
        into the robot base coordinate system.
        """

        world_pose = self.table_to_world(
            table_pose
        )

        return (
            self.robot.PoseAbs().inv()
            * world_pose
        )

    def target_pose(self, target):
        """
        Read a Cartesian target relative to Table_Frame.

        Supported target hierarchy:

            Table_Frame
                Pick_Station
                    Pick

                Place_Station
                    Place
        """

        if not target.Valid():

            raise MotionError(
                "Invalid target"
            )

        if target.isJointTarget():

            raise MotionError(
                f"{target.Name()} must be "
                "a Cartesian target"
            )

        world_pose = target.PoseAbs()

        table_pose = self.world_to_table(
            world_pose
        )

        logger.debug(
            "Target %s | Table XYZ: %s",
            target.Name(),
            table_pose.Pos()
        )

        return table_pose

    # ==============================================
    # DYNAMIC TARGET GENERATION
    # ==============================================

    def offset_pose(
        self,
        pose,
        dx=0.0,
        dy=0.0,
        dz=0.0
    ):
        """
        Apply a translation along Table_Frame axes.

        Target orientation remains unchanged.

        Left multiplication ensures that the
        offset is expressed in table coordinates,
        not in TCP coordinates.
        """

        if not all(
            math.isfinite(v)
            for v in [dx, dy, dz]
        ):

            raise MotionError(
                "Invalid Cartesian offset"
            )

        return (
            transl(dx, dy, dz)
            * pose
        )

    def approach_pose(self, pose):
        """
        Calculate a vertical approach position
        above the specified target.
        """

        return self.offset_pose(
            pose,
            dz=self.config.approach_height
        )

    def current_pose(self):
        """
        Return the current TCP pose relative
        to the active Table_Frame.
        """

        return self.robot.Pose()

    def current_joints(self):

        return self.robot.Joints().list()

    # ==============================================
    # JOINT LIMIT MANAGEMENT
    # ==============================================

    def refresh_joint_limits(self):

        lower, upper, _ = (
            self.robot.JointLimits()
        )

        self.lower_limits = lower.list()
        self.upper_limits = upper.list()

        if (
            len(self.lower_limits) != self.dof
            or len(self.upper_limits) != self.dof
        ):

            raise MotionError(
                "Invalid robot joint limit data"
            )

        for index in range(self.dof):

            lower_value = self.lower_limits[index]
            upper_value = self.upper_limits[index]

            if (
                not math.isfinite(lower_value)
                or not math.isfinite(upper_value)
                or lower_value > upper_value
            ):

                raise MotionError(
                    f"Invalid limits for J{index + 1}"
                )

            logger.debug(
                "J%d limits: [%.3f, %.3f] deg",
                index + 1,
                lower_value,
                upper_value
            )

    # ==============================================
    # JOINT VALIDATION
    # ==============================================

    def validate_joints(self, joints):

        joints = list(joints)

        if len(joints) != self.dof:

            raise KinematicsError(
                f"Expected {self.dof} joint values, "
                f"received {len(joints)}"
            )

        violations = []

        for index, value in enumerate(joints):

            if not math.isfinite(value):

                violations.append(
                    f"J{index + 1}: Invalid value"
                )

                continue

            lower = self.lower_limits[index]
            upper = self.upper_limits[index]

            if not lower <= value <= upper:

                violations.append(
                    f"J{index + 1}: "
                    f"{value:.3f} deg outside "
                    f"[{lower:.3f}, {upper:.3f}]"
                )

        if violations:

            details = "\n".join(violations)

            raise KinematicsError(
                f"Joint limit validation failed:\n"
                f"{details}"
            )

        return joints

    # ==============================================
    # JOINT CONFIGURATION COST
    # ==============================================

    def joint_distance(self, joints, seed):
        """
        Squared distance between two
        joint configurations.

        Lower cost indicates smaller total
        joint displacement.
        """

        return sum(
            (joints[index] - seed[index]) ** 2

            for index in range(self.dof)
        )

    # ==============================================
    # FORWARD KINEMATICS
    # ==============================================

    def forward_kinematics(self, joints):
        """
        Calculate the TCP pose relative to
        Table_Frame for a given joint configuration.
        """

        joints = self.validate_joints(joints)

        return self.robot.SolveFK(
            joints,
            tool=self.robot.PoseTool(),
            reference=self.robot.PoseFrame()
        )

    # ==============================================
    # ALTERNATIVE INVERSE KINEMATICS
    # ==============================================

    def solve_ik_candidates(
        self,
        pose,
        seed=None
    ):
        """
        Retrieve and evaluate alternative
        inverse kinematics solutions.

        Invalid configurations are rejected.

        Valid configurations are ranked
        according to joint displacement.

        This function does not move the robot.
        """

        self.require_simulation_mode()

        self.refresh_joint_limits()

        if seed is None:

            seed = self.current_joints()

        seed = self.validate_joints(seed)

        tool_pose = self.robot.PoseTool()

        reference_pose = self.robot.PoseFrame()

        # ------------------------------------------
        # Retrieve the preferred IK solution.
        # ------------------------------------------

        preferred = self.robot.SolveIK(
            pose,
            joints_approx=seed,
            tool=tool_pose,
            reference=reference_pose
        ).list()

        raw_candidates = []

        if len(preferred) >= self.dof:

            raw_candidates.append(
                preferred[:self.dof]
            )

        # ------------------------------------------
        # Retrieve all alternative IK solutions.
        # ------------------------------------------

        solutions = self.robot.SolveIK_All(
            pose,
            tool=tool_pose,
            reference=reference_pose
        )

        for solution in solutions:

            joints = list(solution)[:self.dof]

            if len(joints) == self.dof:

                raw_candidates.append(joints)

        # ------------------------------------------
        # Remove duplicates and invalid solutions.
        # ------------------------------------------

        valid_solutions = []

        rejected_solutions = []

        seen = set()

        for joints in raw_candidates:

            if not all(
                math.isfinite(q) for q in joints
            ):

                rejected_solutions.append(
                    "Non-finite joint values"
                )

                continue

            key = tuple(
                round(q, 6)
                for q in joints
            )

            if key in seen:

                continue

            seen.add(key)

            try:

                joints = self.validate_joints(
                    joints
                )

            except KinematicsError as error:

                rejected_solutions.append(
                    str(error)
                )

                continue

            cost = self.joint_distance(
                joints,
                seed
            )

            valid_solutions.append(
                (cost, joints)
            )

        # ------------------------------------------
        # Diagnostic reporting.
        # ------------------------------------------

        logger.debug(
            "IK target XYZ: %s",
            pose.Pos()
        )

        logger.debug(
            "Valid IK solutions: %d",
            len(valid_solutions)
        )

        logger.debug(
            "Rejected IK solutions: %d",
            len(rejected_solutions)
        )

        if not valid_solutions:

            details = "\n".join(
                rejected_solutions
            )

            if not details:

                details = (
                    "No inverse kinematics "
                    "solutions returned"
                )

            raise KinematicsError(
                "No valid IK configuration.\n"
                f"Target XYZ: {pose.Pos()}\n"
                f"{details}"
            )

        # ------------------------------------------
        # Sort by minimum joint displacement.
        # ------------------------------------------

        valid_solutions.sort(
            key=lambda candidate: candidate[0]
        )

        return [
            joints
            for _, joints in valid_solutions
        ]

    def solve_ik(self, pose, seed=None):
        """
        Return the best available
        inverse kinematics solution.

        Compatible with main.py.
        """

        candidates = self.solve_ik_candidates(
            pose,
            seed
        )

        best_joints = candidates[0]

        logger.info(
            "IK solution selected: %s",
            [
                round(q, 3)
                for q in best_joints
            ]
        )

        return best_joints

    # ==============================================
    # COLLISION DIAGNOSTICS
    # ==============================================

    def get_collision_details(self):
        """
        Return the names and link indices
        of objects currently in collision.
        """

        collision_count = self.rdk.Collisions()

        details = []

        if collision_count > 0:

            for item1, item2, id1, id2 in (
                self.rdk.CollisionPairs()
            ):

                details.append(
                    f"{item1.Name()} "
                    f"(Link {id1})"
                    f" <-> "
                    f"{item2.Name()} "
                    f"(Link {id2})"
                )

        return details

    def check_current_collision(self, label):
        """
        Check the current robot configuration
        against the active collision map.
        """

        self.require_simulation_mode()

        collision_count = self.rdk.Collisions()

        if collision_count > 0:

            details = self.get_collision_details()

            raise CollisionError(
                f"{label}: Current configuration "
                f"is in collision.\n"
                + "\n".join(details)
            )

    # ==============================================
    # TRAJECTORY VALIDATION
    # ==============================================

    def tcp_world_pose(self):
        """Active tool pose in world coordinates (not flange pose alone)."""
        return self.table_to_world(self.current_pose())

    @staticmethod
    def pose_errors(expected, actual):
        position_error = math.dist(expected.Pos(), actual.Pos())
        rotation = expected.inv() * actual
        cosine = (sum(rotation[i, i] for i in range(3)) - 1.0) / 2.0
        if not math.isfinite(position_error) or not math.isfinite(cosine):
            raise PositionError("Invalid pose data")
        return position_error, math.degrees(math.acos(max(-1., min(1., cosine))))

    def assert_pose(self, expected, actual, label):
        position, orientation = self.pose_errors(expected, actual)
        if (position > self.config.position_tolerance or
                orientation > self.config.orientation_tolerance):
            raise PositionError(
                f"{label}: position={position:.4f} mm, orientation={orientation:.4f} deg"
            )
        return position, orientation

    def check_path(self, test_function, label):
        """Sample a trajectory and restore the simulated start and payload.

        RoboDK path tests may temporarily move the simulated robot and all
        attached objects. Failure to restore is fatal, not an IK rejection.
        """
        self.require_simulation_mode()
        self.rdk.setCollisionActive(COLLISION_ON)
        start = self.validate_joints(self.current_joints())
        self.check_current_collision(f"{label} - Start")
        payloads = [(item, item.PoseAbs()) for item in self.tcp.Childs()
                    if item.Valid() and item.Type() == ITEM_TYPE_OBJECT]
        logger.info("Validating path: %s", label)
        details = []
        self.rdk.Render(False)
        try:
            result = test_function(start)
            end = self.current_joints()
            if result > 0:
                details = self.get_collision_details()
                logger.error("Collision test joints: %s; pairs: %s", end, details)
            elif result == 0:
                self.validate_joints(end)
        finally:
            try:
                self.robot.setJoints(start)
            finally:
                self.rdk.Render(True)
            # Do not silently continue after a failed simulated restore.
            try:
                self.verify_joint_position(start, f"{label} - Restored start")
            except MotionError as error:
                raise MotionError("Could not restore path-test start") from error
            for item, pose in payloads:
                if not item.Parent().equals(self.tcp):
                    raise MotionError("Payload parent changed during path test")
                self.assert_pose(pose, item.PoseAbs(), "Restored payload")
            if self.rdk.Collisions() != 0:
                raise MotionError("Collision after restoring path-test start")
        if result == -2:
            raise PathValidationError(f"{label}: Target unreachable")
        if result == -1:
            raise PathValidationError(f"{label}: Linear motion not feasible")
        if result > 0:
            raise CollisionError(f"{label}: {result} collision pairs\n" + "\n".join(details))
        if result != 0:
            raise PathValidationError(f"{label}: Unexpected test result {result}")
        logger.info("Path validation passed: %s", label)
        return end

    # ==============================================
    # JOINT TARGET VERIFICATION
    # ==============================================

    def verify_joint_position(
        self,
        expected_joints,
        label
    ):

        actual_joints = self.current_joints()

        self.validate_joints(
            actual_joints
        )

        errors = [
            abs(actual - expected)

            for actual, expected in zip(
                actual_joints,
                expected_joints
            )
        ]

        maximum_error = max(errors)

        if (
            maximum_error
            > self.config.joint_tolerance
        ):

            raise PositionError(
                f"{label}: Joint target not reached.\n"
                f"Expected: {expected_joints}\n"
                f"Actual: {actual_joints}\n"
                f"Maximum error: "
                f"{maximum_error:.4f} deg"
            )

        logger.info(
            "%s | Joint error: %.4f deg",
            label,
            maximum_error
        )

    # ==============================================
    # CARTESIAN TARGET VERIFICATION
    # ==============================================

    def verify_cartesian_pose(
        self,
        expected_pose,
        label
    ):
        """
        Verify TCP translation and orientation.

        Orientation is evaluated using
        relative rotation matrices instead
        of subtracting Euler angles.
        """

        actual_pose = self.current_pose()

        expected_xyz = expected_pose.Pos()

        actual_xyz = actual_pose.Pos()

        position_error = math.sqrt(
            sum(
                (actual - expected) ** 2

                for actual, expected in zip(
                    actual_xyz,
                    expected_xyz
                )
            )
        )

        # Relative rotation matrix.
        relative_pose = (
            expected_pose.inv()
            * actual_pose
        )

        trace = sum(
            relative_pose[i, i]
            for i in range(3)
        )

        cos_angle = (
            (trace - 1.0) / 2.0
        )

        if not (
            math.isfinite(position_error)
            and math.isfinite(cos_angle)
        ):

            raise PositionError(
                f"{label}: Invalid pose data"
            )

        # Numerical protection for acos().
        cos_angle = max(
            -1.0,
            min(1.0, cos_angle)
        )

        orientation_error = math.degrees(
            math.acos(cos_angle)
        )

        logger.info(
            "%s | TCP position error: %.4f mm",
            label,
            position_error
        )

        logger.info(
            "%s | TCP orientation error: %.4f deg",
            label,
            orientation_error
        )

        if (
            position_error
            > self.config.position_tolerance
        ):

            raise PositionError(
                f"{label}: TCP position error "
                f"{position_error:.4f} mm"
            )

        if (
            orientation_error
            > self.config.orientation_tolerance
        ):

            raise PositionError(
                f"{label}: TCP orientation error "
                f"{orientation_error:.4f} deg"
            )

    # ==============================================
    # INTERNAL JOINT MOVEMENT EXECUTION
    # ==============================================

    def execute_joint_motion(
        self,
        joints,
        label
    ):
        """
        Execute an already validated joint path.
        """

        self.require_simulation_mode()

        self.robot.setSpeed(
            self.config.linear_speed,
            self.config.joint_speed
        )

        logger.info(
            "Executing %s | Speed: %.1f deg/s",
            label,
            self.config.joint_speed
        )

        self.robot.MoveJ(
            joints,
            blocking=True
        )

        self.verify_joint_position(
            joints,
            label
        )

        self.check_current_collision(
            f"{label} - End"
        )

        logger.info(
            "Movement completed: %s",
            label
        )

    # ==============================================
    # JOINT-BASED MOVEMENT
    # ==============================================

    def move_joints(
        self,
        joints,
        label="MoveJ"
    ):

        self.require_simulation_mode()

        self.refresh_reference()

        self.refresh_joint_limits()

        joints = self.validate_joints(
            joints
        )

        tested_end = self.check_path(

            lambda start: self.robot.MoveJ_Test(
                start,
                joints,
                self.config.joint_test_step
            ),

            label
        )

        if max(abs(a - b) for a, b in zip(tested_end, joints)) > self.config.joint_tolerance:
            raise PathValidationError(f"{label}: Test did not reach requested joints")
        self.execute_joint_motion(
            joints,
            label
        )

    # ==============================================
    # CARTESIAN TARGET WITH JOINT MOVEMENT
    # ==============================================

    def move_joint(
        self,
        pose,
        label="MoveJ"
    ):
        """
        Move to a Cartesian target using MoveJ.

        Alternative IK configurations are tested
        until a feasible collision-free path
        is found.
        """

        self.require_simulation_mode()

        self.refresh_reference()

        candidates = self.solve_ik_candidates(
            pose
        )

        rejected_paths = []

        selected_joints = None

        for index, joints in enumerate(candidates):

            candidate_label = (
                f"{label} | "
                f"IK candidate {index + 1}"
            )

            try:

                tested_end = self.check_path(

                    lambda start: (
                        self.robot.MoveJ_Test(
                            start,
                            joints,
                            self.config.joint_test_step
                        )
                    ),

                    candidate_label
                )

            except (
                PathValidationError,
                KinematicsError
            ) as error:

                rejected_paths.append(
                    f"{candidate_label}:\n{error}"
                )

                logger.warning(
                    "IK candidate rejected: %s",
                    error
                )

                continue

            if max(abs(a - b) for a, b in zip(tested_end, joints)) > self.config.joint_tolerance:
                rejected_paths.append(f"{candidate_label}: Test endpoint mismatch")
                continue
            selected_joints = joints

            break

        if selected_joints is None:

            raise PathValidationError(
                f"{label}: No feasible joint path "
                "found among the IK candidates.\n"
                + "\n\n".join(rejected_paths)
            )

        # Execute only after selecting
        # a validated trajectory.

        self.execute_joint_motion(
            selected_joints,
            label
        )

        self.verify_cartesian_pose(
            pose,
            label
        )

    # ==============================================
    # LINEAR CARTESIAN MOVEMENT
    # ==============================================

    def validate_linear_samples(self, pose, step, label):
        """Independent, simulation-only check of a fixed-orientation line.

        Some RoboDK installations report a successful MoveL_Test while
        leaving the robot at an intermediate sample. Do not treat those
        joints as the destination. Check the entire line using sequential
        IK, joint continuity, FK and the active collision map instead.
        This is a discrete check, not a continuous collision guarantee.
        """
        self.require_simulation_mode()
        origin = self.current_pose()
        distance, rotation = self.pose_errors(pose, origin)
        if rotation > 0.001:
            raise PathValidationError(
                f"{label}: sampled fallback requires constant orientation"
            )
        spacing = min(step, 2.0)
        count = max(1, math.ceil(distance / spacing))
        delta = [b - a for a, b in zip(origin.Pos(), pose.Pos())]

        def sample_path(start):
            previous = start
            for index in range(1, count + 1):
                fraction = index / count
                sample = (pose if index == count else
                          transl(*(fraction * v for v in delta)) * origin)
                candidate = self.solve_ik_candidates(sample, previous)[0]
                # Reject abrupt changes in IK branch. This is a simulation
                # heuristic, not a manufacturer-certified joint limit.
                if max(abs(a - b) for a, b in zip(candidate, previous)) > 5.0:
                    raise PathValidationError(
                        f"{label}: joint discontinuity at sample {index}/{count}"
                    )
                self.assert_pose(sample, self.forward_kinematics(candidate),
                                 f"{label} - Sample {index} FK")
                self.robot.setJoints(candidate)
                actual = self.validate_joints(self.current_joints())
                if max(abs(a - b) for a, b in zip(actual, candidate)) > self.config.joint_tolerance:
                    raise PathValidationError(f"{label}: sample joints not reached")
                self.assert_pose(sample, self.current_pose(),
                                 f"{label} - Sample {index} TCP")
                self.check_current_collision(f"{label} - Sample {index}/{count}")
                previous = actual
            return 0

        logger.warning("%s: checking %d samples, spacing <= %.3f mm", label, count, spacing)
        # Reuse the same protected start/payload restoration as native tests.
        end = self.check_path(sample_path, f"{label} - Sampled validation")
        self.assert_pose(pose, self.forward_kinematics(end), f"{label} - Sampled endpoint")
        return end

    def move_linear(self, pose, label="MoveL", speed=None, test_step=None):
        """Validate the linear path, execute it and verify its endpoint."""
        self.require_simulation_mode()
        self.refresh_reference()
        speed = self.config.linear_speed if speed is None else speed
        step = self.config.linear_test_step if test_step is None else test_step
        if not all(math.isfinite(v) and v > 0 for v in (speed, step)):
            raise MotionError("Invalid linear speed or test step")
        self.solve_ik(pose)
        end = self.check_path(
            lambda start: self.robot.MoveL_Test(start, pose, step), label
        )
        try:
            self.assert_pose(pose, self.forward_kinematics(end), f"{label} - Test endpoint")
        except PositionError as error:
            # Native result was zero, but its final reported joints do not
            # match the requested destination. Require an independent check.
            logger.warning("Native MoveL_Test endpoint mismatch: %s", error)
            end = self.validate_linear_samples(pose, step, label)
        self.robot.setSpeed(speed, self.config.joint_speed)
        logger.info("Executing %s | %.1f mm/s | test step %.2f mm", label, speed, step)
        self.require_simulation_mode()
        self.robot.MoveL(pose, blocking=True)
        self.verify_cartesian_pose(pose, label)
        self.verify_joint_position(end, f"{label} - Tested configuration")
        self.check_current_collision(f"{label} - End")
        logger.info("Movement completed: %s", label)

    # ==============================================
    # PROCESS-SPECIFIC MOVEMENTS
    # ==============================================

    def approach(
        self,
        pose,
        label="Approach"
    ):
        """
        Reduced-speed approach to the workpiece.
        """

        self.move_linear(
            pose,
            label=label,
            speed=self.config.approach_speed
        )

    def transfer(self, pose):
        """
        Linear transport between process stations.
        """

        self.move_linear(
            pose,
            label="Linear transfer",
            speed=self.config.transfer_speed
        )

    def retract(self, pose):
        """
        Reduced-speed retract from the workpiece.
        """

        self.move_linear(
            pose,
            label="Linear retract",
            speed=self.config.approach_speed
        )
