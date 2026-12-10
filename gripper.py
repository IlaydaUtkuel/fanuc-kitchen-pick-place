"""
FANUC Robotic Pick and Place
===========================

Gripper control module for a FANUC robotic cell.

Robot:
    FANUC LR Mate 200iD

Gripper:
    RobotiQ 2F-85

Simulation:
    RoboDK

Responsibilities:
    - Gripper mechanism validation
    - Gripper opening and closing
    - Joint limit validation
    - Smooth finger movement
    - Gripper width verification
    - Grasp geometry validation
    - Collision monitoring
    - Object attachment
    - Object attachment verification
    - Controlled object release
    - Exception handling and logging

All dimensions are expressed in millimeters.

This module is intended for simulation only.
"""

import logging
import math
import time

from dataclasses import dataclass

from robodk.robolink import (
    ITEM_TYPE_ROBOT,
    ITEM_TYPE_TOOL,
    ITEM_TYPE_OBJECT,
    ITEM_TYPE_FRAME,
    RUNMODE_SIMULATE,
    COLLISION_ON,
    COLLISION_OFF
)

from robodk.robomath import transl


logger = logging.getLogger(__name__)


# ==================================================
# 1. CUSTOM EXCEPTIONS
# ==================================================

class GripperError(RuntimeError):
    """Base exception for gripper errors."""


class GripperConfigurationError(GripperError):
    """Invalid gripper configuration."""


class GripperMotionError(GripperError):
    """Invalid gripper finger movement."""


class GraspError(GripperError):
    """Object grasping failed."""


class ReleaseError(GripperError):
    """Object release failed."""


class GripperCollisionError(GripperMotionError):
    """Collision during gripper movement."""


# ==================================================
# 2. GRIPPER CONFIGURATION
# ==================================================

@dataclass(frozen=True)
class GripperConfig:

    # Physical opening range of the model.
    minimum_width: float = 0.0
    maximum_width: float = 85.0

    # Process-specific opening widths.
    open_width: float = 85.0
    grip_width: float = 50.0

    # Workpiece geometry.
    cube_size: float = 50.0

    # Finger movement parameters.
    movement_steps: int = 25
    step_delay: float = 0.03

    # Verification tolerances.
    width_tolerance: float = 0.1
    grasp_position_tolerance: float = 0.5
    release_position_tolerance: float = 1.0
    release_orientation_tolerance: float = 1.0

    # RoboDK attachment search tolerance.
    attachment_tolerance: float = 50.0

    # Monitor active collision pairs
    # during finger movement.
    check_collisions: bool = True

    # Model-specific intended contacts, confirmed by the diagnostic test.
    contact_links: tuple = (5, 6)
    # Width margin, not a per-finger distance: 52 mm before final closing.
    contact_width_margin: float = 2.0


# ==================================================
# 3. GRIPPER CONTROLLER
# ==================================================

class GripperController:

    # Default parameters retained for compatibility.
    OPEN_WIDTH = 85.0
    GRIP_WIDTH = 50.0
    STEPS = 25

    def __init__(
        self,
        mechanism,
        tcp,
        config=None
    ):

        self.mechanism = mechanism
        self.tcp = tcp

        self.config = config or GripperConfig()

        # Use the existing RoboDK API connection.
        self.rdk = self.mechanism.link

        self.lower_limit = None
        self.upper_limit = None

        # Track the exact object being transported.
        self._held_object = None
        self._contact_object = None

        self.initialize()

    # ==============================================
    # INITIALIZATION
    # ==============================================

    def initialize(self):

        self.require_simulation_mode()

        if not self.mechanism.Valid():

            raise GripperConfigurationError(
                "Invalid gripper mechanism"
            )

        if self.mechanism.Type() != ITEM_TYPE_ROBOT:

            raise GripperConfigurationError(
                "Expected a robot mechanism item"
            )

        if not self.tcp.Valid():

            raise GripperConfigurationError(
                "Invalid gripper TCP"
            )

        if self.tcp.Type() != ITEM_TYPE_TOOL:

            raise GripperConfigurationError(
                "Expected a tool item for TCP"
            )

        joints = self.mechanism.Joints().list()

        if len(joints) != 1:

            raise GripperConfigurationError(
                "Expected a one-axis gripper. "
                f"Detected axes: {len(joints)}"
            )

        self.validate_configuration()
        if not self.config.check_collisions:
            raise GripperConfigurationError("Collision monitoring is required")
        if self.config.contact_links != (5, 6):
            raise GripperConfigurationError("Unverified gripper contact links")
        if not (0 < self.config.contact_width_margin <
                self.config.open_width - self.config.grip_width):
            raise GripperConfigurationError("Invalid contact width margin")

        self.refresh_joint_limits()

        self.validate_width(
            self.config.open_width
        )

        self.validate_width(
            self.config.grip_width
        )

        self.current_width()

        logger.info(
            "Gripper controller initialized"
        )

        logger.info(
            "Mechanism: %s",
            self.mechanism.Name()
        )

        logger.info(
            "TCP: %s",
            self.tcp.Name()
        )

        logger.info(
            "Mechanism limits: %.3f to %.3f mm",
            self.lower_limit,
            self.upper_limit
        )

        logger.info(
            "Current opening: %.3f mm",
            self.current_width()
        )

    # ==============================================
    # SIMULATION MODE VALIDATION
    # ==============================================

    def require_simulation_mode(self):

        if self.rdk.RunMode() != RUNMODE_SIMULATE:

            raise GripperError(
                "Gripper operation rejected: "
                "simulation mode is required"
            )

    # ==============================================
    # CONFIGURATION VALIDATION
    # ==============================================

    def validate_configuration(self):

        cfg = self.config

        positive_parameters = {
            "maximum_width":
                cfg.maximum_width,

            "open_width":
                cfg.open_width,

            "grip_width":
                cfg.grip_width,

            "cube_size":
                cfg.cube_size,

            "width_tolerance":
                cfg.width_tolerance,

            "grasp_position_tolerance":
                cfg.grasp_position_tolerance,

            "release_position_tolerance":
                cfg.release_position_tolerance,

            "release_orientation_tolerance":
                cfg.release_orientation_tolerance,

            "attachment_tolerance":
                cfg.attachment_tolerance
        }

        for name, value in positive_parameters.items():

            if not math.isfinite(value) or value <= 0:

                raise GripperConfigurationError(
                    f"Invalid parameter: "
                    f"{name} = {value}"
                )

        if (
            not math.isfinite(cfg.minimum_width)
            or cfg.minimum_width < 0
            or cfg.minimum_width >= cfg.maximum_width
        ):

            raise GripperConfigurationError(
                "Invalid opening range"
            )

        if (
            not isinstance(cfg.movement_steps, int)
            or cfg.movement_steps <= 0
        ):

            raise GripperConfigurationError(
                "Movement steps must be "
                "a positive integer"
            )

        if (
            not math.isfinite(cfg.step_delay)
            or cfg.step_delay < 0
        ):

            raise GripperConfigurationError(
                "Invalid movement step delay"
            )

        if not (
            cfg.minimum_width
            <= cfg.grip_width
            < cfg.open_width
            <= cfg.maximum_width
        ):

            raise GripperConfigurationError(
                "Invalid opening or grasping width"
            )

        if (
            abs(cfg.grip_width - cfg.cube_size)
            > cfg.width_tolerance
        ):

            raise GripperConfigurationError(
                "Grip width does not match "
                "the configured cube size"
            )

    # ==============================================
    # MECHANISM JOINT LIMITS
    # ==============================================

    def refresh_joint_limits(self):

        lower, upper, _ = (
            self.mechanism.JointLimits()
        )

        lower_values = lower.list()
        upper_values = upper.list()

        if (
            len(lower_values) != 1
            or len(upper_values) != 1
        ):

            raise GripperConfigurationError(
                "Invalid gripper joint limits"
            )

        self.lower_limit = lower_values[0]
        self.upper_limit = upper_values[0]

        if (
            not math.isfinite(self.lower_limit)
            or not math.isfinite(self.upper_limit)
            or self.lower_limit > self.upper_limit
        ):

            raise GripperConfigurationError(
                "Invalid gripper limit range"
            )

    # ==============================================
    # GRIPPER WIDTH VALIDATION
    # ==============================================

    def validate_width(self, width):

        if not math.isfinite(width):

            raise GripperMotionError(
                "Invalid gripper width"
            )

        minimum = max(
            self.config.minimum_width,
            self.lower_limit
        )

        maximum = min(
            self.config.maximum_width,
            self.upper_limit
        )

        if not minimum <= width <= maximum:

            raise GripperMotionError(
                f"Requested width: {width:.3f} mm. "
                f"Allowed range: "
                f"[{minimum:.3f}, "
                f"{maximum:.3f}] mm"
            )

        return width

    def current_width(self):

        joints = self.mechanism.Joints().list()

        if len(joints) != 1:

            raise GripperMotionError(
                "Invalid gripper joint data"
            )

        width = joints[0]

        if not math.isfinite(width):

            raise GripperMotionError(
                "Invalid measured gripper width"
            )

        return width

    def verify_width(self, expected_width):

        actual_width = self.current_width()

        error = abs(
            actual_width - expected_width
        )

        logger.info(
            "Gripper width: %.3f mm | "
            "Target: %.3f mm | "
            "Error: %.4f mm",
            actual_width,
            expected_width,
            error
        )

        if error > self.config.width_tolerance:

            raise GripperMotionError(
                "Gripper target width not reached. "
                f"Expected: {expected_width:.3f} mm. "
                f"Actual: {actual_width:.3f} mm."
            )

    # ==============================================
    # OBJECT STATE MANAGEMENT
    # ==============================================

    def attached_objects(self):
        """
        Read objects currently attached to the TCP.
        """

        return [
            item
            for item in self.tcp.Childs()
            if item.Valid()
            and item.Type() == ITEM_TYPE_OBJECT
        ]

    def is_holding_object(self):

        return bool(
            self.attached_objects()
        )

    def require_empty_gripper(self):

        objects = self.attached_objects()

        if objects:

            names = [
                item.Name()
                for item in objects
            ]

            raise GripperError(
                "Gripper already holds an object: "
                f"{names}"
            )

        self._held_object = None

    # ==============================================
    # COLLISION MONITORING
    # ==============================================

    def configure_grasp_contacts(self, cube, enabled):
        """Change only the two known cube/finger collision pairs.

        This is a simulation contact exception, not force control.
        An exception deliberately does not move the robot or open the tool.
        """
        self.require_simulation_mode()
        if not cube.Valid() or cube.Type() != ITEM_TYPE_OBJECT:
            raise GripperConfigurationError("Invalid contact object")
        if cube.Name() != "Cube 50mm":
            raise GripperConfigurationError("Unexpected contact object")
        state = COLLISION_ON if enabled else COLLISION_OFF
        if not enabled:
            self._contact_object = cube
        for link_id in self.config.contact_links:
            logger.info("Cube / gripper J%d: %s", link_id,
                        "ON" if enabled else "OFF (intended contact)")
            if self.rdk.setCollisionActivePair(
                state, cube, self.mechanism, 0, link_id
            ) != 1:
                raise GripperConfigurationError(
                    f"Cannot configure cube / gripper J{link_id}"
                )
        if enabled:
            self._contact_object = None

    def require_held_object(self, expected=None):
        """Recover the attachment from the station, not only Python memory."""
        objects = self.attached_objects()
        if len(objects) != 1:
            raise GripperError("Expected exactly one attached object")
        cube = objects[0]
        if cube.Name() != "Cube 50mm":
            raise GripperError("Unexpected attached object")
        if expected is not None and not cube.equals(expected):
            raise GripperError("Wrong attached object")
        if self._held_object is not None and not cube.equals(self._held_object):
            raise GripperError("Tracked object changed")
        if not cube.Parent().equals(self.tcp):
            raise GripperError("Invalid attachment parent")
        self._held_object = cube
        self.verify_width(self.config.grip_width)
        return cube

    @property
    def contact_clearance_width(self):
        return self.config.grip_width + self.config.contact_width_margin

    def check_current_collision(self, label):
        """
        Check the active RoboDK collision map.

        No collision pairs are disabled here.
        """

        if not self.config.check_collisions:

            return

        self.rdk.setCollisionActive(
            COLLISION_ON
        )

        collision_count = self.rdk.Collisions()

        if collision_count <= 0:

            return

        details = []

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

        logger.error(
            "Gripper collision at width %.3f mm",
            self.current_width()
        )

        for detail in details:

            logger.error(
                "Collision pair: %s",
                detail
            )

        description = (
            "\n".join(details)
            or "Collision reported by RoboDK"
        )

        raise GripperCollisionError(
            f"{label}: Collision detected.\n"
            f"{description}"
        )

    # ==============================================
    # SMOOTH FINGER MOVEMENT
    # ==============================================

    def set_width(self, target_width):
        """
        Move the fingers incrementally.

        Each intermediate width is validated.
        The final mechanism position is verified.

        No automatic recovery movement is
        executed if an error occurs.
        """

        self.require_simulation_mode()

        self.refresh_joint_limits()

        target_width = self.validate_width(
            target_width
        )

        current = self.current_width()

        self.validate_width(current)

        # Prevent unexpected finger movement
        # while an object is attached.
        if self.is_holding_object():

            if (
                abs(target_width - current)
                > self.config.width_tolerance
            ):

                raise GripperMotionError(
                    "Cannot change gripper width "
                    "while carrying an object. "
                    "Use release() instead."
                )

        logger.info(
            "Gripper movement: %.3f -> %.3f mm",
            current,
            target_width
        )

        self.check_current_collision(
            "Gripper movement start"
        )

        if (
            abs(target_width - current)
            <= self.config.width_tolerance
        ):

            self.verify_width(target_width)

            return

        start_time = time.perf_counter()

        steps = self.config.movement_steps

        for step in range(1, steps + 1):

            self.require_simulation_mode()

            ratio = step / steps

            width = current + (
                target_width - current
            ) * ratio

            self.validate_width(width)

            self.mechanism.setJoints(
                [width]
            )

            actual = self.current_width()
            if abs(actual - width) > self.config.width_tolerance:
                raise GripperMotionError(
                    f"Gripper step {step}: expected {width}, got {actual}"
                )
            self.check_current_collision(
                f"Gripper step {step}/{steps}"
            )

            time.sleep(
                self.config.step_delay
            )

        self.verify_width(target_width)

        elapsed = (
            time.perf_counter()
            - start_time
        )

        logger.info(
            "Finger movement completed "
            "in %.3f seconds",
            elapsed
        )

    # ==============================================
    # OPEN GRIPPER
    # ==============================================

    def open(self):
        """
        Open an empty gripper to 85 mm.
        """

        self.require_simulation_mode()

        self.require_empty_gripper()
        if self._contact_object is not None:
            raise GripperMotionError(
                "Contact exception still active; inspect interrupted grasp"
            )

        logger.info(
            "Opening gripper"
        )

        self.set_width(
            self.config.open_width
        )

        logger.info(
            "Gripper fully open"
        )

    # ==============================================
    # POSE COMPARISON
    # ==============================================

    @staticmethod
    def pose_errors(expected_pose, actual_pose):
        """
        Calculate translation and rotation errors.

        Returns:
            Position error in mm.
            Orientation error in degrees.
        """

        expected_xyz = expected_pose.Pos()
        actual_xyz = actual_pose.Pos()

        position_error = math.sqrt(
            sum(
                (a - b) ** 2

                for a, b in zip(
                    expected_xyz,
                    actual_xyz
                )
            )
        )

        relative_pose = (
            expected_pose.inv()
            * actual_pose
        )

        trace = sum(
            relative_pose[i, i]
            for i in range(3)
        )

        cosine = (
            trace - 1.0
        ) / 2.0

        if not (
            math.isfinite(position_error)
            and math.isfinite(cosine)
        ):

            raise GripperError(
                "Invalid pose data"
            )

        cosine = max(
            -1.0,
            min(1.0, cosine)
        )

        orientation_error = math.degrees(
            math.acos(cosine)
        )

        return (
            position_error,
            orientation_error
        )

    # ==============================================
    # GRASP GEOMETRY VALIDATION
    # ==============================================

    def validate_grasp_position(self, cube):
        """
        Verify that the calibrated TCP is located
        at the geometric center of the cube.

        The CAD model origin is the bottom corner.

        No fixed world coordinates are used.
        """

        if not cube.Valid():

            raise GraspError(
                "Invalid workpiece"
            )

        if cube.Type() != ITEM_TYPE_OBJECT:

            raise GraspError(
                "Expected an object item"
            )

        half_size = (
            self.config.cube_size / 2.0
        )

        cube_center_world = (
            cube.PoseAbs()
            * transl(
                half_size,
                half_size,
                half_size
            )
        ).Pos()

        tcp_world = (
            self.tcp.PoseAbs()
            * self.tcp.PoseTool()
        ).Pos()

        position_error = math.sqrt(
            sum(
                (actual - expected) ** 2

                for actual, expected in zip(
                    tcp_world,
                    cube_center_world
                )
            )
        )

        if not math.isfinite(position_error):

            raise GraspError(
                "Invalid grasp position data"
            )

        logger.info(
            "Cube geometric center: %s",
            cube_center_world
        )

        logger.info(
            "TCP world position: %s",
            tcp_world
        )

        logger.info(
            "Grasp position error: %.4f mm",
            position_error
        )

        if (
            position_error
            > self.config.grasp_position_tolerance
        ):

            raise GraspError(
                "TCP is not aligned "
                "with the cube center. "
                f"Error: {position_error:.4f} mm"
            )

        logger.info(
            "Grasp position validated"
        )

    # ==============================================
    # CLOSE AND ATTACH OBJECT
    # ==============================================

    def grasp(self, cube):
        """Close with full checking until the final narrow contact window."""
        self.require_simulation_mode()
        self.require_empty_gripper()
        self.verify_width(self.config.open_width)
        self.validate_grasp_position(cube)
        original_pose = cube.PoseAbs()

        # All finger/cube pairs are checked until the final 2 mm of width.
        self.configure_grasp_contacts(cube, enabled=True)
        self.check_current_collision("Before grasp")
        self.set_width(self.contact_clearance_width)
        self.validate_grasp_position(cube)
        logger.info("Entering intended finger contact window")
        self.configure_grasp_contacts(cube, enabled=False)
        self.set_width(self.config.grip_width)
        self.validate_grasp_position(cube)
        self.check_current_collision("Closed gripper before attachment")

        attached = self.tcp.AttachClosest(
            tolerance_mm=self.config.attachment_tolerance,
            list_objects=[cube]
        )
        if not attached.Valid() or not attached.equals(cube):
            raise GraspError("Attachment failed or wrong object attached")
        self._held_object = attached
        self.require_held_object(cube)
        position_error, orientation_error = self.pose_errors(
            original_pose, cube.PoseAbs()
        )
        if (position_error > self.config.grasp_position_tolerance or
                orientation_error > self.config.release_orientation_tolerance):
            raise GraspError("Object pose changed during attachment")
        # Reapply after reparenting to make the intended state explicit.
        self.configure_grasp_contacts(cube, enabled=False)
        self.check_current_collision("After attachment")
        logger.info("Object attached: %s", cube.Name())

    # ==============================================
    # RELEASE POSITION VALIDATION
    # ==============================================

    def validate_release_position(
        self,
        cube,
        destination
    ):
        """
        Validate cube pose relative to Place_Station.

        The destination frame represents the
        bottom corner of the correctly placed cube.

        Expected local pose:
            Translation = [0, 0, 0]
            Rotation = identity
        """

        expected_pose = destination.PoseAbs()

        actual_pose = cube.PoseAbs()

        position_error, orientation_error = (
            self.pose_errors(
                expected_pose,
                actual_pose
            )
        )

        logger.info(
            "Release position error: %.4f mm",
            position_error
        )

        logger.info(
            "Release orientation error: %.4f deg",
            orientation_error
        )

        if (
            position_error
            > self.config.release_position_tolerance
        ):

            raise ReleaseError(
                "Object is not at the correct "
                "destination position. "
                f"Error: {position_error:.4f} mm"
            )

        if (
            orientation_error
            > self.config.release_orientation_tolerance
        ):

            raise ReleaseError(
                "Object orientation does not "
                "match the destination frame. "
                f"Error: {orientation_error:.4f} deg"
            )

        logger.info(
            "Release geometry validated"
        )

    # ==============================================
    # CONTROLLED OBJECT RELEASE
    # ==============================================

    def release(self, destination):
        """Detach only the supported cube and restore finger checks early."""
        self.require_simulation_mode()
        if not destination.Valid() or destination.Type() != ITEM_TYPE_FRAME:
            raise ReleaseError("Destination must be a reference frame")
        cube = self.require_held_object()
        self.validate_release_position(cube, destination)
        self.check_current_collision("Before release")
        original_pose = cube.PoseAbs()
        # The table contact exception is managed by main.py.
        self.configure_grasp_contacts(cube, enabled=False)
        cube.setParentStatic(destination)
        if not cube.Parent().equals(destination):
            raise ReleaseError("Object release parent verification failed")
        self._held_object = None
        self.require_empty_gripper()
        position_error, orientation_error = self.pose_errors(
            original_pose, cube.PoseAbs()
        )
        if (position_error > self.config.grasp_position_tolerance or
                orientation_error > self.config.release_orientation_tolerance):
            raise ReleaseError("Object pose changed during release")
        # Open just enough to separate the pads, then restore both checks.
        self.configure_grasp_contacts(cube, enabled=False)
        self.set_width(self.contact_clearance_width)
        self.configure_grasp_contacts(cube, enabled=True)
        self.check_current_collision("Finger contacts restored")
        self.open()
        self.validate_release_position(cube, destination)
        self.check_current_collision("After release")
        logger.info("Released %s to %s", cube.Name(), destination.Name())

    # ==============================================
    # GRIPPER STATUS
    # ==============================================

    def status(self):
        """
        Return the current gripper status
        for diagnostics and logging.
        """

        objects = self.attached_objects()

        return {
            "mechanism":
                self.mechanism.Name(),

            "tcp":
                self.tcp.Name(),

            "width_mm":
                self.current_width(),

            "holding_object":
                bool(objects),

            "attached_objects": [
                item.Name()
                for item in objects
            ],

            "collision_monitoring":
                self.config.check_collisions
        }
