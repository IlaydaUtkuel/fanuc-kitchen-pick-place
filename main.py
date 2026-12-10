"""
FANUC Robotic Pick and Place
===========================

Table-relative industrial robot simulation.

Robot:
    FANUC LR Mate 200iD

Gripper:
    RobotiQ 2F-85

Simulation:
    RoboDK

Software architecture:
    main.py    - Process orchestration
    motion.py  - Robot motion control
    gripper.py - Gripper and object handling

Features:
    - Reference-based robot programming
    - Dynamic Cartesian target calculation
    - Station hierarchy validation
    - Initial object pose validation
    - Grasp target geometry validation
    - Inverse kinematics
    - Motion validation
    - Process state management
    - Exception handling
    - Execution time measurement
    - Logging
    - Initial motion test mode

This application is intended for simulation only.
"""

import logging
import math
import time

from enum import Enum, auto
from pathlib import Path

from robodk.robolink import (
    Robolink,
    ITEM_TYPE_ROBOT,
    ITEM_TYPE_FRAME,
    ITEM_TYPE_TOOL,
    ITEM_TYPE_OBJECT,
    ITEM_TYPE_TARGET,
    RUNMODE_SIMULATE,
    COLLISION_ON,
    COLLISION_OFF
)

from robodk.robomath import (
    Pose_2_Fanuc,
    transl,
    rotx
)

from motion import RobotMotion, MotionConfig
from gripper import GripperController


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

# True:
#     Execute initial motion test only.
#     No object attachment or transport.
#
# False:
#     Execute the complete pick and place cycle.
#
# Keep True until initial tests are successful.

# False runs the integrated full cycle; True runs only the open-tool test.
TEST_MODE = False

# Explicit opt-in: reset a correctly placed cube to Pick_Station while
# robot is at Home and gripper is open. Simulation scene reset, NOT motion.
RESET_FROM_PLACE = True

CONTACT_CLEARANCE = 2.0  # mm above the table
CONTACT_SPEED = 10.0    # mm/s for the short support-contact segments
EXPECTED_TCP = (0.0, 6.0, 140.101)  # flange-relative, visually adjusted
TABLE_OBJECT_NAME = "Table 1400x800x800mm"

SIMULATION_SPEED = 1.0

CUBE_SIZE = 50.0

POSITION_TOLERANCE = 0.1
ROTATION_TOLERANCE = 0.1

GRASP_POSITION_TOLERANCE = 0.5


# ==================================================
# 2. STATION CONFIGURATION
# ==================================================

ROBOT_NAME = "Fanuc LR Mate 200iD"
ROBOT_BASE_NAME = "Fanuc LR Mate 200iD Base"

TCP_NAME = "Gripper_TCP"

TABLE_FRAME_NAME = "Table_Frame"
PICK_FRAME_NAME = "Pick_Station"
PLACE_FRAME_NAME = "Place_Station"

CUBE_NAME = "Cube 50mm"

HOME_TARGET_NAME = "Home_Joint"
PICK_TARGET_NAME = "Pick"
PLACE_TARGET_NAME = "Place"

GRIPPER_NAME_PATTERN = "2f-85"


# ==================================================
# 3. LOGGING CONFIGURATION
# ==================================================

LOG_FILE = Path(__file__).with_name(
    "pick_place.log"
)

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | %(message)s"
    ),
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            LOG_FILE,
            encoding="utf-8"
        )
    ]
)

logger = logging.getLogger(__name__)


# ==================================================
# 4. CUSTOM EXCEPTIONS
# ==================================================

class StationValidationError(RuntimeError):
    """Invalid RoboDK station configuration."""


class ProcessError(RuntimeError):
    """Invalid process condition."""


# ==================================================
# 5. PROCESS STATES
# ==================================================

class State(Enum):

    INITIALIZATION = auto()
    VALIDATION = auto()
    RESET = auto()
    HOME = auto()
    APPROACH_PICK = auto()
    PICK = auto()
    GRASP = auto()
    LIFT = auto()
    TRANSFER = auto()
    PLACE = auto()
    RELEASE = auto()
    RETRACT = auto()
    RETURN_HOME = auto()
    TEST_COMPLETED = auto()
    COMPLETED = auto()
    ERROR = auto()


# ==================================================
# 6. STATION ITEM VALIDATION
# ==================================================

def get_item(rdk, name, item_type):
    """
    Retrieve a RoboDK station item.

    Exact name and item type must match.
    """

    item = rdk.Item(name, item_type)

    if not item.Valid():

        raise StationValidationError(
            f"Missing station item: {name}"
        )

    if item.Name() != name:

        raise StationValidationError(
            f"Expected item: {name}, "
            f"received: {item.Name()}"
        )

    if item.Type() != item_type:

        raise StationValidationError(
            f"Incorrect item type: {name}"
        )

    logger.info(
        "Station item found: %s",
        name
    )

    return item


def require_parent(item, expected_parent):
    """
    Verify the station hierarchy.
    """

    actual_parent = item.Parent()

    if not actual_parent.Valid():

        raise StationValidationError(
            f"Invalid parent of {item.Name()}"
        )

    if not actual_parent.equals(expected_parent):

        raise StationValidationError(
            f"{item.Name()} must be under "
            f"{expected_parent.Name()}. "
            f"Current parent: "
            f"{actual_parent.Name()}"
        )

    logger.info(
        "Hierarchy validated: %s -> %s",
        expected_parent.Name(),
        item.Name()
    )


# ==================================================
# 7. PICK AND PLACE CONTROLLER
# ==================================================

class PickAndPlaceController:

    def __init__(self):

        self.rdk = Robolink()

        if self.rdk.RunMode() != RUNMODE_SIMULATE:
            raise ProcessError("Select simulation mode before running")

        self.rdk.setSimulationSpeed(
            SIMULATION_SPEED
        )

        self.rdk.setCollisionActive(
            COLLISION_ON
        )

        self._payload_relative = None
        self.state = State.INITIALIZATION

        self.state_started = (
            time.perf_counter()
        )

        self.initialize_station()

    # ==============================================
    # STATION INITIALIZATION
    # ==============================================

    def initialize_station(self):

        logger.info(
            "Connecting to RoboDK station"
        )

        # ------------------------------------------
        # Robot and robot base
        # ------------------------------------------

        self.robot = get_item(
            self.rdk,
            ROBOT_NAME,
            ITEM_TYPE_ROBOT
        )

        self.robot_base = get_item(
            self.rdk,
            ROBOT_BASE_NAME,
            ITEM_TYPE_FRAME
        )

        # ------------------------------------------
        # Tool center point
        # ------------------------------------------

        self.tcp = get_item(
            self.rdk,
            TCP_NAME,
            ITEM_TYPE_TOOL
        )

        # ------------------------------------------
        # Reference coordinate systems
        # ------------------------------------------

        self.table = get_item(
            self.rdk,
            TABLE_FRAME_NAME,
            ITEM_TYPE_FRAME
        )

        self.table_object = get_item(self.rdk, TABLE_OBJECT_NAME, ITEM_TYPE_OBJECT)

        self.pick_frame = get_item(
            self.rdk,
            PICK_FRAME_NAME,
            ITEM_TYPE_FRAME
        )

        self.place_frame = get_item(
            self.rdk,
            PLACE_FRAME_NAME,
            ITEM_TYPE_FRAME
        )

        # ------------------------------------------
        # Workpiece
        # ------------------------------------------

        self.cube = get_item(
            self.rdk,
            CUBE_NAME,
            ITEM_TYPE_OBJECT
        )

        # ------------------------------------------
        # Robot motion targets
        # ------------------------------------------

        self.home_target = get_item(
            self.rdk,
            HOME_TARGET_NAME,
            ITEM_TYPE_TARGET
        )

        self.pick_target = get_item(
            self.rdk,
            PICK_TARGET_NAME,
            ITEM_TYPE_TARGET
        )

        self.place_target = get_item(
            self.rdk,
            PLACE_TARGET_NAME,
            ITEM_TYPE_TARGET
        )

        # ------------------------------------------
        # Identify gripper mechanism
        # ------------------------------------------

        mechanisms = [
            item
            for item in self.rdk.ItemList(
                ITEM_TYPE_ROBOT
            )
            if GRIPPER_NAME_PATTERN
            in item.Name().lower()
            and len(
                item.Joints().list()
            ) == 1
        ]

        if len(mechanisms) != 1:

            raise StationValidationError(
                "RobotiQ gripper mechanism "
                "not uniquely identified. "
                f"Found: {len(mechanisms)}"
            )

        self.gripper_mechanism = (
            mechanisms[0]
        )

        logger.info(
            "Gripper mechanism identified: %s",
            self.gripper_mechanism.Name()
        )

        # ------------------------------------------
        # Motion configuration
        # ------------------------------------------

        self.config = MotionConfig(
            linear_speed=100.0,
            joint_speed=20.0,
            approach_speed=40.0,
            transfer_speed=100.0,
            approach_height=100.0
        )

        # ------------------------------------------
        # Initialize software modules
        # ------------------------------------------

        self.motion = RobotMotion(
            self.rdk,
            self.robot,
            self.tcp,
            self.table,
            self.config
        )

        self.gripper = GripperController(
            self.gripper_mechanism,
            self.tcp
        )

        logger.info(
            "Station initialized successfully"
        )

    # ==============================================
    # STATE MANAGEMENT
    # ==============================================

    def transition(self, new_state):
        """
        Change process state and log duration.
        """

        now = time.perf_counter()

        duration = (
            now - self.state_started
        )

        logger.info(
            "%s -> %s | Previous state: %.3f s",
            self.state.name,
            new_state.name,
            duration
        )

        self.state = new_state
        self.state_started = now

    # ==============================================
    # FRAME HIERARCHY VALIDATION
    # ==============================================

    def validate_hierarchy(self, require_pick_cube=True):

        require_parent(
            self.robot_base,
            self.table
        )

        require_parent(
            self.robot,
            self.robot_base
        )

        require_parent(
            self.pick_frame,
            self.table
        )

        require_parent(
            self.place_frame,
            self.table
        )

        require_parent(
            self.home_target,
            self.table
        )

        require_parent(
            self.pick_target,
            self.pick_frame
        )

        require_parent(
            self.place_target,
            self.place_frame
        )

        require_parent(self.table_object, self.table)
        if require_pick_cube:
            require_parent(self.cube, self.pick_frame)

        require_parent(
            self.tcp,
            self.robot
        )

        logger.info(
            "Station hierarchy validated"
        )

    # ==============================================
    # FRAME ALIGNMENT VALIDATION
    # ==============================================

    def validate_station_frames(self):
        """
        Pick and Place frames must be aligned
        with the table reference system.

        X and Y coordinates are unrestricted.

        Z must be zero.

        All relative rotation angles must be zero.
        """

        for frame in [
            self.pick_frame,
            self.place_frame
        ]:

            pose = Pose_2_Fanuc(
                frame.Pose()
            )

            if not all(
                math.isfinite(v) for v in pose
            ):

                raise StationValidationError(
                    f"Invalid frame pose: "
                    f"{frame.Name()}"
                )

            z = pose[2]
            rotations = pose[3:]

            if abs(z) > POSITION_TOLERANCE:

                raise StationValidationError(
                    f"{frame.Name()} is not "
                    f"on the table surface. "
                    f"Relative Z = {z:.3f} mm"
                )

            if any(
                abs(angle) > ROTATION_TOLERANCE
                for angle in rotations
            ):

                raise StationValidationError(
                    f"{frame.Name()} is not "
                    f"aligned with Table_Frame. "
                    f"Rotations: {rotations}"
                )

            logger.info(
                "%s alignment validated | "
                "Local XYZ: %s",
                frame.Name(),
                pose[:3]
            )

    # ==============================================
    # TARGET TYPE VALIDATION
    # ==============================================

    def validate_target_types(self):

        if not self.home_target.isJointTarget():

            raise StationValidationError(
                "Home_Joint must be "
                "a joint target"
            )

        if self.pick_target.isJointTarget():

            raise StationValidationError(
                "Pick must be "
                "a Cartesian target"
            )

        if self.place_target.isJointTarget():

            raise StationValidationError(
                "Place must be "
                "a Cartesian target"
            )

        logger.info(
            "All target types validated"
        )

    # ==============================================
    # INITIAL CUBE POSITION VALIDATION
    # ==============================================

    def validate_cube_position(self):
        """
        Verify that the cube is located at the
        origin of Pick_Station.

        The CAD model origin is located at
        the bottom corner of the cube.

        Expected local pose:

            X = 0 mm
            Y = 0 mm
            Z = 0 mm

            W = 0 deg
            P = 0 deg
            R = 0 deg

        The cube follows Pick_Station when the
        reference system is moved.
        """

        require_parent(
            self.cube,
            self.pick_frame
        )

        cube_pose = Pose_2_Fanuc(
            self.cube.Pose()
        )

        if not all(
            math.isfinite(v)
            for v in cube_pose
        ):

            raise StationValidationError(
                "Cube pose contains invalid values"
            )

        position = cube_pose[:3]
        rotation = cube_pose[3:]

        position_valid = all(
            abs(value) <= POSITION_TOLERANCE
            for value in position
        )

        rotation_valid = all(
            abs(value) <= ROTATION_TOLERANCE
            for value in rotation
        )

        if not position_valid:

            raise StationValidationError(
                "Incorrect cube start position. "
                f"Expected XYZ: [0, 0, 0]. "
                f"Actual XYZ: {position}"
            )

        if not rotation_valid:

            raise StationValidationError(
                "Incorrect cube orientation. "
                f"Expected WPR: [0, 0, 0]. "
                f"Actual WPR: {rotation}"
            )

        logger.info(
            "Cube initial position validated"
        )

        logger.info(
            "Cube local pose: %s",
            cube_pose
        )

        logger.info(
            "Cube world position: %s",
            self.cube.PoseAbs().Pos()
        )

    # ==============================================
    # GRASP GEOMETRY VALIDATION
    # ==============================================

    def validate_grasp_geometry(self):
        """
        Verify that the Pick target corresponds
        to the geometric center of the cube.

        No hard-coded world coordinates are used.

        Cube model origin:
            Bottom corner of the cube.

        Geometric center:
            Half of the cube size along
            each local coordinate axis.
        """

        half_size = CUBE_SIZE / 2.0

        cube_center_world = (
            self.cube.PoseAbs()
            * transl(
                half_size,
                half_size,
                half_size
            )
        ).Pos()

        pick_world = (
            self.pick_target.PoseAbs().Pos()
        )

        grasp_error = math.sqrt(
            sum(
                (actual - expected) ** 2

                for actual, expected in zip(
                    pick_world,
                    cube_center_world
                )
            )
        )

        if not math.isfinite(grasp_error):

            raise StationValidationError(
                "Invalid grasp geometry"
            )

        logger.info(
            "Cube geometric center: %s",
            cube_center_world
        )

        logger.info(
            "Pick TCP world position: %s",
            pick_world
        )

        logger.info(
            "Grasp position error: %.4f mm",
            grasp_error
        )

        if grasp_error > GRASP_POSITION_TOLERANCE:

            raise StationValidationError(
                "Pick target does not match "
                "the cube center. "
                f"Position error: "
                f"{grasp_error:.4f} mm"
            )

        logger.info(
            "Pick grasp geometry validated"
        )

    # ==============================================
    # COMPLETE STATION VALIDATION
    # ==============================================

    def validate_tcp_calibration(self):
        expected = transl(*EXPECTED_TCP)
        position, orientation = self.gripper.pose_errors(expected, self.tcp.PoseTool())
        if position > POSITION_TOLERANCE or orientation > ROTATION_TOLERANCE:
            raise StationValidationError(
                f"TCP calibration changed: {position:.4f} mm, {orientation:.4f} deg"
            )

    def validate_target_geometry(self):
        """Both targets must use the same cube-centred downward TCP pose."""
        half = CUBE_SIZE / 2.0
        expected = transl(half, half, half) * rotx(math.pi)
        for target, frame in ((self.pick_target, self.pick_frame),
                              (self.place_target, self.place_frame)):
            actual = frame.PoseAbs().inv() * target.PoseAbs()
            self.motion.assert_pose(expected, actual, target.Name())
        if not 0 < CONTACT_CLEARANCE < self.config.approach_height:
            raise StationValidationError("Invalid contact clearance")
        if CONTACT_CLEARANCE <= self.config.position_tolerance:
            raise StationValidationError("Contact clearance too small")

    def set_pair(self, first, second, id1, id2, enabled, label):
        self.motion.require_simulation_mode()
        state = COLLISION_ON if enabled else COLLISION_OFF
        logger.info("Collision pair %s: %s", label, "ON" if enabled else "OFF")
        if self.rdk.setCollisionActivePair(state, first, second, id1, id2) != 1:
            raise ProcessError(f"Could not set collision pair {label}")

    def configure_cube_table_contact(self, enabled):
        self.set_pair(self.cube, self.table_object, 0, 0, enabled, "Cube/Table")

    def configure_external_checks(self):
        """Explicitly enable relevant external checks for the known model.

        Preserve the existing internal mechanism and mounting exclusions.
        The mounted FANUC base (J0) / table contact is left unchanged.
        """
        for link in range(7):
            self.set_pair(self.cube, self.robot, 0, link, True, f"Cube/FANUC J{link}")
            if link:
                self.set_pair(self.table_object, self.robot, 0, link, True,
                              f"Table/FANUC J{link}")
        for link in range(9):
            self.set_pair(self.cube, self.gripper_mechanism, 0, link, True,
                          f"Cube/Gripper J{link}")
            self.set_pair(self.table_object, self.gripper_mechanism, 0, link, True,
                          f"Table/Gripper J{link}")
        self.gripper.configure_grasp_contacts(self.cube, enabled=True)

    def assert_cube_world(self, expected, label):
        errors = self.motion.assert_pose(expected, self.cube.PoseAbs(), label)
        logger.info("%s: %.4f mm / %.4f deg", label, *errors)
        return errors

    def reset_from_place(self):
        """Explicit simulation-only reset from a validated final state.

        Repositions the scene object; no robot movement or physical return.
        Never resets an attached object or recovers automatically from errors.
        """
        self.transition(State.RESET)
        require_parent(self.cube, self.place_frame)
        self.assert_cube_world(self.place_frame.PoseAbs(), "Reset source cube pose")
        self.gripper.require_empty_gripper()
        self.gripper.verify_width(self.gripper.config.open_width)
        self.motion.verify_joint_position(self.home_target.Joints().list(), "Reset Home")
        self.motion.check_current_collision("Before reset")
        logger.warning("EXPLICIT SIMULATION RESET: Place_Station -> Pick_Station")
        self.cube.setParentStatic(self.pick_frame)
        self.cube.setPose(transl(0, 0, 0))
        require_parent(self.cube, self.pick_frame)
        self.validate_cube_position()
        self.motion.check_current_collision("After reset")

    def prepare_cycle(self):
        """Normalize only the known contact pairs at a stationary valid start."""
        self.validate_hierarchy(require_pick_cube=False)
        self.validate_station_frames()
        self.validate_target_types()
        self.validate_tcp_calibration()
        self.validate_target_geometry()
        self.gripper.require_empty_gripper()
        self.gripper.verify_width(self.gripper.config.open_width)
        self.motion.verify_joint_position(self.home_target.Joints().list(), "Cycle start Home")
        parent = self.cube.Parent()
        if parent.equals(self.pick_frame):
            self.validate_cube_position()
        elif parent.equals(self.place_frame) and RESET_FROM_PLACE:
            self.assert_cube_world(self.place_frame.PoseAbs(), "Placed cube before reset")
        elif parent.equals(self.place_frame):
            raise ProcessError("Cube is at Place_Station. Set RESET_FROM_PLACE = True for explicit simulation reset.")
        else:
            raise ProcessError("Invalid cube parent; no automatic recovery")
        # Intended support contact only for a verified cube on the table.
        self.configure_cube_table_contact(False)
        self.configure_external_checks()
        self.motion.check_current_collision("Initial active collision checks")
        if parent.equals(self.place_frame):
            self.reset_from_place()
        self.validate_station()
        self.calculate_targets()

    def verify_payload(self, label):
        self.gripper.require_held_object(self.cube)
        if self._payload_relative is None:
            raise ProcessError("Missing payload reference pose")
        predicted = self.motion.tcp_world_pose() * self._payload_relative
        return self.assert_cube_world(predicted, label)

    def predict_cube_at_tcp(self, table_pose):
        if self._payload_relative is None:
            raise ProcessError("Missing payload reference pose")
        return self.motion.table_to_world(table_pose) * self._payload_relative

    def validate_support_height(self, expected_height, label):
        # Valid only for this known cube CAD model, origin at its bottom corner.
        cube_table = self.motion.world_to_table(self.cube.PoseAbs())
        z = cube_table.Pos()[2]
        if not math.isfinite(z) or abs(z - expected_height) > self.config.position_tolerance:
            raise ProcessError(f"{label}: Cube bottom Z={z:.4f}, expected {expected_height}")
        return z

    def validate_station(self):

        self.transition(State.VALIDATION)

        self.validate_hierarchy()

        self.validate_station_frames()

        self.validate_target_types()

        self.validate_cube_position()

        self.validate_grasp_geometry()
        self.validate_tcp_calibration()
        self.validate_target_geometry()

        logger.info(
            "ALL STATION VALIDATIONS PASSED"
        )

    # ==============================================
    # DYNAMIC TARGET GENERATION
    # ==============================================

    def calculate_targets(self):
        """
        Read Cartesian targets from RoboDK.

        Calculate approach and retract positions
        relative to the table coordinate system.
        """

        self.motion.refresh_reference()

        # Read joint-based home target.

        self.home_joints = (
            self.home_target.Joints().list()
        )

        self.motion.validate_joints(
            self.home_joints
        )

        # Read Cartesian target poses.

        self.pick_pose = (
            self.motion.target_pose(
                self.pick_target
            )
        )

        self.place_pose = (
            self.motion.target_pose(
                self.place_target
            )
        )

        # Calculate approach poses.

        self.approach_pick = (
            self.motion.approach_pose(
                self.pick_pose
            )
        )

        self.approach_place = (
            self.motion.approach_pose(
                self.place_pose
            )
        )

        # ------------------------------------------
        # Preliminary kinematic validation
        # ------------------------------------------

        seed = self.home_joints

        targets = [
            (
                "Approach Pick",
                self.approach_pick
            ),
            (
                "Pick",
                self.pick_pose
            )
        ]

        # In test mode only the pick path
        # will be executed.

        if not TEST_MODE:

            targets.extend([
                (
                    "Approach Place",
                    self.approach_place
                ),
                (
                    "Place",
                    self.place_pose
                )
            ])

        for name, pose in targets:

            seed = self.motion.solve_ik(
                pose,
                seed
            )

            logger.info(
                "%s is reachable | Table XYZ: %s",
                name,
                pose.Pos()
            )

            logger.info(
                "%s joint solution: %s",
                name,
                [
                    round(q, 3)
                    for q in seed
                ]
            )

        logger.info(
            "Dynamic targets calculated"
        )

    # ==============================================
    # HOME MOVEMENT
    # ==============================================

    def move_home(self):

        self.transition(State.HOME)

        self.gripper.open()

        self.motion.move_joints(
            self.home_joints,
            label="MoveJ Home"
        )

        logger.info(
            "Home position reached"
        )

    # ==============================================
    # APPROACH PICK MOVEMENT
    # ==============================================

    def move_to_pick(self):

        self.transition(
            State.APPROACH_PICK
        )

        self.motion.move_joint(
            self.approach_pick,
            label="MoveJ Approach Pick"
        )

        self.transition(State.PICK)

        self.motion.approach(
            self.pick_pose,
            label="MoveL Pick"
        )

        logger.info(
            "Pick position reached"
        )

    # ==============================================
    # GRASP AND LIFT
    # ==============================================

    def pick(self):
        self.move_to_pick()
        self.transition(State.GRASP)
        self.gripper.grasp(self.cube)
        self._payload_relative = (
            self.motion.tcp_world_pose().inv() * self.cube.PoseAbs()
        )
        self.verify_payload("After grasp")
        self.validate_support_height(0.0, "Before lift")

        self.transition(State.LIFT)
        # Cube/table check is off only for the initial support-contact zone.
        first_lift = self.motion.offset_pose(self.pick_pose, dz=CONTACT_CLEARANCE)
        self.motion.move_linear(first_lift, label="MoveL Lift Clearance",
                                speed=CONTACT_SPEED, test_step=self.config.contact_test_step)
        self.verify_payload("Initial lift")
        self.validate_support_height(CONTACT_CLEARANCE, "Lift clearance")
        self.configure_cube_table_contact(True)
        self.motion.check_current_collision("Cube clear of table")
        self.motion.retract(self.approach_pick)
        self.verify_payload("Full lift")
        self.validate_support_height(self.config.approach_height, "Full lift")

    # ==============================================
    # TRANSFER PROCESS
    # ==============================================

    def transfer(self):
        self.transition(State.TRANSFER)
        self.verify_payload("Before transfer")
        self.validate_support_height(self.config.approach_height, "Transfer start")
        self.configure_cube_table_contact(True)
        _, angle = self.motion.pose_errors(self.approach_pick, self.approach_place)
        if (angle > self.config.orientation_tolerance or
            abs(self.approach_pick.Pos()[2] - self.approach_place.Pos()[2]) > self.config.position_tolerance):
            raise ProcessError("Transfer must maintain height and orientation")
        distance = math.dist(self.approach_pick.Pos(), self.approach_place.Pos())
        logger.info("Linear transfer distance: %.4f mm", distance)
        self.motion.transfer(self.approach_place)
        self.verify_payload("After transfer")
        self.validate_support_height(self.config.approach_height, "Transfer end")

    # ==============================================
    # PLACE PROCESS
    # ==============================================

    def place(self):
        self.transition(State.PLACE)
        self.verify_payload("Before placement")
        destination = self.place_frame.PoseAbs()
        self.motion.assert_pose(destination, self.predict_cube_at_tcp(self.place_pose),
                                "Predicted final cube pose")
        self.configure_cube_table_contact(True)
        pre_place = self.motion.offset_pose(self.place_pose, dz=CONTACT_CLEARANCE)
        self.motion.approach(pre_place, label="MoveL Pre-Place")
        self.verify_payload("Pre-place")
        self.validate_support_height(CONTACT_CLEARANCE, "Pre-place clearance")
        self.assert_cube_world(self.predict_cube_at_tcp(pre_place), "Pre-place cube pose")

        # Only the last 2 mm allow the intended support contact.
        self.configure_cube_table_contact(False)
        self.motion.move_linear(self.place_pose, label="MoveL Final Place",
                                speed=CONTACT_SPEED, test_step=self.config.contact_test_step)
        self.verify_payload("Final place")
        self.assert_cube_world(destination, "Placed cube before release")
        self.validate_support_height(0.0, "Final support contact")

        self.transition(State.RELEASE)
        self.gripper.release(self.place_frame)
        self._payload_relative = None
        require_parent(self.cube, self.place_frame)
        self.assert_cube_world(destination, "Released cube")

        self.transition(State.RETRACT)
        self.motion.retract(self.approach_place)
        self.assert_cube_world(destination, "Cube after retract")

    # ==============================================
    # RETURN HOME
    # ==============================================

    def return_home(self):

        self.transition(
            State.RETURN_HOME
        )

        self.motion.move_joints(
            self.home_joints,
            label="MoveJ Return Home"
        )

        logger.info(
            "Robot returned to Home"
        )

    # ==============================================
    # INITIAL MOTION TEST
    # ==============================================

    def run_initial_test(self):
        """Open-gripper motion test, stopping at Pick without grasping."""
        self.prepare_cycle()
        start = time.perf_counter()
        self.move_home()
        self.move_to_pick()
        self.validate_cube_position()
        self.gripper.require_empty_gripper()
        self.gripper.verify_width(self.gripper.config.open_width)
        position, orientation = self.motion.assert_pose(
            self.pick_target.PoseAbs(), self.motion.tcp_world_pose(), "Final TCP")
        self.transition(State.TEST_COMPLETED)
        elapsed = time.perf_counter() - start
        self.rdk.ShowMessage(
            "INITIAL MOTION TEST SUCCESSFUL\n\n"
            f"TCP error: {position:.4f} mm / {orientation:.4f} deg\n"
            f"Execution time: {elapsed:.2f} s\n"
            "Gripper: OPEN; Cube: NOT ATTACHED\nRobot stopped at Pick."
        )

    # ==============================================
    # COMPLETE PICK AND PLACE CYCLE
    # ==============================================

    def run_full_cycle(self):
        """One validated forward cycle, excluding optional scene reset time."""
        self.prepare_cycle()
        start = time.perf_counter()
        self.move_home()
        self.pick()
        self.transfer()
        self.place()
        self.return_home()
        require_parent(self.cube, self.place_frame)
        self.gripper.require_empty_gripper()
        self.gripper.verify_width(self.gripper.config.open_width)
        self.motion.verify_joint_position(self.home_joints, "Final Home")
        position, orientation = self.assert_cube_world(self.place_frame.PoseAbs(), "Final cube pose")
        self.motion.check_current_collision("Final configuration")
        self.transition(State.COMPLETED)
        elapsed = time.perf_counter() - start
        logger.info("PICK AND PLACE COMPLETED | %.2f s | %.4f mm | %.4f deg",
                    elapsed, position, orientation)
        self.rdk.ShowMessage(
            "PICK AND PLACE COMPLETED\n\n"
            "Pick / Grasp / Lift: OK\nTransfer: OK\n"
            "Place / Release / Retract: OK\nReturn Home: OK\n"
            "Finger contact checks restored: OK\nActive collision checks: OK\n\n"
            f"Final cube position error: {position:.4f} mm\n"
            f"Final cube orientation error: {orientation:.4f} deg\n"
            f"Cycle time (without reset): {elapsed:.2f} s\n\n"
            "Gripper: OPEN (85 mm)\nCube parent: Place_Station\nRobot: Home_Joint"
        )

    # ==============================================
    # CENTRAL PROCESS EXECUTION
    # ==============================================

    def run(self):

        try:

            if TEST_MODE:

                logger.info(
                    "Application mode: "
                    "INITIAL MOTION TEST"
                )

                self.run_initial_test()

            else:

                logger.info(
                    "Application mode: "
                    "FULL PICK AND PLACE"
                )

                self.run_full_cycle()

        except Exception as error:

            failed_state = self.state.name

            self.transition(State.ERROR)

            logger.exception(
                "Process failed in state: %s",
                failed_state
            )

            # Do not release a suspended object.
            # Do not execute automatic recovery.
            # Preserve the last contact configuration: do not re-enable
            # touching pairs blindly while the payload may be attached.
            # No automatic motion, reset, release or collision-limit change.
            # Do not expand robot joint limits.

            self.rdk.ShowMessage(
                "PROCESS ABORTED\n\n"
                f"Failed state: {failed_state}\n\n"
                f"Error:\n{error}\n\n"
                "No automatic recovery executed.\n"
                "Contact exceptions may still be active.\n"
                "Inspect the simulation and log file before any restart."
            )

            raise


# ==================================================
# 8. APPLICATION ENTRY POINT
# ==================================================

def main():

    logger.info("=" * 50)

    logger.info(
        "Starting FANUC Robotic Pick and Place"
    )

    logger.info(
        "Simulation only"
    )

    logger.info(
        "Test mode: %s",
        TEST_MODE
    )

    logger.info(
        "Log file: %s",
        LOG_FILE
    )

    controller = PickAndPlaceController()

    controller.run()


if __name__ == "__main__":

    try:

        main()

    except Exception:

        logger.exception(
            "Application aborted"
        )

        raise
