#!/usr/bin/env python3
import threading
import cv2
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
from control_msgs.action import GripperCommand
import numpy as np
from helpers.robot_motion import ArmMover, wait_for
import time
from rclpy.callback_groups import ReentrantCallbackGroup

from rclpy.action import ActionClient

from scipy.spatial.transform import Rotation
import math

from screw_sorting_interfaces.action import Relocalize, GraspScrew
from screw_sorting_interfaces.srv import GetLocations

# ROBOT CONFIGURATION

arm_group = "arm"
base_frame = "base_link"
ee_link = "end_effector_link"

gripper_action = "/gen3_lite_2f_gripper_controller/gripper_cmd"

def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi
# WAYPOINTS
# Format: x, y, z, qx, qy, qz, qw
# Position in meters, orientation in quaternion.

waypoints = {
    "phase2_home" : (0.3, 0.06, 0.4, 1.0, 0.0, 0.0, 0.0),
    "phase2_floor" : (0.3, 0.06, 0.1142, 1.0, 0.0, 0.0, 0.0),
    "phase2_alt_home" : (0.3, -0.08, 0.4, 1.0, 0.0, 0.0, 0.0),
    "phase2_approach_home": (0.3, -0.08, 0.14, 0.93, -0.00049556, -0.35764, -0.0028456),
    "phase2_dump_home" : (0.3, -0.08, 0.10, -0.05475, 0.93174, 0.02396, -0.35818),
    "phase2_scoop_home" : (0.4, -0.08, 0.16, 0.93, -0.00049556, -0.35764, -0.0028456),
    "phase_scoop_lower" : (0.47, -0.08, 0.14, 1.0, 0.0, 0.0, 0.0),
    "phase2_scoop_exit" : (0.47, -0.08, 0.25, 1.0, 0.0, 0.0, 0.0)

    # "bin_location_guess" : (-0.2, -0.3, 0.3, 1.0, 0.0, 0.0, 0.0)
}


# MOTION PLANNING CONFIGURATION

# Each waypoint can use either:
#   "cartesian"  - Straight-line end-effector movement
#   "rrtconnect" - General collision-aware motion planning

waypoint_motion = {

    "phase2_home": "rrtconnect",
    "phase2_floor": "rrtconnect",
    "screwattempt" : "rrtconnect",
    # "bin_location_guess": "rrtconnect"

}


# PHASE 2 NODE

class Phase_2(Node):

    def __init__(self):

        super().__init__("phase_2")

        self.motion_client_group = ReentrantCallbackGroup()


        # MoveIt motion planning
        self.arm_mover = ArmMover(
            self,
            group="arm",
            ee_link="end_effector_link",
            base_frame="base_link",
            speed = 1.0,
            motion="cartesian",
            cartesian_fallback=False,
            callback_group=self.motion_client_group
        )

        # Gripper action client
        self.gripper_client = ActionClient(
            self,
            GripperCommand,
            '/gen3_lite_2f_gripper_controller/gripper_cmd',
            callback_group=self.motion_client_group
        )

        # Localization action client
        self.localization_client = ActionClient(
            self,
            Relocalize,
            '/localization/relocalize'
        )

        # Localization service client
        self.get_locations_client = self.create_client(
            GetLocations,
            '/localization/get_locations'
        )

        self.grasp_client = ActionClient(
            self,
            GraspScrew,
            '/grasp_screw',
            callback_group=self.motion_client_group
        )
        self.grasp_in_progress = False
        self.grasp_goal_handle = None
        self.last_cluster_id = -1

        self.state = "UNLOCALIZED"
        # self.state = "PHASE1_SCOOPRETURN"
        # self.state = "PHASE1_BUCKETDEPOSITAPPROACH"

        self.localization_in_progress = False
        self.localization_goal_handle = None
        self.object_transforms = {}
        self.feature_transforms = {}

        self.get_logger().info(
            "Phase 2 control initialized!"
        )

        self.grasp_attempts = 0
        self.max_grasp_attempts = 5

        self.grasp_in_progress = False
        self.grasp_goal_handle = None

        self.create_timer(0.1, self.control_loop)

    #Localization
    def start_localization(self, target_ids):
        if self.state != "UNLOCALIZED":
            return

        self.state = "LOCALIZING"
        if not self.localization_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("Localization action server unavailable")
            return
        self.localization_in_progress = True
        goal = Relocalize.Goal()
        goal.mode = Relocalize.Goal.SELECTIVE
        goal.target_ids = target_ids

        self.get_logger().info(
            f"Starting localization for: {target_ids}"
        )

        future = self.localization_client.send_goal_async(
            goal,
            feedback_callback=self.localization_feedback_callback
        )

        future.add_done_callback(
            self.localization_goal_response_callback
        ) 
    def localization_feedback_callback(self, feedback_msg):

        feedback = feedback_msg.feedback

        self.get_logger().info(
            f"Localizing {feedback.current_target}: "
            f"{feedback.targets_completed} completed, "
            f"{feedback.targets_remaining} remaining"
        )
    def localization_goal_response_callback(self, future):

        self.localization_goal_handle = future.result()

        if not self.localization_goal_handle.accepted:
            self.get_logger().error("Localization goal rejected")
            return

        self.get_logger().info("Localization goal accepted")

        result_future = self.localization_goal_handle.get_result_async()

        result_future.add_done_callback(
            self.localization_result_callback
        )
    def localization_result_callback(self, future):

        try:
            action_result = future.result()
            result = action_result.result

        except Exception as e:
            self.get_logger().error(
                f"Localization action failed: {e}"
            )
            self.state = "ERROR"
            self.localization_in_progress = False
            return

        self.get_logger().info(result.message)

        if not result.success:
            self.get_logger().error(
                f"Localization failed: {result.failed_ids}"
            )
            self.state = "ERROR"
            self.localization_in_progress = False
            return

        self.get_logger().info(
            f"Localized objects: {result.localized_ids}"
        )

        self.request_object_locations(result.localized_ids)
    def request_object_locations(self, object_ids, next_state="PHASE1"):

        if not self.get_locations_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("GetLocations service unavailable")
            self.state = "ERROR"
            return

        request = GetLocations.Request()

        request.object_ids = object_ids
        request.get_all = False

        future = self.get_locations_client.call_async(request)

        future.add_done_callback(
            lambda f: self.object_locations_callback(f, next_state)
        )
    def object_locations_callback(self, future, next_state="PHASE1"):

        try:
            response = future.result()

        except Exception as e:
            self.get_logger().error(
                f"Failed to retrieve object locations: {e}"
            )
            self.state = "ERROR"
            return

        if not response.success:
            self.get_logger().error(
                "Failed to retrieve localized transforms"
            )
            self.state = "ERROR"
            return

        # Update object transforms
        self.object_transforms.update({
            object_id: transform
            for object_id, transform in zip(
                response.object_ids,
                response.object_transforms
            )
        })

        # Update feature transforms
        self.feature_transforms.update({
            frame_id: transform
            for frame_id, transform in zip(
                response.frame_ids,
                response.feature_transforms
            )
        })

        self.get_logger().info(
            f"Refreshed {len(response.object_ids)} objects "
            f"and {len(response.frame_ids)} feature transforms"
        )

        self.state = next_state
    # Movement
    def start_grasp(self, screw_id=-1):

        if self.grasp_in_progress:
            return False

        if not self.grasp_client.server_is_ready():
            self.get_logger().error(
                'Grasp action server not available'
            )
            return False

        goal = GraspScrew.Goal()
        goal.screw_id = int(screw_id)

        self.grasp_in_progress = True
        self.grasp_attempts += 1

        self.state = "PHASE2_GRASPING"

        self.get_logger().info(
            f'Grasp attempt {self.grasp_attempts}/'
            f'{self.max_grasp_attempts}'
        )

        future = self.grasp_client.send_goal_async(
            goal,
            feedback_callback=self.grasp_feedback_callback
        )

        future.add_done_callback(
            self.grasp_goal_response_callback
        )

        return True

    def grasp_goal_response_callback(self, future):
        try:
            goal_handle = future.result()
        except Exception as e:
            self.get_logger().error(f'Failed to send grasp goal: {e}')
            self.grasp_in_progress = False
            self.state = "ERROR"
            return

        if not goal_handle.accepted:
            self.get_logger().error('Grasp goal rejected')
            self.grasp_in_progress = False

            if self.grasp_attempts < self.max_grasp_attempts:
                self.state = "PHASE2_SELECT"
            else:
                self.state = "ERROR"

            return

        self.grasp_goal_handle = goal_handle
        self.get_logger().info('Grasp goal accepted')

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.grasp_result_callback)
    def grasp_feedback_callback(self, feedback_msg):
        feedback = feedback_msg.feedback

        self.get_logger().info(
            f'Grasp state: {feedback.current_state}'
        )
    def grasp_result_callback(self, future):

        self.grasp_in_progress = False

        try:
            action_result = future.result()
            result = action_result.result

        except Exception as e:

            self.get_logger().error(
                f'Grasp action failed: {e}'
            )

            result = None

        if result is not None and result.success:

            self.get_logger().info(
                'Grasp successful!'
            )

            # Reset attempts for the next screw
            self.grasp_attempts = 0
            self.last_cluster_id = int(result.cluster_id)
            self.get_logger().info(f'Grasped screw belongs to cluster {self.last_cluster_id}')
            self.state = "DEPOSIT"

        else:

            self.get_logger().warning(
                f'Grasp attempt {self.grasp_attempts} failed'
            )

            if self.grasp_attempts < self.max_grasp_attempts:

                self.get_logger().info(
                    'Returning to home before retrying'
                )

                # Return to a known observation position
                if not self.move("phase2_alt_home"):
                    self.get_logger().error(
                        "Failed to return to home after grasp failure"
                    )
                    self.state = "ERROR"
                    return

                self.state = "PHASE2_SELECT"

            else:
                self.get_logger().error(
                    'Maximum grasp attempts exceeded'
                )
                self.state = "UNLOCALIZED"
                
    def move(self, target, motionPlanner='cartesian'):

        # Case 1: Named waypoint from dictionary
        if isinstance(target, str):

            if target not in waypoints:
                self.get_logger().error(
                    f"Waypoint '{target}' does not exist!"
                )
                return False

            pose = waypoints[target]
            motion = waypoint_motion.get(target, "cartesian")
            label = target

        # Case 2: Direct pose (position + quaternion)
        else:

            if len(target) != 7:
                self.get_logger().error(
                    "Pose must contain 7 values: (x, y, z, qw, qx, qy, qz)"
                )
                return False

            pose = tuple(target)
            motion = motionPlanner
            label = "custom pose"

        self.get_logger().info(f"Moving to {label}: {pose}")
        self.get_logger().info(f"Using {motion} motion planning")

        success = self.arm_mover.move_to(
            pose,
            motion=motion,
            cartesian_fallback=False
        )

        if not success:
            self.get_logger().error(f"Failed to reach {label}")
            return False

        self.get_logger().info(f"Reached {label}!")
        return True
    def gripper(self, position):

        if not self.gripper_client.wait_for_server(
            timeout_sec=5.0
        ):

            self.get_logger().error(
                "Gripper action server unavailable."
            )

            return False

        goal = GripperCommand.Goal()

        goal.command.position = position
        goal.command.max_effort = 50.0

        future = self.gripper_client.send_goal_async(goal)

        goal_handle = wait_for(
            future,
            timeout=10.0
        )

        if goal_handle is None or not goal_handle.accepted:

            self.get_logger().error(
                "Gripper command rejected."
            )

            return False

        result_future = goal_handle.get_result_async()

        result = wait_for(
            result_future,
            timeout=30.0
        )

        if result is None:

            self.get_logger().error(
                "Gripper action timed out."
            )

            return False

        if not result.result.reached_goal:

            self.get_logger().error(
                "Gripper failed to reach commanded position."
            )

            return False

        self.get_logger().info(
            f"Gripper reached position {position}"
        )

        return True

    # Control loop
    def control_loop(self):
        """
        1. Localize all objects
        2. Phase 1 (To be developed still)
        3. Identify screws on the table and choose target
        4. Plan and execute grasp
        5. Deposit screw into appropriate bin
        6. Go to step 3 and repeat until table is empty
        7. Go to step 2 and repeat until bucket is empty
        """

        #1
        if self.state == "UNLOCALIZED":
            self.grasp_attempts = 0
            self.start_localization(['bin', 'bucket', 'scoop'])

        elif self.state == "PHASE1":

            self.get_logger().info(self.state)

            tf = self.feature_transforms['scoop_grasp'].transform
            self.get_logger().info(f"Rotation: {tf.rotation}")
            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.2,
                1.0,
                0.0,
                0.0,
                0.0
            )
            if not self.gripper(0.4):
                self.state = "ERROR"
                return
            if not self.move(waypoint):
                self.state = "ERROR"
                return
            self.state = "PHASE1_SCOOP_REFRESH"
        elif self.state == "PHASE1_SCOOP_REFRESH":
            self.get_logger().info(self.state)

            self.get_logger().info("Refreshing scoop TF...")
            self.state = "PHASE1_SCOOP_REFRESHING"
            self.request_object_locations(
                ['scoop'],
                next_state="PHASE1_SCOOP_ROTATION"
            )

            return
        elif self.state == "PHASE1_SCOOP_ROTATION":
            self.get_logger().info(self.state)

            tf = self.feature_transforms['scoop_grasp'].transform
            self.get_logger().info(f"Rotation: {tf.rotation}")

            # Extract yaw from TF
            q_down = Rotation.from_quat([1.0, 0.0, 0.0, 0.0])

            # Extract desired rotation angle from TF
            q_tf = Rotation.from_quat([
                tf.rotation.x,
                tf.rotation.y,
                tf.rotation.z,
                tf.rotation.w
            ])

            yaw = q_tf.as_euler('xyz')[2]
            yaw = wrap_pi(yaw+np.pi)
            # Apply twist around arm's local X axis
            q_twist = Rotation.from_euler('z', yaw)

            # q_final = q_down * q_twist
            q_final = q_twist * q_down


            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.2,
                *q_final.as_quat()
            )
            if not self.move(waypoint):
                self.state = "ERROR"
                return
            self.state = "PHASE1_SCOOP_GRASP"
        elif self.state == "PHASE1_SCOOP_GRASP":
            self.get_logger().info(self.state)

            tf = self.feature_transforms['scoop_grasp'].transform
            self.get_logger().info(f"Rotation: {tf.rotation}")

            # Extract yaw from TF
            q_down = Rotation.from_quat([1.0, 0.0, 0.0, 0.0])

            # Extract desired rotation angle from TF
            q_tf = Rotation.from_quat([
                tf.rotation.x,
                tf.rotation.y,
                tf.rotation.z,
                tf.rotation.w
            ])

            yaw = q_tf.as_euler('xyz')[2]
            yaw = wrap_pi(yaw+np.pi)
            # Apply twist around arm's local X axis
            q_twist = Rotation.from_euler('z', yaw)

            # q_final = q_down * q_twist
            q_final = q_twist * q_down


            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.135,
                *q_final.as_quat()
            )
            if not self.move(waypoint):
                self.state = "ERROR"
                return
            if not self.gripper(0.5):
                self.state = "ERROR"
                return
            self.state = "PHASE1_SCOOP_LIFT"
        elif self.state == "PHASE1_SCOOP_LIFT":
            self.get_logger().info(self.state)

            tf = self.feature_transforms['scoop_grasp'].transform

            q_down = Rotation.from_quat([1.0, 0.0, 0.0, 0.0])

            # Extract desired rotation angle from TF
            q_tf = Rotation.from_quat([
                tf.rotation.x,
                tf.rotation.y,
                tf.rotation.z,
                tf.rotation.w
            ])

            yaw = q_tf.as_euler('xyz')[2]
            yaw = wrap_pi(yaw+np.pi)

            # Apply twist around arm's local X axis
            q_twist = Rotation.from_euler('z', yaw)

            # q_final = q_down * q_twist
            q_final = q_twist * q_down


            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.215,
                *q_final.as_quat()
            )
            
            if not self.move(waypoint):
                self.state = "ERROR"
                return

            self.state = "PHASE1_BUCKETAPPROACH"
        elif self.state == "PHASE1_BUCKETAPPROACH":
            self.get_logger().info(self.state)
            tf = self.feature_transforms['bucket_approach'].transform

            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.25,
                1.0,
                0.0,
                0.0,
                0.0
            )
            if not self.move(waypoint):
                self.state = "ERROR"
                return
            self.state = "PHASE1_BUCKETDROP"
        elif self.state == "PHASE1_BUCKETAPPROACH":
            self.get_logger().info(self.state)

            tf = self.feature_transforms['bucket_approach'].transform

            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.25,
                1.0,
                0.0,
                0.0,
                0.0
            )
            if not self.move(waypoint):
                self.state = "ERROR"
                return
            self.state = "PHASE1_BUCKETDROP"

        elif self.state == "PHASE1_BUCKETDROP":
            self.get_logger().info(self.state)

            tf = self.feature_transforms['bucket_approach'].transform

            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.125,
                1.0,
                0.0,
                0.0,
                0.0
            )
            if not self.move(waypoint):
                self.state = "ERROR"
                return
            self.state = "PHASE1_BUCKETSCOOP"
        elif self.state == "PHASE1_BUCKETSCOOP":
            self.get_logger().info(self.state)

            tf = self.feature_transforms['bucket_end'].transform

            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.125,
                1.0,
                0.0,
                0.0,
                0.0
            )
            if not self.move(waypoint):
                self.state = "ERROR"
                return
            self.state = "PHASE1_BUCKETROTATELEAVE"
        elif self.state == "PHASE1_BUCKETROTATELEAVE":
            self.get_logger().info(self.state)

            tf = self.feature_transforms['bucket_approach'].transform

            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.13,
                0.93,
                -0.00049556,
                -0.35764,
                -0.0028456
            )
            if not self.move(waypoint):
                self.state = "ERROR"
                return
            self.state = "PHASE1_BUCKETLEAVE"
        elif self.state == "PHASE1_BUCKETLEAVE":
            self.get_logger().info(self.state)

            tf = self.feature_transforms['bucket_approach'].transform
            waypoint = (
                tf.translation.x,
                tf.translation.y,
                0.265,
                0.93,
                -0.00049556,
                -0.35764,
                -0.0028456
            )
            if not self.move(waypoint):
                self.state = "ERROR"
                return
            self.state = "PHASE1_BUCKETDEPOSITAPPROACH"
        elif self.state == "PHASE1_BUCKETDEPOSITAPPROACH":
            self.get_logger().info(self.state)

            if not self.move('phase2_approach_home'):
                self.state = "ERROR"
                return
            self.state = "PHASE1_BUCKETDEPOSIT"
        elif self.state == "PHASE1_BUCKETDEPOSIT":
            self.get_logger().info(self.state)

            if not self.move('phase2_dump_home'):
                self.state = "ERROR"
                return
            self.state = "PHASE1_SCOOPORIENT"
        elif self.state == "PHASE1_SCOOPORIENT":
            self.get_logger().info(self.state)

            if not self.move('phase2_approach_home'):
                self.state = "ERROR"
                return
            self.state = "PHASE1_SCOOPRETURN"
        elif self.state == "PHASE1_SCOOPRETURN":
            self.get_logger().info(self.state)

            if not self.move('phase2_scoop_home'):
                self.state = "ERROR"
                return
            self.state = "PHASE1_LOWERSCOOP"
        elif self.state == "PHASE1_LOWERSCOOP":
            self.get_logger().info(self.state)

            if not self.move('phase_scoop_lower'):
                self.state = "ERROR"
                return
            if not self.gripper(0.4):
                self.state = "ERROR"
                return
            self.state = "PHASE1_LEAVESCOOP"
        elif self.state == "PHASE1_LEAVESCOOP":
            self.get_logger().info(self.state)

            if not self.move('phase2_scoop_exit'):
                self.state = "ERROR"
                return
            self.state = "PHASE2"

        elif self.state == "PHASE2":

            self.state = "PHASE2_SELECT"


        elif self.state == "PHASE2_SELECT":

            if self.grasp_attempts >= self.max_grasp_attempts:
                self.get_logger().error(
                    "No more grasp attempts available"
                )
                self.state = "UNLOCALIZED"
                return

            if not self.start_grasp(-1):

                self.get_logger().error(
                    "Unable to start grasp action"
                )

                self.state = "ERROR"

            return


        elif self.state == "PHASE2_GRASPING":

            # Wait for asynchronous grasp action callback.
            return


        elif self.state == "DEPOSIT":

            if not self.move('phase2_alt_home', motionPlanner='rrtconnect'):
                    self.state = "ERROR"
                    return

            # Bin Deposit
            # tf = self.feature_transforms['container_0_4'].transform
            container_key = (
                f'container_0_{self.last_cluster_id}'
                if self.last_cluster_id >= 0 and self.last_cluster_id < 5 else 'container_0_4'   # fallback/reject bin
            )

            if container_key not in self.feature_transforms:
                self.get_logger().error(
                    f"No transform for '{container_key}' "
                    f"(cluster {self.last_cluster_id}). "
                    f"Available: {[k for k in self.feature_transforms if k.startswith('container')]}"
                )
                self.state = "ERROR"
                return

            self.get_logger().info(f"Depositing into {container_key}")
            tf = self.feature_transforms[container_key].transform

            p = tf.translation

            waypoint = (
                p.x,
                p.y,
                p.z + 0.19,
                1.0,
                0.0,
                0.0,
                0.0
            )

            if not self.move(waypoint):
                self.state = "ERROR"
                return

            if not self.gripper(0.65):
                self.state = "ERROR"
                return

            waypoint = (
                p.x,
                p.y,
                p.z + 0.24,
                1.0,
                0.0,
                0.0,
                0.0
            )
            if not self.move(waypoint):
                self.state = "ERROR"
                return

            if not self.move("phase2_alt_home"):
                self.state = "ERROR"
                return

            if not self.gripper(0.0):
                self.state = "ERROR"
                return

            
            self.state = "PHASE2_SELECT"


# MAIN
def main(args=None):


    rclpy.init(args=args)

    node = Phase_2()

    # Run ROS callbacks in a separate thread.
    # This allows asynchronous service/action futures
    # to complete while control_loop() is executing.

    executor = MultiThreadedExecutor(
        num_threads=2
    )

    executor.add_node(node)

    spin_thread = threading.Thread(
        target=executor.spin,
        daemon=True
    )

    spin_thread.start()

    try:
        while rclpy.ok():
            time.sleep(0.1)

    except KeyboardInterrupt:
        pass

    finally:
        executor.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":

    main()