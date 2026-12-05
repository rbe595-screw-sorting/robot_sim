#looked this one up: im confused: 
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.dirname(SCRIPT_DIR)

sys.path.insert(0, PACKAGE_DIR)

print("Python package directory:", PACKAGE_DIR)
print("Helpers directory exists:", os.path.isdir(os.path.join(PACKAGE_DIR, "helpers")))
################

import rclpy
import threading
import cv2
import numpy as np
import time

from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data

import tf2_ros

from geometry_msgs.msg import PoseStamped
from trajectory_msgs.msg import JointTrajectoryPoint

from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import MoveItErrorCodes

from sensor_msgs.msg import Image
from control_msgs.action import GripperCommand

from control_msgs.action import FollowJointTrajectory, GripperCommand

from cv_bridge import CvBridge

from helpers.robot_motion import ArmMover, wait_for
from helpers.apriltag_detector import AprilTagDetector

from rclpy.time import Time

from scipy.spatial.transform import Rotation

arm_group = "arm"
base_frame = "base_link"
ee_link = "end_effector_link"

joints = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]

arm_action = "/joint_trajectory_controller/follow_joint_trajectory"
gripper_action = "/gen3_lite_2f_gripper_controller/gripper_cmd"
ik_service = "/compute_ik"

#quart waypoint format: x, y, z, qx, qy, qz, qw

#home
#approach s, grasp s, lift s, position s
#pick b, position b, drop b, leave 
#home

waypoints = {
    "home": (0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0),

    "second_home": (0.4, 0.0, 0.3, 0.0, 1.0, 0.0, 0.0),

    #scooper located at 0.3 0.5 0 1.57 0 -1.57
    #bucket located at 0.2 -0.3 0 1.57 0 1.57
    #bucket at located at 0.05 -0.2 0 0 0 0
    #screw sorting located at -0.3, 0, 1.57, 0, 1.57

    "scooper_approach": (0.4, -0.15, 0.25, 1.0, 0.0, 0.0, 0.0), 
    
    "bucket_approach" : (0.13, -0.1, 0.3, 0.0, 1.0, 0, 0),

    #should be teh quat for -45 in y: 
    "sorting_screw" : (0.4, 0.0, 0.1, 1.0, -0.382683, 0.0, 0.923880),

    "pouring_screw" : (0.3, -0.4, 0.2,  0.7071, 0.7071, 0.0, 0.0),

} 


# Each waypoint can use either:
#   "cartesian"  - Straight-line end-effector movement
#   "rrtconnect" - General collision-aware motion planning

waypoint_motion = {

    "workspace_home": "rrtconnect",

}

class Phase_1(Node):
    def __init__(self):
        super().__init__("Phase_1", 
                parameter_overrides=[
                    rclpy.parameter.Parameter(
                        'use_sim_time',
                        rclpy.Parameter.Type.BOOL,
                        True
                    )
                ])

        # MoveIt motion planning
        self.arm_mover = ArmMover(
            self,
            group=arm_group,
            ee_link=ee_link,
            base_frame=base_frame,
            speed=0.1,
            motion="rrtconnect",
            cartesian_fallback=False
        )

        #camera init: 
        #simulated values from ros2 topic echo
        self.camera_focal_length_x = 355.3948
        self.camera_focal_length_y = 355.3948
        self.camera_depth = 0.25

        self.image_center_x = None
        self.image_center_y = None

        self.camera_frame = 'camera_color_optical_frame'
        #for sim: 'color_optical_frame'
        #for real: 'camera_color_optical_frame'

        #april tag init: 
        self.apriltag_detector = AprilTagDetector()
        self.apriltags_detected = []
        self.apriltag_centroid = None
        self.bucket_tag_centroid = None

        self.apriltag_scanning = True
        self.scooper_identified = False
        self.bucket_identified = False
        self.scooper_image_header = False
        self.bucket_image_header = None


        self.scooper_tag_id = 20
        self.bucket_tag_id = 16 

        #camera --> robot 
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.wrist_image_header = None

        # self.ik_client = self.create_client(GetPositionIK, ik_service)

        self.arm_client = ActionClient(self, FollowJointTrajectory, arm_action)

        self.gripper_client = ActionClient(self, GripperCommand, gripper_action)

        self.bridge = CvBridge()

        #sub for gazebo: /wrist_mounted_camera/image
        #real life: camera/camera/color/image_raw
        self.wrist_image = None; 
        self.wrist_image_subscriber = self.create_subscription(Image, 'camera/camera/color/image_raw', self.wrist_image_callback, qos_profile_sensor_data)
        self.image_pub = self.create_publisher(Image, '/perception/annotated_image', 10)


        #grasping: 
        #self.latest_grasp_pose = None
        self.wrist_image_subscriber = self.create_subscription(PoseStamped, '/grasp_pose', self.grasp_pose_callback, qos_profile_sensor_data)

        self.scooper_x, self.scooper_y, self.scooper_z, self.scooper_qx, self.scooper_qy, self.scooper_qz, self.scooper_qw = 0, 0, 0, 0, 0, 0, 0

        self.testing_grasp = True

        self.get_logger().info("phase 1 control initialized!")

    #Gage's image processing: 
    def wrist_image_callback(self,msg):
        """Convert the ROS image to an OpenCV image (BGR NumPy array)."""      
        self.wrist_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.wrist_image_header = msg.header
        cv2.imwrite("/tmp/live_bucket.png", self.wrist_image)
        self.apriltags_detected, output = self.apriltag_detector.detect(self.wrist_image)
        detected_ids = [tag["id"] for tag in self.apriltags_detected]
        # self.get_logger().info(f"Detected IDs: {detected_ids}")

        for tag in self.apriltags_detected: 
            tag_id = tag["id"]
            centroid = tag["centroid"]

            if tag_id == self.scooper_tag_id:
                self.apriltag_centroid = centroid 
                self.scooper_image_header = msg.header

                if not self.scooper_identified:
                    self.get_logger().info(f"scooper AT detected at {centroid}!")
                    self.scooper_identified = True

            if tag_id == self.bucket_tag_id:
                self.bucket_tag_centroid = centroid
                self.bucket_image_header = msg.header

                if not self.bucket_identified:
                    self.get_logger().info(f"bucket AT detected at {centroid}!")
                    self.bucket_identified = True


            # else:
                # self.get_logger().info(f"different apriltag detected at {centroid}!")
                
            
            # self.get_logger().info(f"scooper AT detected at {self.apriltag_centroid}")

        #publish img to view in rviz:
        annotated_msg = self.bridge.cv2_to_imgmsg(output,encoding='bgr8')
        annotated_msg.header = msg.header
        self.image_pub.publish(annotated_msg)
        
    def grasp_pose_callback(self, msg):
        self.latest_grasp_pose = msg

        self.get_logger().info(
            f"Received grasp pose in {msg.header.frame_id}: "
            f"x={msg.pose.position.x:.3f}, "
            f"y={msg.pose.position.y:.3f}, "
            f"z={msg.pose.position.z:.3f}"
        )


    #executing the poses: 
    def move(self, waypoint):

        if waypoint not in waypoints: 
            self.get_logger().error(f"Waypoint: {waypoint} does not exist! :(")
            return False

        self.get_logger().info(f"Moving to {waypoint}")

        pose = waypoints[waypoint]

        motion = waypoint_motion.get(waypoint, "cartesian")
        self.get_logger().info(f"Using {motion} motion planning")

        success = self.arm_mover.move_to(pose, motion=motion, cartesian_fallback=False)

        if not success: 
            self.get_logger().error(f"failed to reach waypoint: {waypoint} :(")
            return False

        self.get_logger().info(f"reached waypoint: {waypoint}!")
        return True

    #taken from previous lab
    def gripper(self, position):
        if not self.gripper_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(f"gripper action server is unavailable :(")
            return False

        goal = GripperCommand.Goal()
        goal.command.position = position
        goal.command.max_effort = 50.0

        future = self.gripper_client.send_goal_async(goal)
        # rclpy.spin_until_future_complete(self, future)
        # goal_handle = future.result()

        goal_handle = wait_for(future, timeout = 10.0)


        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("gripper command rejected :( ")
            return False

        result_future = goal_handle.get_result_async()
        # rclpy.spin_until_future_complete(self, result_future)
        # result = result_future.result()

        result = wait_for(result_future, timeout = 30.0)

        if result is None: 
            self.get_logger().error("gripper timed out :(")
            return False

        if not result.result.reached_goal:
            self.get_logger().error("gripper timed out :(")
            return False

        self.get_logger().info(f"gripper reached position: {position}!")
        return True

    def convert_to_pose(self, centroid, waypoint, image_header=None):

        if image_header is None:
            image_header = self.wrist_image_header

        if self.wrist_image is None or self.wrist_image_header is None:
            self.get_logger().error("no camera image")
            return None

        x, y, z, qx, qy, qz, qw = waypoint


        image_height, image_width = self.wrist_image.shape[:2]

        self.image_center_x = image_width / 2.0
        self.image_center_y = image_height / 2.0

        tag_x, tag_y = centroid

        #get difference: 
        error_x = tag_x - self.image_center_x
        error_y = tag_y - self.image_center_y

        self.get_logger().info(
            f"Pixel error: x={error_x:.2f}, y={error_y:.2f}"
        )

        self.get_logger().info(
            f"Assumed camera depth: {self.camera_depth:.3f}"
        )


        #converting: eq from class: 
        camera_x = (error_x * self.camera_depth) / self.camera_focal_length_x
        camera_y = (error_y * self.camera_depth) / self.camera_focal_length_y
        camera_z = self.camera_depth

        self.get_logger().info(
            f"Bucket pixel: {centroid}"
        )

        # self.get_logger().info(
        #     f"Image timestamp: {image_header.stamp.sec}.{image_header.stamp.nanosec}"
        # )

        #worried tf is not updating properly: 
        if not self.tf_buffer.can_transform(
            base_frame,
            self.camera_frame,
            Time(),
            timeout=Duration(seconds=0.5)
        ):
            self.get_logger().error("transform unavailable!")
            return None

        

        #transform to robot bsae link: 
        try:
            transform = self.tf_buffer.lookup_transform(base_frame, self.camera_frame, Time.from_msg(image_header.stamp), timeout=Duration(seconds=1.0))
        except tf2_ros.TransformException as e: 
            self.get_logger().error(f"could not transofm coords: {e}")
            return None

    
# TEMPORARY DIAGNOSTIC: compare latest TF
        try:
            latest_transform = self.tf_buffer.lookup_transform(
                base_frame,
                self.camera_frame,
                Time(),
                timeout=Duration(seconds=1.0)
            )

            latest_trans = latest_transform.transform.translation

            self.get_logger().info(
                f"LATEST TF: x={latest_trans.x:.4f}, "
                f"y={latest_trans.y:.4f}, z={latest_trans.z:.4f}"
            )

            image_trans = transform.transform.translation

            self.get_logger().info(
                f"IMAGE-TIME TF: x={image_trans.x:.4f}, "
                f"y={image_trans.y:.4f}, z={image_trans.z:.4f}"
            )

        except tf2_ros.TransformException as e:
            self.get_logger().error(f"Latest TF comparison failed: {e}")



        trans = transform.transform.translation
        rot = transform.transform.rotation

        # self.get_logger().info(f"Camera TF translation: "f"x={trans.x:.4f}, y={trans.y:.4f}, z={trans.z:.4f}")


        rotation = Rotation.from_quat([rot.x, rot.y, rot.z, rot.w]).as_matrix()

        translation = np.array([trans.x, trans.y, trans.z])

        #conversion here: 
        camera_point = np.array([camera_x, camera_y, camera_z])
        base_point = rotation @ camera_point + translation 

        pose_x = base_point[0]
        pose_y = base_point[1]
        pose_z = base_point[2]


        # self.get_logger().info(f"apriltag in base frame: x = {pose_x}, y = {pose_y}, z = {pose_z}")

        #return as quat: (keeping z as what it was originally at)


        return pose_x, pose_y, z, qx, qy, qz, qw
    
    def grasp_scooper(self, location):
        #take teh curr location & add an offset to grab the scooper! 

        x, y, z, qx, qy, qz, qw = location

        translation_x = 0.01
        translation_y = -0.02

        self.scooper_x = x + translation_x
        self.scooper_y = y + translation_y 

        #rotating bc of cam: 
        curr_rot = Rotation.from_quat([qx, qy, qz, qw])
        wrist_rot = Rotation.from_euler('z', 180, degrees=True)

        new_rot = wrist_rot * curr_rot  
        self.scooper_qx, self.scooper_qy, self.scooper_qz, self.scooper_qw = new_rot.as_quat()


        return self.scooper_x, self.scooper_y, z, self.scooper_qx, self.scooper_qy, self.scooper_qz, self.scooper_qw

    def hold_scooper(self, location):
       #take the curr location & add an offset to grab the scooper! 

        x, y, z, qx, qy, qz, qw = location
        

        # translation_z = -0.02

        # grasping_z = z + translation_z

        #not a magic num, this is the tcp_offset from nodes/manipulation plus some extra to account for slop! 
        self.scooper_z = 0.125

        return x, y, self.scooper_z, qx, qy, qz, qw

    def enter_bucket(self, location):
        #take teh curr location & add an offset to get into the bucket! 
        x, y, z, qx, qy, qz, qw = location

        yaw = 0

        local_x = 0.03
        local_y = 0.09

        # # temp:
        translation_x = (local_x * np.cos(yaw)) + (local_y * np.sin(yaw))
        translation_y = -(local_x * np.sin(yaw)) + (local_y * np.cos(yaw))
        # rotation_x = 

        #location: 0.4, -0.15, 0.25, 1.0, 0.0, 0.0, 0.0


        entering_x = x + translation_x
        entering_y = y + translation_y

        # rotation_x = qx - rotation_x

        return entering_x, entering_y, z, qx, qy, qz, qw

    def scoop(self, location):

        #current location: 
        entering_x, entering_y, entering_z, qx, qy, qz, qw = location

        #move downwards into the bucket: 
        #not a magic num, this is the tcp_offset from nodes/manipulation plus some extra to account for slop! 
        drop_location = 0.12

        scoop_z = 0.128

        entering_pose = entering_x, entering_y, scoop_z, qx, qy, qz, qw

        self.arm_mover.move_to(entering_pose, motion = "rrtconnect", cartesian_fallback=False)

        #move translationally through the bucket: 
        
        x_translational = 0.09

        scoop_x = entering_x + x_translational

        scoop_pose = scoop_x, entering_y, scoop_z, qx, qy, qz, qw

        self.gripper(1.0)

        self.arm_mover.move_to(scoop_pose, motion = "rrtconnect", cartesian_fallback=False)

        self.gripper(1.0)
        #move up 

        curr_rot = Rotation.from_quat([qx, qy, qz, qw])

        #want approx 45 deg tilt: 
        tilt_rot = Rotation.from_euler('y', -45, degrees=True)

        new_rot = curr_rot * tilt_rot

        self.new_qx, self.new_qy, self.new_qz, self.new_qw = new_rot.as_quat()

        move_up_pose = scoop_x, entering_y, entering_z, self.new_qx, self.new_qy, self.new_qz, self.new_qw

        self.arm_mover.move_to(move_up_pose, motion = "rrtconnect", cartesian_fallback=False)
        
        #go to sorting location

        return True

    #modelled off old hw5? 
    def control_loop(self):


        bucket_approach = waypoints["bucket_approach"]
        timeout = time.time() + 5.0
        #start position 
        if self.testing_grasp == True:

            self.gripper(0.0)

            self.apriltag_scanning = True

            home_pose = waypoints["home"]

            if not self.arm_mover.move_to(home_pose):
                self.get_logger().error(f"could not home")
                return

            self.get_logger().info("phase 1 homing complete!")


            # #localize for the bin: 
            # #move to above the bucket

            # # #go to estimate location of the scooper: 
            scooper_approach = waypoints["scooper_approach"]

            if not self.arm_mover.move_to(scooper_approach, motion="rrtconnect"):
                self.get_logger().error(f"could not naviate to scooper approach")
                return

            self.get_logger().info(f"made it to scooper")


            #if found, just break out dont have to wait the 5s
            timeout = time.time() + 5.0
            while time.time() < timeout: 
                if self.apriltag_centroid is not None: 
                    break
                
                time.sleep(0.1)

            if self.apriltag_centroid is None: 
                self.get_logger().warning("apriltag not detected here!")
                #write something to do here if april tag not detected? 
                #maybe do a little jiggle around like in hw 7 
                return

            # #CENTER 
            # #convert april tag centroid to robot pose:
            scooper_center_pose = self.convert_to_pose(self.apriltag_centroid, scooper_approach, self.scooper_image_header)




            # # move to centroid along x,y, keep z up to center along the scooper
            if not self.arm_mover.move_to(scooper_center_pose, motion = "cartesian", cartesian_fallback=False):
                self.get_logger().info(f"could not make it to scoop center location :/ ")
                return 

            # self.get_logger().info(f"made it to scooper center pose!")


            # #GRASP
            #scooper grasp pose: 
            scooper_grasp_pose = self.grasp_scooper(scooper_center_pose)
            self.get_logger().info(f"Scooper grasp pose!")

            if scooper_grasp_pose is None: 
                self.get_logger().error(f"could not calculate scooper grasp pose")
                return

            self.get_logger().info(f"Scooper grasp pose: {scooper_grasp_pose}")

            # # move to centroid along x,y, keep z up to hover over the handle
            if not self.arm_mover.move_to(scooper_grasp_pose, motion = "rrtconnect", cartesian_fallback=False):
                self.get_logger().info(f"could not make it to scoop grasp location :/ ")
                return 

            self.get_logger().info(f"made it to scooper grasp pose!")


            # #HOLD
            # #scooper hold pose: 
            scooper_hold_pose = self.hold_scooper(scooper_grasp_pose)

            if scooper_hold_pose is None: 
                self.get_logger().error(f"could not calculate scooper hold pose")
                return

            self.get_logger().info(f"Scooper hold pose: {scooper_hold_pose}")

            # move to centroid along z to grasp the handle
            if not self.arm_mover.move_to(scooper_hold_pose, motion = "cartesian", cartesian_fallback=False):
                self.get_logger().info(f"could not make it to scoop hold location :/ ")
                return 

            self.get_logger().info(f"made it to scoop hold pose!")


            # #close that scoop! i keep it commented when running on the vm bc it sucks!
            self.gripper(1.0)

            # #move back up 
            if not self.arm_mover.move_to(scooper_grasp_pose, motion = "cartesian", cartesian_fallback=False):
                self.get_logger().info(f"could not make it to scoop grasp location :/ ")
                return 

            self.get_logger().info(f"made it back to scoop hold pose!")

            if not self.arm_mover.move_to(waypoints["second_home"]):
                self.get_logger().error(f"could not home")
                return


# #############################################################################
        # move to above the bucket
        if not self.arm_mover.move_to(waypoints["bucket_approach"], motion = "cartesian", cartesian_fallback=False):
            self.get_logger().error(f"could not make it to bucket approach")
            return
        
        self.get_logger().info(f"made it to bucket approach location")

        #5 s to find the AT

            #detecting tag: 
        timeout = time.time() + 5.0
        while time.time() < timeout: 
            if self.bucket_tag_centroid is not None: 
                break
            
            time.sleep(0.1)

        if self.bucket_tag_centroid is None: 
            self.get_logger().warning("bucket apriltag not detected here!")
        #   #write something to do here if april tag not detected? 
            #maybe do a little jiggle around like in hw 7 
            return
        
        self.get_logger().info(f"found the bucket at {self.bucket_tag_centroid}!")

        # convert bucket tag centroid to robot pose: 
        bucket_center_pose = self.convert_to_pose(self.bucket_tag_centroid, bucket_approach, self.bucket_image_header)
        self.get_logger().info(
                    f"BUCKET LOCALIZED: x={bucket_center_pose[0]:.4f}, "
                    f"y={bucket_center_pose[1]:.4f}"
                )

        #move along x,y, keep z up to center along the scooper

        if bucket_center_pose is None: 
            self.get_logger().error("could not calc buk posish")
            return
        
        #save entry position in robot frame:
        bucket_center_pose = self.enter_bucket(bucket_center_pose) 
        self.get_logger().info(
            f"BUCKET ENTRY: x={bucket_center_pose[0]:.4f}, "
            f"y={bucket_center_pose[1]:.4f}"
        )


        if bucket_center_pose is None: 
            self.get_logger().error("could not get entry pose")
            return
        
        if not self.arm_mover.move_to(bucket_center_pose, motion = "rrtconnect", cartesian_fallback=False):
            self.get_logger().info(f"could not make it to bucket enter location :/ ")
            return 

        self.get_logger().info(f"made it to bucket center pose!")

        #call function to scoop the bucket: 

        if not self.scoop(bucket_center_pose):
            self.get_logger().info(f"not able to scoop!!")
            return

        self.get_logger().info(f"scooped the bucket!!")


        #move to sorting area
        screw_sorting_pose = waypoints["sorting_screw"]

        if not self.arm_mover.move_to(screw_sorting_pose, motion = "cartesian", cartesian_fallback=False):
            self.get_logger().info(f"could not make it to the sorting location :/ ")
            return 

        self.get_logger().info(f"made it to sorting zone!")

        if not self.arm_mover.move_to(home_pose, motion = "cartesian", cartesian_fallback=False):
            self.get_logger().info(f"could not put back the scoop! :/ ")
            return 
    
        #return the scooper

        returning_pose = (self.scooper_x, self.scooper_y, self.scooper_z, self.scooper_qx, self.scooper_qy, self.scooper_qz, self.scooper_qw)

        
        if not self.arm_mover.move_to(returning_pose, motion = "cartesian", cartesian_fallback=False):
            self.get_logger().info(f"could not put back the scoop! :/ ")
            return 

        self.gripper(0.0)

        self.get_logger().info(f"returned the scoop!")     

        if not self.arm_mover.move_to(home_pose, motion = "cartesian", cartesian_fallback=False):
            self.get_logger().info(f"could not put back the scoop! :/ ")
            return       

        self.get_logger().info(f"ready for phase 2!")


def main(args=None):
    rclpy.init(args=args)

    node = Phase_1()

    #from phase2 sim: 

    executor = MultiThreadedExecutor(num_threads=2)

    executor.add_node(node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)

    spin_thread.start()

    try:
        node.control_loop()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()

        rclpy.shutdown()


if __name__ == "__main__":
    main()