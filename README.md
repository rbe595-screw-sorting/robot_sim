## Setting up
1. clone the following packages into your **workspace not the repo**:
- https://github.com/Kinovarobotics/ros2_kortex.git


2. build and source in the workspace root: </br>
`colcon build --symlink-install && source install/setup.bash`

For cv_node, you'll want to create a venv using the cv_node lock file and source it when running terminals 3, 4


## Running the simulation

terminal 1: ros2 launch robot_sim sim.launch.py world:=rbe595

terminal 2: ros2 launch robot_sim move_group_sim.launch.py

terminal 3: ros2 run cv_node detection.py

terminal 4: ros2 run cv_node classification.py

terminal 5: ros2 launch robot_sim combined.launch.py


gazebo has a tendency to not close gracefully, if you are getting some strange stale behaviors:

pkill -9 -f "gz sim"; pkill -9 ruby; pkill -f parameter_bridge; sleep 3


## Running on hardware
terminal 1: ros2 launch kinova_gen3_lite_moveit_config robot.launch.py robot_ip:=192.168.1.10

terminal 2: ros2 run tf2_ros static_transform_publisher --x 0.06045 --y -0.01195 --z 0.05567 --qx 0.709124 --qy -0.004837 --qz 0.705032 --qw 0.007046 --frame-id end_effector_link --child-frame-id camera_link

terminal 3: ros2 launch realsense2_camera rs_launch.py   align_depth.enable:=true   decimation_filter.enable:=true   spatial_filter.enable:=true   temporal_filter.enable:=true   hole_filling_filter.enable:=true pointcloud.enable:=true

terminal 4: ros2 run cv_node detection.py

terminal 5: ros2 run cv_node classification.py

terminal 6: ros2 launch robot_sim combined.launch.py
