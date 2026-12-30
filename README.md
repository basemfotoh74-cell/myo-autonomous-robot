# Myo autonomous mobile robot

MCT443s Design of Autonomous Systems, Faculty of Engineering, Ain Shams University. Team 8.

Myo is a two-wheel-drive robot that follows a taped 10 m lane (Task 1) and changes lanes around two boxes (Task 2). A Raspberry Pi 5 finds the lane with a camera, and an ESP32 steers at 200 Hz using a gyro, wheel encoders and an ultrasonic sensor. The same tasks also run in Gazebo with ROS 2 Jazzy.

- [Technical report](docs/Myo_Technical_Report.pdf)
- [Team responsibility sheet](docs/Team_Responsibility_Sheet.pdf)

## Folders

| Folder | Contents |
|---|---|
| `ros2_ws/src/robot_sim` | Simulation package: robot model, Task 1 and Task 2 worlds, launch file, perception, localization and control nodes, unit tests |
| `raspberry_pi` | Files that go on the robot's Pi: Dockerfile, camera calibration, run scripts and the `myo_hardware` ROS 2 package |
| `esp32/imu_lane` | ESP32 program. `lane_core.h` holds the controller, `imu_lane.ino` the hardware code |
| `tests` | PC tests that run the real ESP32 controller and Pi programs against a simulated robot |
| `matlab` | Optional MATLAB lane-following controller and its result plot |
| `data/real_runs` | Logs of five real runs on 24 December 2026, and recorded ultrasonic noise |
| `docs` | Technical report and team responsibility sheet |

## Run the simulation

Needs Ubuntu 24.04 with ROS 2 Jazzy and Gazebo Harmonic.

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select robot_sim
source install/setup.bash
```

Task 1, single lane:

```bash
ros2 launch robot_sim simulation.launch.py world:=task1.sdf autonomy:=true rviz:=true
```

Task 2, two lanes with boxes:

```bash
ros2 launch robot_sim simulation.launch.py world:=task2.sdf autonomy:=true rviz:=true
```

Stop one task with Ctrl+C before starting the other. Unit tests:

```bash
colcon test --packages-select robot_sim
colcon test-result --verbose
```

Known limit: in Gazebo both runs stop with the front of the robot about 25 cm before the 10 m line.

## Run the real robot

1. **ESP32:** open `esp32/imu_lane/imu_lane.ino` in the Arduino IDE. Install the ESP32 board package and the `MPU6050_light` library, choose *ESP32 Dev Module*, and upload.
2. **Pi:** copy the contents of `raspberry_pi` to `~/myo_pi_ws`, then build the image:

   ```bash
   cd ~/myo_pi_ws
   sudo docker build -t myo-jazzy:local .
   ```

3. **Camera:** `calibration/myo_rgb.yaml` belongs to our camera. For another one, run `bash calibrate_camera.sh 0.025` with the checkerboard square size in metres.
4. **Check first.** This calibrates the gyro and finds the lane, and never drives:

   ```bash
   bash final_run.sh --check
   ```

5. **Task 1**, then **Task 2**:

   ```bash
   bash final_run.sh
   bash final_run.sh --task2
   ```

The BOOT button on the ESP32 stops a run. To see the live camera, connect with `ssh -L 8765:127.0.0.1:8765 USER@PI_ADDRESS` and open http://localhost:8765. Each run saves a log in `~/myo_pi_ws/reference`. Wiring, camera height and tape spacing are in the report and in `src/myo_hardware/config/hardware.yaml`.

`myo_hardware` also keeps the earlier design, where the Pi sent speed commands (`hardware.launch.py`, `motion_controller_node.py`). The final runs use `task1_final.py` and `task2_run.py`.

## Run the PC tests

```bash
sudo apt install g++ python3-numpy python3-opencv
bash tests/run_tests.sh
```

## MATLAB

Needs ROS Toolbox. Start Task 1 with `autonomy:=false start_y:=0.00`, then the lane detector in a second terminal:

```bash
ros2 run robot_sim lane_detector_node.py --ros-args -p use_sim_time:=true
```

In MATLAB, open the `matlab` folder and run `results = myo_lane_follow(0);`. Use `start_y:=0.06` for the 6 cm off-centre run.

## Team 8

| Name | ID | Main area |
|---|---|---|
| Fadi Adel Albert | 23P0198 | Hardware integration |
| Bassem Mohamed Fotoh | 23P0005 | Control system design |
| Mohamed Tarek Elkholy | 23P0142 | Perception and sensing |
| Menna Hatem Adly | 23P0022 | Robot modeling and simulation |
| Youssef Ahmed Mahmoud | 24P0183 | State estimation, testing and validation |
| Youssef Mohamed Soliman | 23P0318 | ROS 2 architecture, documentation |
