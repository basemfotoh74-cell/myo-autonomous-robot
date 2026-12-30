#!/usr/bin/env bash
set -euo pipefail
calibration_dir="$HOME/myo_pi_ws/calibration"
if [[ ! -s "$calibration_dir/myo_rgb.yaml" ]]; then
    echo 'Complete the camera calibration first.' >&2
    exit 1
fi
sudo docker run --rm --init -it --name myo-camera --network host \
    --device /dev/video0 -e ROS_DOMAIN_ID=17 \
    -v "$calibration_dir:/myo_calibration:ro" \
    myo-jazzy:local bash -lc '
        source /opt/ros/jazzy/setup.bash
        source /myo_ws/install/setup.bash
        exec ros2 launch myo_hardware camera.launch.py camera_info_url:=file:///myo_calibration/myo_rgb.yaml
    '
