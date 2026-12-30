#!/usr/bin/env bash
# Final Task 1 run: final_run.sh          -> 10 m
#                   final_run.sh --task2    -> two lanes with obstacles (add --check to test only)
#                   final_run.sh --check  -> calibrate and find the lane, never drive
set -euo pipefail
W="$HOME/myo_pi_ws"
PROGRAM=task1_final.py
if [[ "${1:-}" == --task2 ]]; then PROGRAM=task2_run.py; shift; fi
sudo -n true 2>/dev/null || sudo -v
ESP=$(ls /dev/ttyUSB* 2>/dev/null | tail -n 1 || true)
[[ -n "$ESP" ]] || { echo 'ESP32 missing: check its USB cable.' >&2; exit 1; }
[[ -c /dev/video0 ]] || { echo 'Camera missing: check its USB cable.' >&2; exit 1; }
# Keep a healthy camera running, so the live view never closes between runs.
# It restarts only when the code changed or the ESP32 cable got another name.
MARK="$W/reference/.camera_started"
reuse=false
if [[ "$(sudo docker inspect -f '{{.State.Running}} {{(index .HostConfig.Devices 1).PathOnHost}}' myo-final 2>/dev/null)" == "true $ESP" \
      && -e "$MARK" && -z "$(find "$W/src/myo_hardware" -type f -newer "$MARK" | head -n 1)" ]] \
      && curl -fs --retry 4 --retry-delay 1 -m 5 -o /dev/null http://127.0.0.1:8765/camera.jpg \
      && sudo docker exec myo-final pgrep -f usb_cam_node_exe >/dev/null; then
    reuse=true
fi
if [[ $reuse == true ]]; then
    echo 'Camera already running.'
    sudo docker exec myo-final pkill -f 'task1_final.py|task2_run.py' || true
    sleep 1
else
    sudo docker stop -t 5 myo-hardware myo-micro-ros-agent myo-forward myo-final >/dev/null 2>&1 || true
    pkill -f '^(timeout [0-9]+ )?cat /dev/ttyUSB' 2>/dev/null || true
    sleep 1
    echo 'Starting the camera...'
    touch "$MARK"
    sudo docker run -d --rm --init --name myo-final --network host --ipc host \
    --device /dev/video0 --device "$ESP:/dev/myo_esp32" -e ROS_DOMAIN_ID=17 \
    -v "$W/reference:/myo_reference" -v "$W/calibration:/myo_calibration:ro" -v "$W/src/myo_hardware:/myo_src:ro" \
    myo-jazzy:local bash -lc 'source /opt/ros/jazzy/setup.bash; source /myo_ws/install/setup.bash
        exec ros2 launch /myo_src/launch/task1_final.launch.py' >/dev/null
    sleep 10
fi
sudo docker exec -it myo-final bash -lc "source /opt/ros/jazzy/setup.bash; export PYTHONDONTWRITEBYTECODE=1
    exec python3 -u /myo_src/scripts/$PROGRAM --log /myo_reference/final_$(date +%H%M%S).csv $*"
