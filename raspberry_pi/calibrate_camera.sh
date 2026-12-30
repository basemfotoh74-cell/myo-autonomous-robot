#!/usr/bin/env bash
set -euo pipefail
square_size=${1:-0.025}
if [[ -z ${DISPLAY:-} ]]; then
    echo 'Open the Pi from your PC Ubuntu terminal using ssh -Y and try again.' >&2
    exit 1
fi
calibration_dir="$HOME/myo_pi_ws/calibration"
mkdir -p "$calibration_dir"
session_dir=$(mktemp -d "$calibration_dir/session.XXXXXX")
auth_file=$(mktemp)
trap 'rm -f -- "$auth_file"' EXIT
xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$auth_file" nmerge -
if [[ ! -s "$auth_file" ]]; then
    echo 'No X11 authentication found. Reconnect using ssh -Y.' >&2
    exit 1
fi
status=0
sudo docker run --rm --init -it --name myo-camera-calibration --network host \
    --device /dev/video0 \
    -e DISPLAY="$DISPLAY" -e XAUTHORITY=/myo.xauth -e QT_X11_NO_MITSHM=1 \
    -e ROS_DOMAIN_ID=17 -e SQUARE_SIZE="$square_size" \
    -v "$auth_file:/myo.xauth:ro" -v "$session_dir:/tmp" \
    myo-jazzy:local bash -lc '
        source /opt/ros/jazzy/setup.bash
        source /myo_ws/install/setup.bash
        ros2 launch myo_hardware camera.launch.py &
        camera_pid=$!
        sleep 3
        status=0
        ros2 run camera_calibration cameracalibrator --size 8x6 --square "$SQUARE_SIZE" \
            --camera_name myo_rgb --no-service-check \
            --ros-args -r image:=/camera/color/image_raw \
            -r camera/set_camera_info:=/camera/color/set_camera_info || status=$?
        kill -TERM "$camera_pid" 2>/dev/null || true
        for attempt in {1..20}; do
            if ! kill -0 "$camera_pid" 2>/dev/null; then break; fi
            sleep 0.25
        done
        kill -KILL "$camera_pid" 2>/dev/null || true
        wait "$camera_pid" 2>/dev/null || true
        exit "$status"
    ' || status=$?
archive="$session_dir/calibrationdata.tar.gz"
if [[ -s "$archive" ]]; then
    entry=$(tar -tzf "$archive" | awk '$0 ~ /(^|\/)ost\.yaml$/ { print; exit }')
    if [[ -n "$entry" ]]; then
        tar -xOzf "$archive" "$entry" > "$session_dir/myo_rgb.yaml"
        if [[ -s "$session_dir/myo_rgb.yaml" ]]; then
            if [[ -e "$calibration_dir/myo_rgb.yaml" ]]; then
                cp -p "$calibration_dir/myo_rgb.yaml" "$session_dir/previous_myo_rgb.yaml"
            fi
            cp "$session_dir/myo_rgb.yaml" "$calibration_dir/myo_rgb.yaml"
            echo "Calibration saved to $calibration_dir/myo_rgb.yaml"
            exit 0
        fi
    fi
fi
echo "No calibration YAML saved. Session files: $session_dir" >&2
exit 1
