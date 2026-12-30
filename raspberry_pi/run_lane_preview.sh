#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 3 ]]; then
    echo 'Usage: bash run_lane_preview.sh HEIGHT_METERS DOWNWARD_PITCH_DEGREES TAPE_SPACING_METERS [BLACK_THRESHOLD]' >&2
    exit 1
fi
workspace="$HOME/myo_pi_ws"
if [[ ! -s "$workspace/calibration/myo_rgb.yaml" ]]; then
    echo 'Complete camera calibration first.' >&2
    exit 1
fi
show_view=false
if [[ ${5:-} == view ]]; then
    show_view=true
fi
mkdir -p "$workspace/reference"
sudo docker run --rm --init -it --name myo-lane-preview --network host \
    --device /dev/video0 -e ROS_DOMAIN_ID=17 \
    -v "$workspace/reference:/myo_reference" \
    -v "$workspace/calibration:/myo_calibration:ro" \
    -v "$workspace/src/myo_hardware:/myo_src:ro" \
    myo-jazzy:local bash -lc '
        source /opt/ros/jazzy/setup.bash
        source /myo_ws/install/setup.bash
        exec ros2 launch /myo_src/launch/lane_preview.launch.py \
            camera_height_m:="$1" pitch_deg:="$2" lane_spacing:="$3" black_threshold:="$4" show_view:="$5"
    ' _ "$1" "$2" "$3" "${4:-85}" "$show_view"
