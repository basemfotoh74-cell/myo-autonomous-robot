#!/usr/bin/env bash
# Runs the real ESP32 controller code and the real Pi programs on a PC, against a simulated robot.
# Needs: g++, python3, numpy, opencv. Usage: bash tests/run_tests.sh
set -uo pipefail
T="$(cd "$(dirname "$0")" && pwd)"; O="$(mktemp -d)"; trap 'rm -rf "$O"' EXIT
export T O CORE_LIB="$O/core.so" SCRIPTS="$T/../raspberry_pi/src/myo_hardware/scripts" FRAME="$O/frame.png"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
g++ -O2 -Wall -shared -fPIC -o "$CORE_LIB" "$T/core_c.cpp" || exit 1
# The saved picture is 480x360; the detector works at 640x480.
python3 -c "import cv2,sys; cv2.imwrite(sys.argv[2], cv2.resize(cv2.imread(sys.argv[1]), (640, 480)))" "$T/data/lane_camera.jpg" "$FRAME" || exit 1
one() {   # name, TASK2 value, camera wobble, script, argument
    set -- $1
    [[ $2 != - ]] && export TASK2=$2
    WOB=$3 timeout 280 python3 "$T/$4.py" ${5:-} > "$O/$1.txt" 2>&1
    echo "exit code $?" >> "$O/$1.txt"
}
export -f one
printf '%s\n' \
    'task1_driving - 0 sim' 'task1_program - 0 program_test' \
    'task2_cases_1 1 0 program_test' 'task2_cases_2 2 0 program_test' 'task2_cases_3 3 0 program_test' 'task2_cases_4 4 0 program_test' \
    'task2_noise_1 - 0 noise_runs 0' 'task2_noise_2 - 0 noise_runs 100' 'task2_noise_3 - 0 noise_runs 200' \
    'task1_camera_a - 0 vision_sim a' 'task1_camera_b - 0 vision_sim b' 'task1_camera_c - 0 vision_sim c' 'task1_camera_d - 0 vision_sim d' 'task1_camera_e - 0 vision_sim e' \
    'task1_shaking_a - 1 vision_sim a' 'task1_shaking_b - 1 vision_sim b' 'task1_shaking_c - 1 vision_sim c' 'task1_shaking_d - 1 vision_sim d' \
    'task2_camera_a - 0 vision2 a' 'task2_camera_b - 1 vision2 b' 'task2_camera_c - 1 vision2 c' 'task2_camera_d - 1 vision2 d' |
    xargs -P "${JOBS:-$(nproc)}" -I{} bash -c 'one "{}"'
failed=0
for f in "$O"/*.txt; do
    echo "== $(basename "$f" .txt)"
    grep -vE '^ +[0-9.]+ m |^[1-3]/3|^  >>>|^$' "$f" | tail -n 30 | cut -c1-300
    grep -q '^exit code 0$' "$f" || failed=1
done
[[ $failed == 0 ]] && echo 'All test programs ran to the end. Read the results above for each case.' || echo 'At least one test program crashed or timed out.'
exit $failed
