FROM ros:jazzy-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions python3-opencv python3-numpy \
    ros-jazzy-cv-bridge ros-jazzy-tf2-ros ros-jazzy-usb-cam \
    ros-jazzy-camera-calibration \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /myo_ws
COPY src/ src/
RUN . /opt/ros/jazzy/setup.sh && colcon build --symlink-install
RUN printf '%s\n' '. /myo_ws/install/setup.bash' >> /root/.bashrc
CMD ["bash"]
