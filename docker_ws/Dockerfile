FROM ubuntu:22.04

RUN apt-get update && apt-get install -y \
    curl \
    wget \
    ca-certificates \
    vim \
    sudo \
    git \
    bzip2 \
    libx11-6 \
    gnupg \
    locales \
    lsb-release \
    software-properties-common \
    tmux \
 && rm -rf \var/lib/apt/lists/*

#ROS2-Humble installation
#RUN sudo apt-get update && sudo apt-get install -y locales
RUN apt-get update
RUN locale-gen en_US en_US.UTF-8
RUN update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
RUN export LANG=en_US.UTF-8

#RUN sudo apt install -y software-properties-common
RUN add-apt-repository universe

#RUN sudo apt update -y && sudo apt install -y curl gnupg lsb-release
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg

RUN echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | tee /etc/apt/sources.list.d/ros2.list > /dev/null

ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=America/US
RUN apt-get install -y tzdata
RUN DEBIAN_FRONTEND=noninteractive apt-get install -y keyboard-configuration

# Install development tools and ROS tools
RUN apt update
RUN apt install -y \
    python3 \
    python3-pip \
    ros-dev-tools

# Systems needs to be upgraded before installing Humble due to a bug
# See warning on this page in the "Install ROS 2 packages" section
# https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debians.html
RUN apt update
RUN apt upgrade -y

RUN sudo apt update

RUN sudo apt install -y python3-pip

RUN pip install depthai

RUN sudo apt-get install -y ros-humble-desktop
RUN sudo apt-get install -y ros-humble-depthai-ros
RUN sudo apt-get install -y ros-humble-image-transport 
RUN sudo apt-get install -y ros-humble-image-transport-plugins
RUN sudo apt-get install -y ros-humble-compressed-image-transport
RUN sudo apt-get install -y ros-humble-compressed-depth-image-transport
RUN sudo apt-get install -y git
RUN sudo apt-get install -y ros-humble-foxglove-bridge
RUN apt install -y 

#required for navsat driver
RUN python3 -m pip install transforms3d

RUN mkdir /radar_ws && git clone https://github.com/li3coLich/sensor_driver.git

## Set up environment
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3-pip python3-venv cmake ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    python3 -m pip install --no-cache-dir numpy

# RUN cd /radar_ws/sensor_driver/radar_ros2_driver/radar_python_wheels && python3 -m pip install ifxradarsdk-3.6.4-py3-none-linux_aarch64.whl

RUN sudo apt-get install cmake -y
RUN sudo apt-get install libusb-1.0-0-dev -y 
RUN sudo apt-get install libjpeg-dev -y 

# WORKDIR /radar_ws/sensor_driver/radar_ros2_driver/3rd_party/libuvc
# RUN rm -rf build && mkdir build && cd build && cmake .. && make && sudo make install && sudo ldconfig -var

WORKDIR /
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc

RUN apt-get update