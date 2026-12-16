# MSI RC5 msiRobot

This repository features a custom-built GUI designed for controlling and managing robots using ROS2. The interface simplifies the setup for complex robots and enables easy experimentation by publishing specific ROS2 topics that the robot's control code can interpret for various functions.

## Features
1. The GUI is fully integrated with ROS2 (Jazzy), allowing you to directly publish topics to manage your robot's functions.

## Components


## Installation
To install and set up the ROS2 Robot Controller GUI, follow these steps

```bash
mkdir -p ~/ui_ws/src
cd ~/ui_ws/src
git clone .........
cd ..
colcon build --symlink-install
source install/setup.bash
```
Run the GUI
```bash
ros2 run msi_robot_gui robot_ui
```

## Usage

## Contribution
