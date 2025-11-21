## Requirements

- **Jetpack**: 6.2
- **CUDA**: 12.6
- **PyTorch**: 2.8.0
- **ROS2**: Humble

## Installation

### 1. Jetson AGX Orin Setup

```bash
sudo apt update
sudo apt upgrade
sudo apt install python3-pip
sudo -H pip install -U jetson-stats
sudo nvpmodel -m0
```

**Note**: Reboot after setting power mode.

```bash
sudo jetson_clocks --store
```

### 2. Workspace Setup

#### Install Dependencies

```bash
sudo apt install git
sudo apt install ros-humble-tf-transformations
```

#### Clone Repository

```bash
mkdir -p ~/rain_ws/src
git clone https://github.com/222449/rain_autonomous_forklift_trk_risk.git
mv ~rain_autonomous_forklift_trk_risk ~/rain_ws/src/
```

#### Install Tracking & Risk libraries

```bash
cd ~/rain_ws/src/rain_autonomous_forklift_trk_risk
pip install -r requirements.txt
```

### 3. ROS2 Package Build

```bash
cd ~/rain_ws
colcon build --symlink-install
```

## Usage

```bash
source ~/rain_ws/install/setup.bash
ros2 launch rain_autonomous_forklift_trk_risk rain_autonomous_forklift_trk_risk.launch.py
```