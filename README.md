# Autonomous Track Navigation on NVIDIA JetBot with Behavioral Cloning

End-to-end autonomous driving on the NVIDIA JetBot (Jetson Nano + CSI IMX219 camera) using Spatio-Temporal Behavioral Cloning. The system captures sequences of 4 consecutive grayscale frames (4 × 96 × 96) at 20 Hz and uses a Multi-Task Spatial 3×3 CoordConv + Multi-Horizon Lookahead MobileNetV3-Small neural network to predict steering angle, throttle, differential wheel speeds, and recovery maneuver probability in real time.

## System Architecture

To guarantee a steady 20 Hz control loop (one full cycle every 50 ms) within the 4 GB of shared memory on the NVIDIA Jetson Nano without phase lag, the system implements a lightweight pipeline from camera frames to physical motor commands:

1. Camera Acquisition: The IMX219 CSI camera captures a 720p video stream at 30 FPS, with the maximum shutter speed at 33.3 ms to prevent motion blur and frame-rate drops in shadowed areas. Each frame is downscaled and converted in a grayscale image 96x96 on the GPU. Also the analog sensor gain is locked to prevent auto-exposure spikes and shadow noise shifts across high-contrast lighting transitions.
2. Spatio-Temporal Tensor Construction: The control loop runs at a fixed rate of 20 Hz and maintains a sliding temporal buffer containing the four most recent consecutive frames. Stacking them along the channel dimension produces a (1, 4, 96, 96) input tensor, enabling the network to infer both track geometry and vehicle motion dynamics (velocity and angular rate).
3. Feature Extraction via MobileNetV3-Small: The 4-channel sequence is processed by a MobileNetV3-Small backbone whose first convolutional layer has been adapted to accept four grayscale input channels instead of standard 3-channel RGB images.
Instead of collapsing spatial layout via Global Average Pooling, the network preserves the full convolutional feature grid, concatenates a normalized 2D coordinate meshgrid and compresses it into 64 × 3 × 3 = 576 spatially-explicit features. 
4. Multi-Task Control Head: The extracted visual features feed a multi-task prediction head that outputs five values simultaneously:
  * steering in [-1, +1], providing the primary lateral steering command.
  * throttle in [0, 1], controlling forward speed.
  * left_wheel and right_wheel in [-1, +1], used during training as auxiliary supervision to reinforce differential-drive kinematics.
  * recov_logit, a raw logit estimating the probability that the robot is off-center and performing a recovery maneuver.
An Auxiliary Multi-Horizon Lookahead Head predicts future steering commands at within contiguous episodes to anticipate upcoming S-curve reversals before entry.
5. Differential Kinematic Actuation: At runtime, the controller compares instantaneous steering against the lookahead predictions. When an upcoming chicane sign-flip or large steering delta is detected, an asymmetric attack-decay envelope smoothly reduces speed by up through the inflection point, while active recovery states boost steering gain. The resulting steering and throttle values are passed to a differential kinematic mixer matched with the data collection controller and transmitted to the Waveshare MotorHAT over I2C.

## Architectural Evolution

In the initial iterations a standard ResNet-18 architecture operating on single-frame RGB (3 × 224 × 224) images was evaluated. Despite achieving low validation loss offline on static datasets, it underperformed in real-world closed-loop track tests and was replaced by the current Sequential MobileNetV3-Small design for four reasons:

1. Inference Latency and Control Loop Lag: ResNet-18 processing 224 × 224 RGB inputs imposed heavy memory bandwidth and compute overhead on the Jetson Nano's GPU. Combined with Python/OpenCV RGB preprocessing, inference latency caused the control loop to drop below the target 20 Hz, introducing severe phase lag that made the robot react late to sharp turns and overshoot S-chicanes.
2. Lack of Temporal Dynamics (Single-Frame Blindness): A single static RGB frame does not convey vehicle velocity, momentum, or angular yaw rate. Without temporal history, ResNet could not distinguish between entering a corner at low speed versus drifting rapidly toward the track boundary, leading to oscillatory steering and poor chicane transitions.
3. Color Overfitting and Lighting Sensitivity: RGB models tend to rely on color cues and floor reflections. Under varying indoor ambient lighting and shadows, color shifts degraded generalization. Switching to single-channel grayscale forced the network to rely on structural contrast and track edge geometry while cutting memory footprint.
4. Parameter Efficiency for Embedded Edge Deployment: Replacing ResNet-18 with MobileNetV3-Small at 96 × 96 resolution reduced inference time, freeing enough compute power to process a 4-frame temporal stack.

Once the grayscale MobileNetV3-Small foundation was established, three iterative releases addressed specific failure modes observed during track testing:
**Version 1: Sequential 4 × 96 × 96 Grayscale Baseline**
- Design: Adapted ImageNet-pretrained MobileNetV3-Small to 4 grayscale frames (averaging RGB stem kernels and scaling by 3/4), collapsed the 576 × 3 × 3 backbone output via `AdaptiveAvgPool2d(1)`, and trained a 5-output control head for 30 epochs across 8,093 moving frames.
- Limitations Identified: Field testing revealed three bottlenecks: (1) Global Average Pooling destroyed left/right and near/far spatial layout; (2) slight directional imbalance between CW (3,913 frames) and CCW (4,180 frames) introduced turning bias; and (3) a wide threshold produced flat gradients near zero steering, limiting centerline precision on straights.

**Version 2: Dataset Parity Expansion & Optimization Refinement**
- Dataset Expansion: Added 20 driving episodes to reach 10,508 valid frames across 89 episodes with exact directional balance and increased recovery maneuver coverage to eliminate asymmetric cornering bias.
- Tightened Centerline Loss and Gamma Augmentation: to enforce steeper gradients around zero steering for crisper straight-line tracking, and added sequence-consistent gamma augmentation to simulate non-linear CMOS sensor response under varying ambient light.
- Extended Training: Increased training to 45 epochs with a 3-epoch linear warmup, doubled weight decay and Dropout to stabilize the 4-channel stem and prevent overfitting.
- Limits: While straight-line tracking improved, Global Average Pooling still caused spatial myopia, and uniform sample weighting under-penalized rapid counter-steering transitions in S-chicanes.

**Version 3: Spatial 3×3 CoordConv, Chicane-Weighted Loss and Multi-Horizon Lookahead**
- Preservation of the 3 × 3 Spatial Grid + 2D CoordConv: Replaced Global Average Pooling with the full 576 × 3 × 3 feature grid concatenated with normalized coordinates. This allows the network to distinguish far-horizon curve entry (row 0) from near-bumper lane offset (row 2) and left - right track boundaries.
- Multi-Horizon Lookahead and Chicane-Weighted Dynamic Loss: Added future_head to predict steering and scaled per-sample steering gradients proportional to upcoming steering. Because S-curve reversals represent a small fraction of total frames, dynamic gradient amplification forces rapid, phase-accurate counter-steering.
- Selective Temporal Inertia Dropout: On steady segments the 4-frame input stack is replaced during training with 4 copies of the current frame with probability 0.30. This breaks straight-line steering inertia (eliminating weaving) while keeping full 4-frame motion cues intact during rapid turns.
- Predictive Chicane Speed Modulation: Uses the lookahead outputs at runtime to pre-brake by up to 25% before entering the second apex of an S-chicane, preventing mechanical overshoot.
- Sensor Gain Lock, Dataset Curation and Standalone Runtime: Locked analog/ISP gains, excluded degenerate zero-steering episodes, stratified validation splits, accelerated training with VRAM frame caching and FP16 AMP, and replaced `torchvision` at runtime with a self-contained pure-PyTorch MobileNetV3-Small builder for full JetPack compatibility.

### Hardware Requirements

* Robot: NVIDIA JetBot equipped with an NVIDIA Jetson Nano (4GB) and a Waveshare MotorHAT motor driver board (I2C address 0x60).
* Visual Sensor: Wide-angle CSI camera Sony IMX219 (160° FOV).
* Power Supply: 18650 Li-Ion battery pack (keeping the charge above 70% during testing is strongly recommended to prevent voltage sag and GPU power throttling).
* Controller (for data collection): USB/Bluetooth gamepad connected to your PC.
* Development PC: Computer with an NVIDIA GPU (CUDA) for fast neural network training (CPU training is also supported, even if slower).

### Software Requirements

* On the JetBot (Jetson Nano): JetPack (Ubuntu 18.04/20.04, CUDA, GStreamer with `nvarguscamerasrc` and `nvvidconv`), Python 3, PyTorch, `numpy`, `qwiic`, and the `jetbot` library.
* On the PC: Python 3.8+, `torch`, `torchvision`, `pandas`, `numpy`, `pillow`, and `matplotlib`.

## Setup and Execution

### Powering On and Connecting to the JetBot

1. Power on the JetBot: Connect the battery pack and wait approximately 45–60 seconds for the operating system to boot. The onboard OLED display will show the Wi-Fi IP address assigned by your router.
2. First-time setup or changing Wi-Fi networks (optional):
   If the JetBot is not yet connected to the Wi-Fi network, connect it to the PC using a Micro-USB data cable, open a terminal, and connect via SSH over the fixed USB IP:

   ```bash
   ssh jetbot@192.168.55.1
   ```

   *(Default password: `jetbot`)*. Once logged in, connect the JetBot to the Wi-Fi network:

   ```bash
   nmcli device wifi rescan
   sudo nmcli device wifi connect "WIFI_SSID" password "WIFI_PASSWORD"
   ```

   Unplug the USB cable and read the new IP address displayed on the OLED screen.
3. Connect via SSH over Wi-Fi:

   ```bash
   ssh jetbot@<JETBOT_IP_ADDRESS>
   ```

   Navigate to the project directory.

### Hardware Performance Optimization

**Important:** Run this command every time the JetBot is powered on or rebooted. By default, the Jetson Nano boots in a power-saving profile with dynamic clock scaling, which introduces inference lag during autonomous driving.

From the host SSH terminal (`jetbot@...`), run:

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
```

This sets the maximum power mode (10W) and locks the CPU and GPU clocks to their highest stable frequencies.

### Manual Driving and Data Collection

1. Connect the gamepad to the PC and launch the data collection script on the JetBot:

   ```bash
   python3 collect_real_data.py
   ```

2. Open the web interface URL printed in the terminal in the PC browser: `http://<JETBOT_IP_ADDRESS>:8080`.
3. How the fata are recorded:
   * Balanced driving episodes in both clockwise and counter-clockwise directions.
   * Drive along the center of the lane.
   * Active off-track recovery maneuvers back toward the center.

### Neural Network Training

1. The project directory should contain:
   * `dataset_gray_cw/labels.csv` along with its corresponding image folder
   * `dataset_gray_ccw/labels.csv` along with its corresponding image folder
2. Launch training from the PC terminal:

   ```bash
   python train_bc_real.py
   ```

3. The script automatically preloads all unique frames into RAM, performs an episode-level 80% Train / 20% Validation split (stratified across clockwise and counter-clockwise), and trains for 45 epochs, saving the checkpoint with the lowest physical control MAE in `best_bc_mobilenetv3_seq96.pth`.
4. Copy the generated `best_bc_mobilenetv3_seq96.pth` file into the project directory on the JetBot (via `scp` or JupyterLab):

   ```bash
   scp best_bc_mobilenetv3_seq96.pth jetbot@<JETBOT_IP_ADDRESS>:/path/to/project/
   ```

### Autonomous Track Driving (Evaluation)

1. Place the JetBot in the center of the track facing your chosen direction.
2. From the SSH terminal on the JetBot, start the evaluation script:

   ```bash
   python3 eval_bc_real.py
   ```

   (For safety, the robot starts in the PAUSED state).
3. Open the telemetry and control dashboard in the PC browser:

   ```text
   http://<JETBOT_IP_ADDRESS>:8080
   ```

4. **Controls:**
   * `Spacebar` (in terminal or browser) or `Pause / Resume` button: Toggles autonomous driving on or off. Every time autopilot is paused or resumed, the 4-frame temporal buffer is automatically cleared.
   * `Stop` button: Immediate emergency stop.
   * `Q` in the terminal (or `Ctrl + C`): Safely stops the motors, releases the CSI camera pipeline, and shuts down the script.

## Technical Details of the Network and Pipeline

* Spatio-Temporal Input (4 × 96 × 96): By stacking 4 grayscale frames captured 50 ms apart and preserving the backbone grid concatenated with normalized spatial coordinates the network simultaneously resolves near-bumper lane alignment, far-horizon curvature, and angular velocity.
- Selective Temporal Inertia Dropout: During training, on steady segments the 4-frame stack is replaced with 4 copies of the current frame with probability 0.30, preventing straight-line oscillation while retaining full 4-frame motion cues in corners and chicanes.
* Zero Data Leakage Splitting: Train/Validation splitting is performed strictly at the whole episode level rather than individual sliding windows, preventing adjacent windows (which share 3 out of 4 frames) from leaking across sets.
* Sequence Consistent Augmentation: Brightness, contrast, gamma, rotation, translation and horizontal flipping are sampled once per 4-frame window and applied identically across all frames. When horizontally flipped, the steering label is negated and left/right wheel speeds are swapped to preserve physical consistency.
* Multi-Task Loss Function: Combines `SmoothL1Loss(beta=0.04)` weighted across steering, throttle and differential wheels with `BCEWithLogitsLoss` (using `0.05` label smoothing) on the auxiliary recovery head.
* 1:1 Kinematic Alignment: collecting and evaluating data have the same constants and asymmetric differential drive mixer (outer wheel boost, inner wheel reduction during forward turns) to prevent DC motor stall at low speeds.

## Common Issues

* Error No frames received from CSI camera on startup:
  The NVIDIA camera daemon is locked from an improperly terminated previous session. Restart it on the host with:

  ```bash
  sudo systemctl restart nvargus-daemon
  ```

* The JetBot reacts late in corners or temporarily ignores commands:
  1. Check the battery charge: below 55–60%, motor current spikes cause voltage sag and Jetson Nano power throttling. Recharge the battery pack.
  2. Verify that `sudo nvpmodel -m 0 && sudo jetson_clocks` was executed after the last reboot.
  3. Confirm in the terminal output that the control loop runs steadily near `20.0Hz (Inf:10-15ms)`.
* Understeering in S-chicanes:
  In `eval_bc_real.py`, slightly increase the steering gain by setting `STEER_GAIN` from `1.0` to `1.10`–`1.15`.
* The robot stalls on carpets or uneven surfaces:
  In `eval_bc_real.py`, ensure `MAX_SPEED` is at least `0.14` and the battery pack is well charged.