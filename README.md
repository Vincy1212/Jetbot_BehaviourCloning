# Autonomous Track Navigation on NVIDIA JetBot with Behavioral Cloning

End-to-end autonomous driving on the NVIDIA JetBot (Jetson Nano + CSI IMX219 camera) using **Spatio-Temporal Behavioral Cloning**. The system captures sequences of 4 consecutive grayscale frames (`4 × 96 × 96`) at 20 Hz and uses a **Spatial 3×3 CoordConv + Multi-Horizon Lookahead MobileNetV3-Small** neural network to predict steering angle, throttle, differential wheel speeds, recovery maneuver probability, and upcoming future steering (`t+2`, `t+4`) in real time.

## System Architecture

To guarantee a steady 20 Hz control loop (one full cycle every 50 ms) within the 4 GB of unified memory on the NVIDIA Jetson Nano without phase lag, the system implements a deterministic, zero-overhead pipeline from camera frames to physical motor commands:

1. **Hardware-Locked CSI Camera Acquisition**: The IMX219 CSI camera captures a 720p video stream at 30 FPS via GStreamer (`nvarguscamerasrc` → `nvvidconv`), with locked exposure bounds (`5 ms – 33.3 ms`), analog sensor gain (`1 – 16`), and ISP digital gain (`1 – 8`) to prevent motion blur, frame-rate drops, and auto-gain exposure spikes across high-contrast light/shadow transitions. Each frame is downscaled and converted directly on the GPU to a `96 × 96` single-channel `GRAY8` image.
2. **Spatio-Temporal Tensor Construction**: The control loop runs at a fixed rate of 20 Hz and maintains a sliding temporal buffer containing the four most recent consecutive frames `[t-3, t-2, t-1, t]`. Stacking them along the channel dimension produces a `(1, 4, 96, 96)` input tensor representing a 200 ms kinematic history, enabling the network to infer both track geometry and vehicle motion dynamics (velocity and angular yaw rate).
3. **Spatial 3×3 CoordConv Feature Extraction**:
   - The 4-channel sequence is processed by a standalone MobileNetV3-Small backbone whose first convolutional layer is adapted to accept four grayscale input channels instead of 3-channel RGB.
   - Rather than collapsing spatial geometry via Global Average Pooling, the network preserves the full `576 × 3 × 3` spatial feature grid (where row 0 encodes the far lookahead horizon and row 2 encodes near-bumper alignment), concatenates a normalized 2D coordinate grid `(y_horizon, x_lateral) ∈ [-1, 1]²` (`578 × 3 × 3`), and compresses it via a `1×1` spatial neck (`Conv2d(578, 64) → BatchNorm2d → Hardswish → Flatten`) into `64 × 3 × 3 = 576` spatially-explicit features.
4. **Dual-Head Multi-Task & Multi-Horizon Control Prediction**:
   - **Primary Control Head**: Predicts five instantaneous outputs simultaneously:
     - `steering` in `[-1, +1]`, providing the primary lateral steering command.
     - `throttle` in `[0, 1]`, controlling forward drive.
     - `left_wheel` and `right_wheel` in `[-1, +1]`, used during training as auxiliary supervision to reinforce differential-drive kinematics.
     - `recov_logit`, a raw logit estimating the probability that the robot is off-center and executing a recovery maneuver.
   - **Auxiliary Multi-Horizon Lookahead Head (`future_head`)**: Predicts future steering commands at `t+2` (~100 ms) and `t+4` (~200 ms) to anticipate upcoming S-curve reversals before entry.
5. **Predictive Lookahead Speed Modulation & Differential Kinematic Actuation**:
   - At runtime, the controller compares instantaneous steering against the `t+2` and `t+4` lookahead predictions. When an upcoming chicane sign-flip or sharp steering gradient is detected, an asymmetric attack-decay speed envelope smoothly reduces vehicle speed by up to **25%** (`CHICANE_MAX_SLOWDOWN = 0.25`) through the inflection point, while active recovery states (`recov_prob > 0.50`) boost steering gain by up to **+15%**.
   - The resulting steering and throttle values are passed to a differential kinematic mixer matched 1:1 with the data collection controller (outer wheel boost `1.4×`, inner wheel reduction `0.6×`, and corner braking) and transmitted to the Waveshare MotorHAT over I2C.

## Architectural Evolution

The system evolved through three distinct engineering iterations to overcome embedded compute bottlenecks and real-world closed-loop driving challenges:

1. **ResNet-18 RGB Baseline → 4×96×96 Grayscale MobileNetV3-Small (`v1`)**:
   - Single-frame RGB (`3 × 224 × 224`) ResNet-18 models suffered from high memory bandwidth overhead on the Jetson Nano (dropping below 12 Hz and introducing severe phase lag), sensitivity to lighting/color reflections, and single-frame temporal blindness (inability to perceive velocity or yaw momentum).
   - Switching to a 4-frame `96 × 96` grayscale MobileNetV3-Small pipeline cut visual memory bandwidth by 16×, locked a deterministic 20 Hz control rate, and injected 200 ms of motion history.
2. **Dataset Parity & Optimization Refinement (`v2`)**:
   - Expanded the dataset from 8,093 to 10,508 moving frames across 89 episodes with exact directional balance (50.0% CW / 50.0% CCW) and 39.2% recovery coverage, while introducing sequence-consistent gamma augmentation (`γ ∈ [0.85, 1.15]`), linear learning-rate warmup, and tightened centerline loss (`SmoothL1Loss` `beta = 0.04`).
3. **Spatial 3×3 CoordConv, Chicane-Weighted Loss & Multi-Horizon Lookahead (`v3`)**:
   - Eliminated spatial myopia caused by Global Average Pooling by preserving the `3 × 3` feature grid with explicit 2D CoordConv coordinates.
   - Added **Selective Temporal Inertia Dropout** (`p = 0.30` on steady segments) to eliminate straight-line weaving while keeping full 4-frame dynamics during turns.
   - Introduced dynamic chicane loss weighting (`1.0×` to `4.5×` on high-jerk reversals) and closed-loop predictive speed modulation using `t+2` / `t+4` lookahead outputs.

### Hardware Requirements

- **Robot**: NVIDIA JetBot equipped with an NVIDIA Jetson Nano (4 GB) and a Waveshare MotorHAT motor driver board (I2C address `0x60`).
- **Visual Sensor**: Wide-angle CSI camera Sony IMX219 (160° FOV).
- **Power Supply**: 18650 Li-Ion battery pack (keeping the charge above 70% during testing is strongly recommended to prevent voltage sag and GPU power throttling).
- **Controller (for data collection)**: USB/Bluetooth gamepad connected to your PC.
- **Development PC**: Computer with an NVIDIA GPU (CUDA) for fast FP16 mixed-precision training (CPU training is also supported, though slower).

### Software Requirements

- **On the JetBot (Jetson Nano)**: JetPack (Ubuntu 18.04/20.04, CUDA, GStreamer with `nvarguscamerasrc` and `nvvidconv`), Python 3, PyTorch, `numpy`, `traitlets`, `qwiic`, `opencv-python` (for data collection HUD), and the `jetbot` library. *(Note: `eval_bc_real.py` uses a self-contained pure-PyTorch MobileNetV3-Small builder and does not require `torchvision` on the Jetson Nano.)*
- **On the PC**: Python 3.8+, `torch`, `torchvision`, `pandas`, `numpy`, `pillow`, and `matplotlib`.

## Setup and Execution

### Powering On and Connecting to the JetBot

1. **Power on the JetBot**: Connect the battery pack and wait approximately 45–60 seconds for the operating system to boot. The onboard OLED display will show the Wi-Fi IP address assigned by your router.
2. **First-time setup or changing Wi-Fi networks (optional)**:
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
3. **Connect via SSH over Wi-Fi**:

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

1. Connect the gamepad to the PC and launch the data collection script on the JetBot specifying the track direction (`cw` for clockwise or `ccw` for counter-clockwise):

   ```bash
   python3 collect_real_data.py --dir cw
   ```

   *(Run a second session with `--dir ccw` to build a balanced bidirectional dataset.)*
2. Open the web interface URL printed in the terminal in the PC browser: `http://<JETBOT_IP_ADDRESS>:8080`.
3. **How the data are recorded**:
   - Record balanced driving episodes in both clockwise (`cw`) and counter-clockwise (`ccw`) directions.
   - Drive smoothly along the center of the lane (`A` / `R` toggles recording; `B` / `Z` undoes the last 1.5 seconds if a mistake occurs).
   - Toggle the Recovery Tag (`Y` / `C`) to record active off-track recovery maneuvers steering smoothly back toward the center.

### Neural Network Training

1. The project directory on the PC should contain:
   - `dataset_gray_cw/labels.csv` along with its corresponding `images/` folder
   - `dataset_gray_ccw/labels.csv` along with its corresponding `images/` folder
2. Launch training from the PC terminal:

   ```bash
   python train_bc_real.py
   ```

3. The script automatically caches all unique `96 × 96` `uint8` frames directly in GPU VRAM (~92 MB), filters out degenerate zero-steering episodes, performs a 2-way stratified episode-level 80% Train / 20% Validation split across `(direction, is_recovery)`, and trains for 40 epochs using FP16 Mixed Precision (AMP), saving the best checkpoint (`best_bc_mobilenetv3_seq96.pth`) and loss plot (`training_curve_mobilenetv3_seq96.png`).
4. Copy the generated checkpoint file into the project directory on the JetBot (matching the filename expected by `eval_bc_real.py`, e.g., `best_bc_mobilenetv3_seq96_v3.pth`):

   ```bash
   scp best_bc_mobilenetv3_seq96.pth jetbot@<JETBOT_IP_ADDRESS>:/path/to/project/best_bc_mobilenetv3_seq96_v3.pth
   ```

### Autonomous Track Driving (Evaluation)

1. Place the JetBot in the center of the track facing your chosen direction.
2. From the SSH terminal on the JetBot, start the evaluation script:

   ```bash
   python3 eval_bc_real.py
   ```

   *(For safety, the robot starts in the `PAUSED` state.)*
3. Open the lightweight telemetry and control dashboard in the PC browser (video streaming is intentionally disabled during evaluation to preserve maximum loop determinism):

   ```text
   http://<JETBOT_IP_ADDRESS>:8080
   ```

   The dashboard displays live loop frequency (`Hz`), GPU inference latency (`ms`), instantaneous and `t+4` lookahead steering (`Steering / Fut`), dynamic speed scale (`100%` down to `75%` in chicanes/recovery), recovery probability, and L/R motor commands.
4. **Controls**:
   - `Spacebar` (in terminal or browser) or `Pause / Resume` button: Toggles autonomous driving on or off. Every time autopilot is paused or resumed, the 4-frame temporal buffer is automatically cleared and Python garbage collection is toggled to prevent runtime GC stalls.
   - `Stop` button: Immediate emergency stop.
   - `Q` in the terminal (or `Ctrl + C`): Safely stops the motors, releases the CSI camera pipeline, and shuts down the script.

## Technical Details of the Network and Pipeline

- **Spatio-Temporal Input (`4 × 96 × 96`) & Spatial `3×3` CoordConv**: By stacking 4 grayscale frames captured 50 ms apart and preserving the `576 × 3 × 3` backbone grid concatenated with normalized `(y, x)` spatial coordinates (`578 × 3 × 3 → Conv1×1(64) → 576`), the network simultaneously resolves near-bumper lane alignment, far-horizon curvature, and angular velocity.
- **Selective Temporal Inertia Dropout**: During training, on steady/straight segments (`|steer_t - steer_{t-3}| < 0.35`), the 4-frame stack is replaced with 4 copies of the current frame with probability `0.30`. This prevents straight-line weaving caused by over-reliance on past steering momentum while preserving true 4-frame motion cues during rapid chicane entries.
- **Zero Data Leakage Stratified Splitting**: Train/Validation splitting is performed strictly at the whole-episode level stratified by both `(direction, is_recovery)`, preventing adjacent sliding windows (which share 3 out of 4 frames) from leaking across sets.
- **Sequence-Consistent Augmentation**: Brightness (`±25%`), contrast (`±25%`), gamma (`γ ∈ [0.85, 1.15]`), affine jitter (`±2.5°`, `±2.5 px`, scale `[0.97, 1.03]`, neutral mid-gray `fill=0.45`), and horizontal flipping are sampled once per 4-frame window and applied identically across all frames. When horizontally flipped, both current steering and future lookahead steering targets (`t+2`, `t+4`) are negated and left/right wheel speeds are swapped.
- **Chicane-Weighted Multi-Task & Multi-Horizon Loss**: Combines `SmoothL1Loss(beta=0.045)` dynamically weighted from `1.0×` (straights) to `4.5×` proportional to upcoming steering reversal (`|steer_{t+2} - steer_t|`) across instantaneous and lookahead steering heads, together with throttle/wheel losses and `BCEWithLogitsLoss` (`0.05` label smoothing) on the recovery head.
- **1:1 Kinematic Alignment & Predictive Speed Control**: Data collection and evaluation share identical speed/steering constants and an asymmetric differential-drive mixer (`1.4×` outer wheel boost, `0.6×` inner wheel reduction during forward turns) to prevent inner DC motor stall, augmented at runtime by `t+2` / `t+4` lookahead speed modulation.

## Common Issues

- **Error `No frames received from CSI camera` on startup**:
  The NVIDIA camera daemon is locked from an improperly terminated previous session. Restart it on the host with:

  ```bash
  sudo systemctl restart nvargus-daemon
  ```

- **The JetBot reacts late in corners or temporarily ignores commands**:
  1. Check the battery charge: below 55–60%, motor current spikes cause voltage sag and Jetson Nano power throttling. Recharge the battery pack.
  2. Verify that `sudo nvpmodel -m 0 && sudo jetson_clocks` was executed after the last reboot.
  3. Confirm in the terminal output that the control loop runs steadily near `20.0Hz (Inf:10-15ms)`.
- **Understeering or entering S-chicanes too fast**:
  In `eval_bc_real.py`, tune `CHICANE_MAX_SLOWDOWN` (default `0.25`, i.e., up to 25% slowdown when a `t+2`/`t+4` reversal is detected) or slightly increase `STEER_GAIN` from `1.0` to `1.10`–`1.15`.
- **The robot stalls on carpets or uneven surfaces**:
  In `eval_bc_real.py`, ensure `MAX_SPEED` is at least `0.14`, `MIN_THROTTLE` is at least `0.05`, and the battery pack is well charged.
