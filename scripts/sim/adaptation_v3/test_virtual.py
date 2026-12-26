import os
import time
import argparse
from collections import deque
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models
import pybullet as p
import pybullet_data

# Command-line arguments matching collect_bc_data.py and train_bc_virtual.py
parser = argparse.ArgumentParser(description="Test virtual MobileNetV3-Small v3 (Lookahead Speed Control) in PyBullet.")
parser.add_argument(
    "--dir",
    type=str,
    default="cw",
    choices=["cw", "ccw"],
    help="Initial track driving direction for start/spawn orientation: 'cw' or 'ccw' (default: cw).",
)
parser.add_argument(
    "--model",
    type=str,
    default="both",
    choices=["cw", "ccw", "both"],
    help="Trained v3 checkpoint to load: 'cw', 'ccw', or 'both' (default: both).",
)
args = parser.parse_args()
TRACK_DIRECTION = args.dir
MODEL_MODE = args.model

# Real Turbo Racing mat dimensions (150 cm x 100 cm, 1.5:1 aspect ratio) matching collect_bc_data.py
MAT_W = 1.50
MAT_H = 1.00
TEX_W = 1800
TEX_H = 1200
ROAD_HALF_PX = 130

# Input format, kinematics, and lookahead control aligned 1:1 with eval_bc_real.py (v3)
IMG_SIZE = 96
SEQ_LEN = 4
MAX_SPEED = 0.40
STEER_SENSITIVITY = 0.55
STEER_GAIN = 1.0
STEER_SMOOTHING = 0.85          # Lower to 0.45-0.60 if steering feels overly twitchy
MIN_THROTTLE = 0.05
CHICANE_MAX_SLOWDOWN = 0.25

# Downward-tilted wide-FOV camera mount matching collect_bc_data.py
CAM_PITCH_DEG = 65.0
CAM_FOV = 90.0

# PyBullet steps at 240 Hz; running inference every 12 steps yields an exact 20 Hz control loop
CAPTURE_EVERY_N_STEPS = 12
CAM_PAN_SPEED = 0.025
CAM_ZOOM_SPEED = 0.04

# Resolve simulator assets and trained model checkpoint relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
URDF_PATH = os.path.join(script_dir, "jetbot.urdf")
TEXTURE_PATH = os.path.join(script_dir, "custom_jetbot_track.png")
MODEL_PATH = os.path.join(script_dir, f"best_bc_mobilenetv3_seq96_virtual_v3_{MODEL_MODE}.pth")


# Spatio-temporal MobileNetV3-Small with 3x3 CoordConv neck and multi-horizon lookahead head (t+2, t+4)
class MobileNetV3SmallSequentialBC(nn.Module):
    def __init__(self, seq_len=SEQ_LEN):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=None)

        # Adapt the input stem from 3 RGB channels to seq_len stacked grayscale frames
        old_conv = backbone.features[0][0]
        backbone.features[0][0] = nn.Conv2d(
            in_channels=seq_len,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        self.visual_features = backbone.features

        # Normalized 2D coordinate grid (y_horizon, x_lateral) preserving spatial awareness on the 3x3 map
        gy, gx = torch.meshgrid(torch.linspace(-1.0, 1.0, 3), torch.linspace(-1.0, 1.0, 3), indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gy, gx], dim=0).unsqueeze(0))

        self.spatial_neck = nn.Sequential(
            nn.Conv2d(576 + 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(inplace=True),
            nn.Flatten(),
        )

        # Primary control head: [steering, throttle, left_wheel, right_wheel, recovery_logit]
        self.head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 160),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(160, 5),
        )

        # Auxiliary lookahead head predicting future steering at [t+2, t+4] for chicane anticipation
        self.future_head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, 2),
        )

    def forward(self, stacked_frames):
        fmap = self.visual_features(stacked_frames)
        coords = self.coord_grid.expand(fmap.size(0), -1, -1, -1)
        spatial_feats = self.spatial_neck(torch.cat([fmap, coords], dim=1))
        raw = self.head(spatial_feats)
        future_steer = torch.tanh(self.future_head(spatial_feats))

        return torch.cat([
            torch.tanh(raw[:, 0:1]),
            torch.sigmoid(raw[:, 1:2]),
            torch.tanh(raw[:, 2:4]),
            raw[:, 4:5],
            future_steer,
        ], dim=1)


# Real-time inference wrapper managing the 4-frame sliding grayscale buffer and normalization
class VirtualJetBotController:
    def __init__(self, ckpt_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.frame_buffer = deque(maxlen=SEQ_LEN)

        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model = MobileNetV3SmallSequentialBC(seq_len=SEQ_LEN).to(self.device)
        self.model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
        self.model.eval()

    # Clears stale temporal history whenever the robot pauses, resets, or reverses direction
    def reset(self):
        self.frame_buffer.clear()

    @torch.no_grad()
    def predict(self, frame_gray):
        t_img = torch.from_numpy(frame_gray).to(self.device, dtype=torch.float32).div_(255.0)
        t_img = (t_img - 0.449) / 0.226

        # Replicate the first frame across all slots immediately after a buffer reset
        if not self.frame_buffer:
            self.frame_buffer.extend([t_img] * SEQ_LEN)
        else:
            self.frame_buffer.append(t_img)

        seq = torch.stack(list(self.frame_buffer), dim=0).unsqueeze(0)
        out = self.model(seq)[0].clone()
        out[4] = torch.sigmoid(out[4])  # Convert raw recovery logit to [0, 1] probability
        return out.cpu().numpy()


# Generates a closed Catmull-Rom spline with tangent continuity from normalized waypoints
def interpolate_track(points, samples_per_seg=80):
    n = len(points)
    curve = []
    for i in range(n):
        p0 = points[(i - 1) % n]
        p1 = points[i]
        p2 = points[(i + 1) % n]
        p3 = points[(i + 2) % n]
        t = np.linspace(0, 1, samples_per_seg, endpoint=False)[:, None]
        curve.append(0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t ** 2)
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t ** 3)
        ))
    return np.vstack(curve)


# Reconstructs the exact 1200-point arc-length-uniform centerline matching collect_bc_data.py
def get_track_centerline():
    waypoints = np.array([
        [0.52, 0.85], [0.34, 0.85], [0.18, 0.82], [0.15, 0.68],
        [0.29, 0.62], [0.44, 0.58], [0.42, 0.44], [0.26, 0.41],
        [0.16, 0.30], [0.22, 0.16], [0.42, 0.15], [0.64, 0.15],
        [0.80, 0.18], [0.86, 0.34], [0.84, 0.51], [0.72, 0.54],
        [0.66, 0.66], [0.71, 0.82],
    ], dtype=np.float64)

    dense = interpolate_track(waypoints * np.array([TEX_W, TEX_H]), samples_per_seg=80)
    seg_lens = np.linalg.norm(np.diff(np.vstack([dense, dense[0]]), axis=0), axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    uniform_s = np.linspace(0, cum_len[-1], 1200, endpoint=False)

    pts = np.column_stack([
        np.interp(uniform_s, cum_len, np.append(dense[:, 0], dense[0, 0])),
        np.interp(uniform_s, cum_len, np.append(dense[:, 1], dense[0, 1])),
    ])
    start_idx = int(np.argmin(np.linalg.norm(pts - np.array([0.52 * TEX_W, 0.85 * TEX_H]), axis=1)))
    return pts, start_idx


# Differential drive mixer identical to collect_bc_data.py and eval_bc_real.py (v3)
def compute_wheel_commands(steer, throttle, speed_limit=MAX_SPEED):
    base_v = throttle * speed_limit * (1.0 - 0.30 * abs(steer))
    turn_v = steer * STEER_SENSITIVITY * speed_limit

    if base_v > 0.01:
        outer, inner = (1.4, 0.6) if turn_v >= 0 else (0.6, 1.4)
        left_cmd = base_v + outer * turn_v
        right_cmd = base_v - inner * turn_v
    else:
        left_cmd = base_v + turn_v
        right_cmd = base_v - turn_v

    return float(np.clip(left_cmd, -1.0, 1.0)), float(np.clip(right_cmd, -1.0, 1.0))


# Initialize neural controller and track centerline
controller = VirtualJetBotController(MODEL_PATH)
print(f"Loaded '{MODEL_PATH}' ({SEQ_LEN}x{IMG_SIZE}x{IMG_SIZE} v3) on: {controller.device} | Test Dir: {TRACK_DIRECTION.upper()}")

track_pts_px, start_idx = get_track_centerline()

# Initialize PyBullet GUI world
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

robot_id = p.loadURDF(URDF_PATH, basePosition=[0, 0, 0.05])
lane_width_m = (2.0 * ROAD_HALF_PX / TEX_W) * MAT_W

# Build flat ground mesh with explicit 1:1 UV mapping for the track texture
hw, hh = MAT_W / 2.0, MAT_H / 2.0
floor_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hw, hh, 0.01])
floor_vis = p.createVisualShape(
    p.GEOM_MESH,
    vertices=[[-hw, hh, 0], [hw, hh, 0], [hw, -hh, 0], [-hw, -hh, 0]],
    indices=[0, 3, 2, 0, 2, 1],
    uvs=[[0, 1], [1, 1], [1, 0], [0, 0]],
    normals=[[0, 0, 1]] * 4,
)
floor_id = p.createMultiBody(0, floor_col, floor_vis, basePosition=[0, 0, -0.01])
p.changeVisualShape(floor_id, -1, textureUniqueId=p.loadTexture(TEXTURE_PATH), specularColor=[0.05, 0.05, 0.05])

# Convert pixel centerline coordinates to PyBullet world meters
track_m = np.column_stack([
    (track_pts_px[:, 0] / TEX_W - 0.5) * MAT_W,
    (0.5 - track_pts_px[:, 1] / TEX_H) * MAT_H,
])

if TRACK_DIRECTION == "ccw":
    track_m = track_m[::-1]
    start_idx = len(track_m) - 1 - start_idx


# Recomputes the start-line pose from the currently active track_m orientation
def update_start_pose():
    global START_POS, START_ORN
    p_start = track_m[start_idx]
    p_ahead = track_m[(start_idx + 5) % len(track_m)]
    START_POS = [float(p_start[0]), float(p_start[1]), 0.04]
    yaw = float(np.arctan2(p_ahead[1] - p_start[1], p_ahead[0] - p_start[0]))
    START_ORN = p.getQuaternionFromEuler([0.0, 0.0, yaw])


update_start_pose()
CAM_DIST = max(MAT_W, MAT_H) * 0.90

# Resolve joint and link IDs by name from the URDF
joints = {}
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    joints[info[1].decode("utf-8")] = i
    joints[info[12].decode("utf-8")] = i

LEFT_WHEEL = joints["left_wheel_hinge"]
RIGHT_WHEEL = joints["right_wheel_hinge"]
CAMERA_LINK = joints["camera_link"]

# Apply high lateral grip to drive wheels and zero friction to passive casters/chassis
for link in range(-1, p.getNumJoints(robot_id)):
    if link in (LEFT_WHEEL, RIGHT_WHEEL):
        p.changeDynamics(robot_id, link, lateralFriction=1.5, spinningFriction=0.02, rollingFriction=0.005)
    else:
        p.changeDynamics(robot_id, link, lateralFriction=0.0, spinningFriction=0.0, rollingFriction=0.0)


def set_motors(left, right, max_rad=16.0):
    p.setJointMotorControl2(robot_id, LEFT_WHEEL, p.VELOCITY_CONTROL, targetVelocity=left * max_rad, force=5.0)
    p.setJointMotorControl2(robot_id, RIGHT_WHEEL, p.VELOCITY_CONTROL, targetVelocity=right * max_rad, force=5.0)


def reset_to_start():
    p.resetBasePositionAndOrientation(robot_id, START_POS, START_ORN)
    p.resetBaseVelocity(robot_id, [0, 0, 0], [0, 0, 0])
    set_motors(0.0, 0.0)
    controller.reset()
    p.resetDebugVisualizerCamera(CAM_DIST, 0.0, -68.0, [0.0, 0.0, 0.0])


# Teleports the robot near a random lane border angled outward to stress-test recovery behavior
def spawn_off_center():
    idx = np.random.randint(0, len(track_m))
    p_curr = track_m[idx]
    p_next = track_m[(idx + 5) % len(track_m)]
    tangent = (p_next - p_curr) / (np.linalg.norm(p_next - p_curr) + 1e-8)
    normal = np.array([-tangent[1], tangent[0]])

    side = np.random.choice([-1.0, 1.0])
    pos = p_curr + normal * (side * np.random.uniform(0.55, 0.85) * lane_width_m * 0.5)
    yaw = np.arctan2(tangent[1], tangent[0]) + side * np.radians(np.random.uniform(18.0, 42.0))

    p.resetBasePositionAndOrientation(robot_id, [pos[0], pos[1], 0.06], p.getQuaternionFromEuler([0, 0, yaw]))
    p.resetBaseVelocity(robot_id, [0, 0, 0], [0, 0, 0])
    set_motors(0.0, 0.0)
    controller.reset()


# Rotates the robot 180 degrees in place and flips track_m so R/T respect the new driving direction
def reverse_direction_in_place():
    global TRACK_DIRECTION, track_m, start_idx
    TRACK_DIRECTION = "ccw" if TRACK_DIRECTION == "cw" else "cw"
    track_m = track_m[::-1]
    start_idx = len(track_m) - 1 - start_idx
    update_start_pose()

    pos, orn = p.getBasePositionAndOrientation(robot_id)
    _, _, yaw = p.getEulerFromQuaternion(orn)
    new_orn = p.getQuaternionFromEuler([0.0, 0.0, yaw + np.pi])
    p.resetBasePositionAndOrientation(robot_id, [pos[0], pos[1], max(pos[2], 0.045)], new_orn)
    p.resetBaseVelocity(robot_id, [0, 0, 0], [0, 0, 0])
    set_motors(0.0, 0.0)
    controller.reset()


def randomize_lighting():
    light_pos = [np.random.uniform(-4, 4), np.random.uniform(-4, 4), np.random.uniform(0.8, 4.5)]
    p.configureDebugVisualizer(lightPosition=light_pos)

    bright = np.random.uniform(0.50, 1.35)
    warm = np.random.uniform(-0.10, 0.10)
    tint = [
        float(np.clip(bright + warm, 0.35, 1.45)),
        float(np.clip(bright, 0.35, 1.45)),
        float(np.clip(bright - warm, 0.35, 1.45)),
        1.0,
    ]
    p.changeVisualShape(floor_id, -1, rgbaColor=tint)
    bg = float(np.clip(bright * 0.65, 0.20, 0.90))
    p.configureDebugVisualizer(rgbBackground=[bg, bg, bg])
    print(f"Lighting -> Brightness: {bright:.2f}")


# Captures a 96x96 grayscale frame using the exact camera offset and pitch of collect_bc_data.py
def get_camera_gray(size=IMG_SIZE):
    state = p.getLinkState(robot_id, CAMERA_LINK, computeForwardKinematics=True)
    pos = np.array(state[4])
    rot = np.array(p.getMatrixFromQuaternion(state[5])).reshape(3, 3)

    # Offset slightly forward and upward so the camera sees further down the track
    pos = pos + rot[:, 0] * 0.055 + rot[:, 2] * 0.025

    pitch = np.radians(CAM_PITCH_DEG)
    rot_pitch = np.array([
        [np.cos(pitch), 0.0, np.sin(pitch)],
        [0.0, 1.0, 0.0],
        [-np.sin(pitch), 0.0, np.cos(pitch)],
    ])
    cam_rot = rot @ rot_pitch

    view = p.computeViewMatrix(pos.tolist(), (pos + cam_rot[:, 0] * 0.5).tolist(), cam_rot[:, 2].tolist())
    proj = p.computeProjectionMatrixFOV(fov=CAM_FOV, aspect=1.0, nearVal=0.015, farVal=4.0)
    _, _, rgba, _, _ = p.getCameraImage(size, size, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL)

    rgb = np.reshape(rgba, (size, size, 4))[:, :, :3].astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def handle_keys():
    keys = p.getKeyboardEvents()
    cam = p.getDebugVisualizerCamera()
    yaw, pitch, dist, target = cam[8], cam[9], cam[10], list(cam[11])
    rad = np.radians(yaw)
    fwd = np.array([-np.sin(rad), np.cos(rad)])
    right = np.array([np.cos(rad), np.sin(rad)])
    moved = False

    if keys.get(p.B3G_UP_ARROW, 0) & p.KEY_IS_DOWN:
        target[0] += fwd[0] * CAM_PAN_SPEED
        target[1] += fwd[1] * CAM_PAN_SPEED
        moved = True
    if keys.get(p.B3G_DOWN_ARROW, 0) & p.KEY_IS_DOWN:
        target[0] -= fwd[0] * CAM_PAN_SPEED
        target[1] -= fwd[1] * CAM_PAN_SPEED
        moved = True
    if keys.get(p.B3G_LEFT_ARROW, 0) & p.KEY_IS_DOWN:
        target[0] -= right[0] * CAM_PAN_SPEED
        target[1] -= right[1] * CAM_PAN_SPEED
        moved = True
    if keys.get(p.B3G_RIGHT_ARROW, 0) & p.KEY_IS_DOWN:
        target[0] += right[0] * CAM_PAN_SPEED
        target[1] += right[1] * CAM_PAN_SPEED
        moved = True
    if keys.get(p.B3G_PAGE_UP, 0) & p.KEY_IS_DOWN:
        dist = max(0.25, dist - CAM_ZOOM_SPEED)
        moved = True
    if keys.get(p.B3G_PAGE_DOWN, 0) & p.KEY_IS_DOWN:
        dist = min(6.0, dist + CAM_ZOOM_SPEED)
        moved = True
    if moved:
        p.resetDebugVisualizerCamera(dist, yaw, pitch, target)

    return (
        bool(keys.get(p.B3G_SPACE, 0) & p.KEY_WAS_TRIGGERED),
        bool(keys.get(ord("r"), 0) & p.KEY_WAS_TRIGGERED),
        bool(keys.get(ord("t"), 0) & p.KEY_WAS_TRIGGERED),
        bool(keys.get(ord("o"), 0) & p.KEY_WAS_TRIGGERED),
        bool(keys.get(ord("1"), 0) & p.KEY_WAS_TRIGGERED),
        bool(keys.get(ord("q"), 0) & p.KEY_WAS_TRIGGERED),
    )


def main():
    reset_to_start()
    autopilot = True
    smooth_steer = chicane_hold = left_cmd = right_cmd = 0.0
    last_time = time.perf_counter()
    fps = 0.0
    step = 0
    window_title = f"JetBot Virtual v3 ({MODEL_MODE.upper()})"

    print(
        "\nControls: Space = Pause/Resume | R = Reset | T = Recovery Test | "
        "O = Reverse Direction | 1 = Random Light | Arrows/PgUpDn = Camera | Q = Quit\n"
    )

    try:
        while p.isConnected():
            toggle, reset, recov, reverse_dir, light, quit_sim = handle_keys()
            if toggle:
                autopilot = not autopilot
                smooth_steer = chicane_hold = 0.0
                controller.reset()
                print(f"Autopilot: {'ACTIVE' if autopilot else 'PAUSED'}")
            if reset:
                reset_to_start()
                smooth_steer = chicane_hold = 0.0
                print(f"Reset to start line ({TRACK_DIRECTION.upper()}).")
            if recov:
                spawn_off_center()
                smooth_steer = chicane_hold = 0.0
                print(f"Spawned off-center for recovery test ({TRACK_DIRECTION.upper()}).")
            if reverse_dir:
                reverse_direction_in_place()
                smooth_steer = chicane_hold = left_cmd = right_cmd = 0.0
                print(f"Direction reversed in place -> {TRACK_DIRECTION.upper()}")
            if light:
                randomize_lighting()
            if quit_sim:
                break

            if step % CAPTURE_EVERY_N_STEPS == 0:
                now = time.perf_counter()
                fps = 1.0 / max(now - last_time, 1e-6)
                last_time = now

                frame_gray = get_camera_gray(IMG_SIZE)
                recov_prob = fut_t4 = 0.0
                speed_scale = 1.0

                if autopilot:
                    pred = controller.predict(frame_gray)
                    raw_steer_pred = float(pred[0])
                    recov_prob = float(pred[4])
                    fut_t2 = float(pred[5])
                    fut_t4 = float(pred[6])

                    # Detect upcoming chicane S-reversals from lookahead steering deltas or sign flips
                    max_delta = max(abs(fut_t2 - raw_steer_pred), abs(fut_t4 - raw_steer_pred))
                    sign_flip = (raw_steer_pred * fut_t4 < -0.08) or (raw_steer_pred * fut_t2 < -0.08)
                    instant_chicane = np.clip((max_delta - 0.35) / 0.90, 0.0, 1.0)
                    if sign_flip:
                        instant_chicane = max(instant_chicane, 0.75)

                    # Fast attack on reversal detection, smooth decay over ~4 frames to stay stable mid-chicane
                    chicane_hold = max(instant_chicane, chicane_hold * 0.75)

                    recov_factor = np.clip((recov_prob - 0.50) * 2.0, 0.0, 1.0)
                    active_gain = STEER_GAIN * (1.0 + 0.15 * recov_factor)

                    speed_scale = 1.0 - max(CHICANE_MAX_SLOWDOWN * chicane_hold, 0.25 * recov_factor)
                    active_speed = MAX_SPEED * speed_scale

                    raw_steer = float(np.clip(raw_steer_pred * active_gain, -1.0, 1.0))
                    smooth_steer += STEER_SMOOTHING * (raw_steer - smooth_steer)
                    pred_throttle = float(np.clip(pred[1], MIN_THROTTLE, 1.0))
                    left_cmd, right_cmd = compute_wheel_commands(smooth_steer, pred_throttle, speed_limit=active_speed)
                else:
                    smooth_steer = chicane_hold = left_cmd = right_cmd = 0.0

                # Render upscaled grayscale preview with live telemetry overlay
                hud = cv2.cvtColor(cv2.resize(frame_gray, (288, 288), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
                cv2.rectangle(hud, (0, 0), (288, 48), (20, 20, 20), -1)
                cv2.putText(
                    hud,
                    f"{'RUN' if autopilot else 'PAUSE'} {TRACK_DIRECTION.upper()} | Spd:{speed_scale * 100:3.0f}% | {fps:.1f}Hz",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                    (0, 220, 0) if autopilot else (0, 200, 255), 2,
                )
                cv2.putText(
                    hud,
                    f"Str:{smooth_steer:+.2f} Fut:{fut_t4:+.2f} Rec:{recov_prob:.2f}",
                    (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1,
                )

                steer_x = int(144 + smooth_steer * 100)
                bar_color = (0, 165, 255) if speed_scale < 0.92 else (0, 255, 120)
                cv2.line(hud, (144, 270), (steer_x, 270), bar_color, 6)
                cv2.circle(hud, (144, 270), 4, (255, 255, 255), -1)

                cv2.imshow(window_title, hud)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            set_motors(left_cmd, right_cmd)
            p.stepSimulation()
            step += 1
            time.sleep(1.0 / 240.0)

    except KeyboardInterrupt:
        print("Simulation interrupted.")
    finally:
        cv2.destroyAllWindows()
        if p.isConnected():
            p.disconnect()
        print("Simulation closed.")


if __name__ == "__main__":
    main()