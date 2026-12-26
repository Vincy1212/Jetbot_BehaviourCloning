import os
import csv
import time
import argparse
import numpy as np
import cv2
import pygame
import pybullet as p
import pybullet_data

# Command-line argument matching collect_real_data.py
parser = argparse.ArgumentParser(description="Collect 96x96 grayscale sequential BC data in PyBullet.")
parser.add_argument(
    "--dir",
    type=str,
    default="cw",
    choices=["cw", "ccw"],
    help="Track driving direction: 'cw' (clockwise) or 'ccw' (anticlockwise).",
)
args = parser.parse_args()
TRACK_DIRECTION = args.dir

# Real Turbo Racing mat dimensions (150 cm x 100 cm, 1.5:1 aspect ratio)
MAT_W = 1.50
MAT_H = 1.00
TEX_W = 1800
TEX_H = 1200
ROAD_HALF_PX = 130

# Input format and kinematics aligned 1:1 with the real JetBot pipeline (collect_real_data.py)
IMG_SIZE = 96
MAX_SPEED = 0.40
STEER_SENSITIVITY = 0.55
STICK_DEADZONE = 0.22

# Downward-tilted wide-FOV camera mount matching the virtual setup
CAM_PITCH_DEG = 65.0
CAM_FOV = 90.0

# PyBullet steps at 240 Hz; capturing every 12 steps yields an exact 20 Hz dataset rate
CAPTURE_EVERY_N_STEPS = 12

# Observer 3D debug camera movement speeds
CAM_PAN_SPEED = 0.025
CAM_ZOOM_SPEED = 0.04

# Exact same CSV schema as collect_real_data.py
CSV_HEADER = [
    "episode_id", "frame_idx", "direction", "image_path",
    "steering", "throttle", "left_speed", "right_speed", "is_recovery",
]

# Resolve simulator assets and direction-specific dataset folders relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
URDF_PATH = os.path.join(script_dir, "jetbot.urdf")
TEXTURE_PATH = os.path.join(script_dir, "custom_jetbot_track.png")
DATASET_DIR = os.path.join(script_dir, f"bc_dataset_gray_{TRACK_DIRECTION}")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
CSV_PATH = os.path.join(DATASET_DIR, "labels.csv")

os.makedirs(IMAGES_DIR, exist_ok=True)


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
        pt = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t ** 2)
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t ** 3)
        )
        curve.append(pt)
    return np.vstack(curve)


# Procedurally generates the landscape mat texture always with CW directional arrows
def build_track_texture(save_path):
    rng = np.random.default_rng(42)

    # Sandy-beige and olive-green base matching the real mat aesthetic (BGR)
    img = np.full((TEX_H, TEX_W, 3), (96, 152, 186), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (TEX_W, TEX_H), (64, 128, 72), 95)
    noise = rng.integers(-6, 7, size=(TEX_H, TEX_W, 1), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Normalized [x, y] waypoints tracing the Turbo Racing track in CW order
    waypoints = np.array([
        [0.52, 0.85],  # Bottom straight (start line)
        [0.34, 0.85],
        [0.18, 0.82],
        [0.15, 0.68],  # Lower-left hairpin entry
        [0.29, 0.62],
        [0.44, 0.58],  # Inner left apex
        [0.42, 0.44],
        [0.26, 0.41],  # Upper-left chicane pocket
        [0.16, 0.30],
        [0.22, 0.16],  # Top-left corner
        [0.42, 0.15],  # Top straight
        [0.64, 0.15],
        [0.80, 0.18],  # Top-right corner
        [0.86, 0.34],
        [0.84, 0.51],  # Right outer bend
        [0.72, 0.54],  # Right inward dip
        [0.66, 0.66],
        [0.71, 0.82],  # Bottom-right exit
    ], dtype=np.float64)

    # Resample 1200 uniformly spaced points along the arc length
    dense = interpolate_track(waypoints * np.array([TEX_W, TEX_H]), samples_per_seg=80)
    seg_lens = np.linalg.norm(np.diff(np.vstack([dense, dense[0]]), axis=0), axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    uniform_s = np.linspace(0, cum_len[-1], 1200, endpoint=False)
    track_pts = np.column_stack([
        np.interp(uniform_s, cum_len, np.append(dense[:, 0], dense[0, 0])),
        np.interp(uniform_s, cum_len, np.append(dense[:, 1], dense[0, 1])),
    ])

    poly = track_pts.astype(np.int32).reshape((-1, 1, 2))
    kerb_w = 13

    # Draw white outer kerb and red highlights on high-curvature corners
    cv2.polylines(img, [poly], True, (240, 240, 240), (ROAD_HALF_PX + kerb_w) * 2, cv2.LINE_AA)
    for i in range(0, 1200, 12):
        v1 = track_pts[i] - track_pts[(i - 12) % 1200]
        v2 = track_pts[(i + 12) % 1200] - track_pts[i]
        angle = abs(np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], np.dot(v1, v2)))
        if angle > 0.085:
            seg = track_pts[i:min(i + 7, 1200)].astype(np.int32).reshape((-1, 1, 2))
            if len(seg) > 1:
                cv2.polylines(img, [seg], False, (36, 36, 215), (ROAD_HALF_PX + kerb_w) * 2, cv2.LINE_AA)

    # Draw thin white lane borders and dark charcoal asphalt surface
    cv2.polylines(img, [poly], True, (235, 235, 235), (ROAD_HALF_PX + 4) * 2, cv2.LINE_AA)
    cv2.polylines(img, [poly], True, (42, 42, 45), ROAD_HALF_PX * 2, cv2.LINE_AA)

    # Draw checkered start/finish line spanning the full road width (2 * ROAD_HALF_PX)
    start_idx = int(np.argmin(np.linalg.norm(track_pts - np.array([0.52 * TEX_W, 0.85 * TEX_H]), axis=1)))
    p_s = track_pts[start_idx]
    p_n = track_pts[(start_idx + 5) % 1200]
    tang = (p_n - p_s) / (np.linalg.norm(p_n - p_s) + 1e-8)
    norm = np.array([-tang[1], tang[0]])
    sq = 26  # 10 * 26 = 260 px (exact full asphalt width)
    for r in range(-1, 1):
        for c in range(-5, 5):
            col = (245, 245, 245) if (r + c) % 2 == 0 else (25, 25, 25)
            corners = np.array([
                p_s + tang * (r * sq) + norm * (c * sq),
                p_s + tang * ((r + 1) * sq) + norm * (c * sq),
                p_s + tang * ((r + 1) * sq) + norm * ((c + 1) * sq),
                p_s + tang * (r * sq) + norm * ((c + 1) * sq),
            ], dtype=np.int32)
            cv2.fillPoly(img, [corners], col)

    # Draw white chevron directional arrows along the centerline (always CW)
    for i in range(0, 1200, 32):
        if min((i - start_idx) % 1200, (start_idx - i) % 1200) < 30:
            continue
        p_curr = track_pts[i]
        p_next = track_pts[(i + 5) % 1200]
        tangent = (p_next - p_curr) / (np.linalg.norm(p_next - p_curr) + 1e-8)
        normal = np.array([-tangent[1], tangent[0]])
        arrow = np.array([
            p_curr - tangent * 35 + normal * 50,
            p_curr + tangent * 38,
            p_curr - tangent * 35 - normal * 50,
        ], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [arrow], False, (240, 240, 240), 14, cv2.LINE_AA)

    cv2.rectangle(img, (4, 4), (TEX_W - 5, TEX_H - 5), (25, 25, 25), 10)
    cv2.imwrite(save_path, img)
    return track_pts, start_idx


# Initialize pygame for optional analog gamepad input
pygame.init()
pygame.joystick.init()
joystick = None
if pygame.joystick.get_count() > 0:
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"Gamepad connected: {joystick.get_name()} (axes: {joystick.get_numaxes()})")
else:
    print("No gamepad detected. Fallback keyboard driving enabled (I/J/K/L).")

track_pts_px, start_idx = build_track_texture(TEXTURE_PATH)

# Initialize PyBullet GUI simulation
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

robot_id = p.loadURDF(URDF_PATH, basePosition=[0, 0, 0.05])
lane_width_m = (2.0 * ROAD_HALF_PX / TEX_W) * MAT_W

# Build flat ground mesh with explicit 1:1 UV mapping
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

# Convert pixel centerline to 3D world meters
track_m = np.column_stack([
    (track_pts_px[:, 0] / TEX_W - 0.5) * MAT_W,
    (0.5 - track_pts_px[:, 1] / TEX_H) * MAT_H,
])

# Reverse only driving/spawn trajectory for CCW while keeping the CW track image unchanged
if TRACK_DIRECTION == "ccw":
    track_m = track_m[::-1]
    start_idx = len(track_m) - 1 - start_idx

p_start = track_m[start_idx]
p_ahead = track_m[(start_idx + 5) % len(track_m)]
START_POS = [float(p_start[0]), float(p_start[1]), 0.04]
START_ORN = p.getQuaternionFromEuler([0.0, 0.0, float(np.arctan2(p_ahead[1] - p_start[1], p_ahead[0] - p_start[0]))])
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

for link in range(-1, p.getNumJoints(robot_id)):
    if link in (LEFT_WHEEL, RIGHT_WHEEL):
        p.changeDynamics(robot_id, link, lateralFriction=1.5, spinningFriction=0.02, rollingFriction=0.005)
    else:
        p.changeDynamics(robot_id, link, lateralFriction=0.0, spinningFriction=0.0, rollingFriction=0.0)


# Sends normalized [-1, 1] velocity commands to left and right drive motors
def set_motors(left, right, max_rad=16.0):
    p.setJointMotorControl2(robot_id, LEFT_WHEEL, p.VELOCITY_CONTROL, targetVelocity=left * max_rad, force=5.0)
    p.setJointMotorControl2(robot_id, RIGHT_WHEEL, p.VELOCITY_CONTROL, targetVelocity=right * max_rad, force=5.0)


# Differential drive mixer identical to collect_real_data.py / eval_bc_real.py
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


def reset_to_start():
    p.resetBasePositionAndOrientation(robot_id, START_POS, START_ORN)
    p.resetBaseVelocity(robot_id, [0, 0, 0], [0, 0, 0])
    set_motors(0.0, 0.0)
    p.resetDebugVisualizerCamera(CAM_DIST, 0.0, -68.0, [0.0, 0.0, 0.0])


# Teleports the robot near a random track border angled outward for recovery data collection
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


# Captures a 96x96 grayscale frame from the downward-tilted wide-FOV camera matching the real JetBot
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


def apply_deadzone(val, threshold=STICK_DEADZONE):
    if abs(val) < threshold:
        return 0.0
    return np.sign(val) * (abs(val) - threshold) / (1.0 - threshold)


# Creates labels.csv if missing, or resumes sample_count and episode_id from the existing file
def init_dataset_state():
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, mode="w", newline="") as f:
            csv.writer(f).writerow(CSV_HEADER)
        return 0, 0

    with open(CSV_PATH, mode="r", newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) <= 1:
        return 0, 0

    last_ep = max(int(r[0]) for r in rows[1:] if len(r) >= 1 and r[0].isdigit())
    return len(rows) - 1, last_ep + 1


# Reads analog gamepad, fallback keyboard driving (I/J/K/L), camera pan/zoom, and action triggers
def read_inputs(prev_btns, steer_axis):
    throttle = steering = 0.0
    toggle_rec = toggle_recov = reset_start = spawn_recov = rand_light = cycle_axis = quit_sim = False

    pygame.event.pump()
    btns = [False] * 8
    if joystick is not None:
        num_axes = joystick.get_numaxes()
        raw_steer = apply_deadzone(joystick.get_axis(steer_axis % max(1, num_axes)))
        raw_throt = -apply_deadzone(joystick.get_axis(1)) if num_axes > 1 else 0.0

        steering = float(np.clip(raw_steer, -1.0, 1.0))
        throttle = float(np.clip(raw_throt, -1.0, 1.0))

        if joystick.get_numhats() > 0:
            hx, hy = joystick.get_hat(0)
            if hx != 0:
                steering = float(hx)
            if hy != 0:
                throttle = float(hy)

        for b in range(min(joystick.get_numbuttons(), 8)):
            btns[b] = bool(joystick.get_button(b))

        # Trigger actions on rising button edge so holding a button does not spam toggles
        toggle_rec = btns[0] and not prev_btns[0]
        toggle_recov = btns[1] and not prev_btns[1]
        reset_start = btns[2] and not prev_btns[2]
        spawn_recov = btns[3] and not prev_btns[3]

    keys = p.getKeyboardEvents()
    if keys.get(ord("i"), 0) & p.KEY_IS_DOWN:
        throttle = 1.0
    if keys.get(ord("k"), 0) & p.KEY_IS_DOWN:
        throttle = -1.0
    if keys.get(ord("j"), 0) & p.KEY_IS_DOWN:
        steering = -1.0
    if keys.get(ord("l"), 0) & p.KEY_IS_DOWN:
        steering = 1.0

    # Observer debug camera pan and zoom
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

    if keys.get(p.B3G_SPACE, 0) & p.KEY_WAS_TRIGGERED:
        toggle_rec = True
    if keys.get(ord("m"), 0) & p.KEY_WAS_TRIGGERED:
        toggle_recov = True
    if keys.get(ord("r"), 0) & p.KEY_WAS_TRIGGERED:
        reset_start = True
    if keys.get(ord("t"), 0) & p.KEY_WAS_TRIGGERED:
        spawn_recov = True
    if keys.get(ord("1"), 0) & p.KEY_WAS_TRIGGERED:
        rand_light = True
    if keys.get(ord("2"), 0) & p.KEY_WAS_TRIGGERED:
        cycle_axis = True
    if keys.get(ord("q"), 0) & p.KEY_WAS_TRIGGERED:
        quit_sim = True

    return (
        throttle, steering, toggle_rec, toggle_recov, reset_start,
        spawn_recov, rand_light, cycle_axis, quit_sim, btns,
    )


def main():
    reset_to_start()
    sample_count, episode_id = init_dataset_state()
    ep_frame_idx = 0
    recording = False
    is_recovery = 0
    btn_states = [False] * 8
    steer_axis = 0

    print(f"\nVIRTUAL 96x96 GRAYSCALE DATA COLLECTION | DIRECTION: {TRACK_DIRECTION.upper()} | DIR: {DATASET_DIR}")
    print("  Left Stick / D-Pad / I-J-K-L : Drive JetBot")
    print("  Button A / Space             : Start / Pause recording (starts new episode)")
    print("  Button B / M                 : Toggle mode (NORMAL vs RECOVERY)")
    print("  Button X / R                 : Reset robot to start line")
    print("  Button Y / T                 : Teleport to near-wall recovery pose")
    print("  Key 1 / Key 2                : Randomize lighting / Cycle steering axis")
    print("  Key Q                        : Save and quit\n")

    csv_file = open(CSV_PATH, mode="a", newline="")
    csv_writer = csv.writer(csv_file)
    step = 0

    try:
        while p.isConnected():
            (
                throttle, steering, toggle_rec, toggle_recov, reset_start,
                spawn_recov, rand_light, cycle_axis, quit_sim, btn_states,
            ) = read_inputs(btn_states, steer_axis)

            if toggle_rec:
                recording = not recording
                if recording:
                    episode_id += 1
                    ep_frame_idx = 0
                print(
                    f"Recording: {'ON' if recording else 'PAUSED'} | Dir: {TRACK_DIRECTION.upper()} | "
                    f"Episode: {episode_id} | Samples: {sample_count}"
                )
            if toggle_recov:
                is_recovery = 1 - is_recovery
                print(f"Mode switched to: {'RECOVERY' if is_recovery else 'NORMAL'}")
            if reset_start:
                recording = False
                reset_to_start()
                print("Reset to start line (recording paused).")
            if spawn_recov:
                recording = False
                spawn_off_center()
                print("Spawned off-center for recovery (press Space/A to record).")
            if rand_light:
                randomize_lighting()
            if cycle_axis:
                steer_axis = (steer_axis + 1) % 4
                print(f"Gamepad steering axis index: {steer_axis}")
            if quit_sim:
                break

            left_cmd, right_cmd = compute_wheel_commands(steering, throttle, speed_limit=MAX_SPEED)
            set_motors(left_cmd, right_cmd)
            p.stepSimulation()

            if step % CAPTURE_EVERY_N_STEPS == 0:
                frame_gray = get_camera_gray(IMG_SIZE)

                # Save only forward-driving frames (throttle > 0.05) to match the training filter
                if recording and throttle > 0.05:
                    filename = f"ep{episode_id:04d}_f{ep_frame_idx:05d}.jpg"
                    rel_path = f"images/{filename}"
                    cv2.imwrite(
                        os.path.join(IMAGES_DIR, filename),
                        frame_gray,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                    )
                    csv_writer.writerow([
                        episode_id,
                        ep_frame_idx,
                        TRACK_DIRECTION,
                        rel_path,
                        f"{steering:.5f}",
                        f"{throttle:.5f}",
                        f"{left_cmd:.5f}",
                        f"{right_cmd:.5f}",
                        is_recovery,
                    ])
                    sample_count += 1
                    ep_frame_idx += 1
                    if sample_count % 20 == 0:
                        csv_file.flush()

                # Upscale grayscale preview for clean HUD monitoring
                hud = cv2.cvtColor(cv2.resize(frame_gray, (288, 288), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
                cv2.rectangle(hud, (0, 0), (288, 48), (20, 20, 20), -1)
                cv2.putText(
                    hud,
                    f"{'REC' if recording else 'PAUSE'} {TRACK_DIRECTION.upper()} | Ep:{episode_id} | {'REC' if is_recovery else 'NORM'}",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (0, 0, 235) if recording else (0, 200, 255), 2,
                )
                cv2.putText(
                    hud,
                    f"Thr:{throttle:+.2f} Str:{steering:+.2f} N={sample_count}",
                    (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1,
                )
                cv2.imshow(f"JetBot Virtual 96x96 Gray ({TRACK_DIRECTION.upper()})", hud)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            step += 1
            time.sleep(1.0 / 240.0)

    except KeyboardInterrupt:
        print("Collection interrupted.")
    finally:
        csv_file.close()
        cv2.destroyAllWindows()
        pygame.quit()
        if p.isConnected():
            p.disconnect()
        print(f"Session ended. Total samples: {sample_count} saved in '{DATASET_DIR}'.")


if __name__ == "__main__":
    main()