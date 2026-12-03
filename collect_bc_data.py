import os
import csv
import time
import numpy as np
import cv2
import pygame
import pybullet as p
import pybullet_data

# --- 1. MAIN SETTINGS ---
SIDE_MARGIN_M = 0.03        # Free asphalt clearance on each side of the robot (3 cm)
TEX_W, TEX_H = 1600, 2000   # Procedural track texture size in pixels
ROAD_HALF_PX = 80           # Half-width of the asphalt road (160 px total)

# Driving & controller parameters
MAX_SPEED = 0.35            # Maximum normalized forward/reverse speed [-1.0, 1.0]
STEER_SENSITIVITY = 0.80    # Differential steering responsiveness
STICK_DEADZONE = 0.22       # Deadzone to prevent analog stick drift
CAPTURE_EVERY_N_STEPS = 12  # Save 1 frame every 12 physics steps (240 Hz / 12 = 20 FPS)

# Observer camera movement speeds
CAM_PAN_SPEED = 0.025
CAM_ZOOM_SPEED = 0.04

# File and folder paths
script_dir = os.path.dirname(os.path.abspath(__file__))
URDF_PATH = os.path.join(script_dir, "jetbot.urdf")
TEXTURE_PATH = os.path.join(script_dir, "custom_jetbot_track.png")
DATASET_DIR = os.path.join(script_dir, "bc_dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
CSV_PATH = os.path.join(DATASET_DIR, "labels.csv")

os.makedirs(IMAGES_DIR, exist_ok=True)


# --- 2. PROCEDURAL TRACK GENERATION ---
def interpolate_track(points, samples_per_seg=80):
    """Creates a smooth closed Catmull-Rom spline passing through all waypoints."""
    n = len(points)
    curve = []
    for i in range(n):
        p0, p1 = points[(i - 1) % n], points[i]
        p2, p3 = points[(i + 1) % n], points[(i + 2) % n]

        t = np.linspace(0, 1, samples_per_seg, endpoint=False)[:, None]
        pt = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t ** 2)
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t ** 3)
        )
        curve.append(pt)
    return np.vstack(curve)


def build_track_texture(save_path):
    """Draws the top-down circuit texture with kerbs, boundaries, start line, and arrows."""
    rng = np.random.default_rng(42)
    img = np.full((TEX_H, TEX_W, 3), (54, 138, 52), dtype=np.uint8)
    noise = rng.integers(-8, 9, size=(TEX_H, TEX_W, 1), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Clockwise circuit waypoints in normalized [0, 1] coordinates
    waypoints = np.array([
        [0.16, 0.72], [0.16, 0.52], [0.16, 0.30], [0.21, 0.14],
        [0.33, 0.10], [0.43, 0.18], [0.46, 0.31], [0.53, 0.37],
        [0.61, 0.31], [0.65, 0.17], [0.76, 0.10], [0.85, 0.19],
        [0.86, 0.40], [0.86, 0.65], [0.82, 0.85], [0.70, 0.91],
        [0.57, 0.85], [0.48, 0.76], [0.37, 0.76], [0.27, 0.86],
        [0.18, 0.84],
    ], dtype=np.float64)

    # Resample 1,200 evenly spaced points along the closed centerline
    dense = interpolate_track(waypoints * np.array([TEX_W, TEX_H]), samples_per_seg=80)
    seg_lens = np.linalg.norm(np.diff(np.vstack([dense, dense[0]]), axis=0), axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    uniform_s = np.linspace(0, cum_len[-1], 1200, endpoint=False)
    track_pts = np.column_stack([
        np.interp(uniform_s, cum_len, np.append(dense[:, 0], dense[0, 0])),
        np.interp(uniform_s, cum_len, np.append(dense[:, 1], dense[0, 1])),
    ])

    poly = track_pts.astype(np.int32).reshape((-1, 1, 2))
    kerb_w = 14

    # White outer kerbs + red kerb highlights on sharp turns
    cv2.polylines(img, [poly], True, (242, 242, 242), (ROAD_HALF_PX + kerb_w) * 2, cv2.LINE_AA)
    for i in range(0, 1200, 14):
        v1 = track_pts[i] - track_pts[(i - 14) % 1200]
        v2 = track_pts[(i + 14) % 1200] - track_pts[i]
        if abs(np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], np.dot(v1, v2))) > 0.09:
            seg = track_pts[i:min(i + 8, 1200)].astype(np.int32).reshape((-1, 1, 2))
            if len(seg) > 1:
                cv2.polylines(img, [seg], False, (36, 36, 215), (ROAD_HALF_PX + kerb_w) * 2, cv2.LINE_AA)

    # White lane borders and dark charcoal asphalt surface
    cv2.polylines(img, [poly], True, (235, 235, 235), (ROAD_HALF_PX + 5) * 2, cv2.LINE_AA)
    cv2.polylines(img, [poly], True, (45, 45, 48), ROAD_HALF_PX * 2, cv2.LINE_AA)

    # Checkered start/finish line on the left straight
    start_x, start_y, sq = int(0.16 * TEX_W), int(0.52 * TEX_H), 16
    for r in range(2):
        for c in range(-5, 5):
            col = (245, 245, 245) if (r + c) % 2 == 0 else (25, 25, 25)
            cv2.rectangle(img, (start_x + c * sq, start_y + (r - 1) * sq),
                          (start_x + (c + 1) * sq, start_y + r * sq), col, -1)

    # White directional chevrons along the centerline
    for i in range(20, 1185, 32):
        p_curr, p_next = track_pts[i], track_pts[(i + 5) % 1200]
        tangent = (p_next - p_curr) / (np.linalg.norm(p_next - p_curr) + 1e-8)
        normal = np.array([-tangent[1], tangent[0]])
        arrow = np.array([
            p_curr - tangent * 14 + normal * 20,
            p_curr + tangent * 18,
            p_curr - tangent * 14 - normal * 20,
        ], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [arrow], False, (240, 240, 240), 7, cv2.LINE_AA)

    cv2.rectangle(img, (4, 4), (TEX_W - 5, TEX_H - 5), (25, 25, 25), 10)
    cv2.imwrite(save_path, img)
    return track_pts


# --- 3. GAMEPAD & PYBULLET WORLD SETUP ---
pygame.init()
pygame.joystick.init()

joystick = None
if pygame.joystick.get_count() > 0:
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"Gamepad connected: {joystick.get_name()} (axes: {joystick.get_numaxes()})")
else:
    print("No gamepad detected. Fallback keyboard driving enabled (I/J/K/L).")

track_pts_px = build_track_texture(TEXTURE_PATH)

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

# Load JetBot and scale the floor mat to match robot width + margins
robot_id = p.loadURDF(URDF_PATH, basePosition=[0, 0, 0.05])
min_y, max_y = float("inf"), float("-inf")
for link in range(-1, p.getNumJoints(robot_id)):
    box_min, box_max = p.getAABB(robot_id, link)
    min_y, max_y = min(min_y, box_min[1]), max(max_y, box_max[1])

robot_width_m = float(np.clip(max_y - min_y, 0.10, 0.25))
lane_width_m = robot_width_m + 2.0 * SIDE_MARGIN_M
MAT_W = lane_width_m / ((2.0 * ROAD_HALF_PX) / TEX_W)
MAT_H = MAT_W * (TEX_H / TEX_W)

# Build flat ground mesh with 1:1 UV texture mapping
hw, hh = MAT_W / 2.0, MAT_H / 2.0
floor_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hw, hh, 0.01])
floor_vis = p.createVisualShape(
    p.GEOM_MESH,
    vertices=[[-hw, hh, 0], [hw, hh, 0], [hw, -hh, 0], [-hw, -hh, 0]],
    indices=[0, 3, 2, 0, 2, 1],
    uvs=[[0, 1], [1, 1], [1, 0], [0, 0]],
    normals=[[0, 0, 1]] * 4
)
floor_id = p.createMultiBody(0, floor_col, floor_vis, basePosition=[0, 0, -0.01])
p.changeVisualShape(floor_id, -1, textureUniqueId=p.loadTexture(TEXTURE_PATH), specularColor=[0.05, 0.05, 0.05])

# Convert pixel centerline into 3D world meters
track_m = np.column_stack([
    (track_pts_px[:, 0] / TEX_W - 0.5) * MAT_W,
    (0.5 - track_pts_px[:, 1] / TEX_H) * MAT_H,
])

START_POS = [(0.16 - 0.5) * MAT_W, (0.5 - 0.52) * MAT_H, 0.04]
START_ORN = p.getQuaternionFromEuler([0.0, 0.0, np.pi / 2.0])
CAM_DIST = max(MAT_W, MAT_H) * 0.95


# --- 4. ROBOT ACTUATION, CAMERA & DATASET HELPERS ---
joints = {}
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    joints[info[1].decode("utf-8")] = i
    joints[info[12].decode("utf-8")] = i

LEFT_WHEEL = joints["left_wheel_hinge"]
RIGHT_WHEEL = joints["right_wheel_hinge"]
CAMERA_LINK = joints["camera_link"]

# High grip on drive wheels; zero friction on chassis/caster for clean differential turns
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
    p.resetDebugVisualizerCamera(CAM_DIST, 0.0, -65.0, [0.0, 0.0, 0.0])


def spawn_off_center():
    """Teleports the robot near a random track border for recovery data collection."""
    idx = np.random.randint(0, len(track_m))
    p_curr, p_next = track_m[idx], track_m[(idx + 5) % len(track_m)]
    tangent = (p_next - p_curr) / (np.linalg.norm(p_next - p_curr) + 1e-8)
    normal = np.array([-tangent[1], tangent[0]])

    side = np.random.choice([-1.0, 1.0])
    pos = p_curr + normal * (side * np.random.uniform(0.60, 0.85) * lane_width_m * 0.5)
    yaw = np.arctan2(tangent[1], tangent[0]) + side * np.radians(np.random.uniform(20.0, 45.0))

    p.resetBasePositionAndOrientation(robot_id, [pos[0], pos[1], 0.04], p.getQuaternionFromEuler([0, 0, yaw]))
    p.resetBaseVelocity(robot_id, [0, 0, 0], [0, 0, 0])
    set_motors(0.0, 0.0)


def randomize_lighting():
    """Applies brightness, light angle, and color temperature shifts for Sim-to-Real robustness."""
    lx, ly, lz = np.random.uniform(-4, 4), np.random.uniform(-4, 4), np.random.uniform(0.8, 4.5)
    p.configureDebugVisualizer(lightPosition=[lx, ly, lz])

    bright = np.random.uniform(0.45, 1.35)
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
    print(f"Lighting -> Brightness: {bright:.2f}, LightPos: ({lx:.1f}, {ly:.1f}, {lz:.1f})")


def get_camera_bgr(width=224, height=224):
    """Captures a clean 224x224 BGR frame from the JetBot's front camera."""
    state = p.getLinkState(robot_id, CAMERA_LINK, computeForwardKinematics=True)
    pos, orn = np.array(state[4]), state[5]
    rot = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)

    view = p.computeViewMatrix(pos.tolist(), (pos + rot[:, 0] * 0.5).tolist(), rot[:, 2].tolist())
    proj = p.computeProjectionMatrixFOV(fov=110.0, aspect=width / height, nearVal=0.02, farVal=5.0)
    _, _, rgba, _, _ = p.getCameraImage(width, height, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL)

    rgb = np.reshape(rgba, (height, width, 4))[:, :, :3].astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def apply_deadzone(val, threshold=STICK_DEADZONE):
    if abs(val) < threshold:
        return 0.0
    return np.sign(val) * (abs(val) - threshold) / (1.0 - threshold)


def init_dataset_counter():
    """Creates labels.csv if missing, or returns the existing sample count to append cleanly."""
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, mode="w", newline="") as f:
            csv.writer(f).writerow(["image_name", "steering", "throttle", "left_speed", "right_speed", "phase"])
        return 0
    with open(CSV_PATH, mode="r", newline="") as f:
        return max(0, sum(1 for _ in f) - 1)


# --- 5. INPUT HANDLING (GAMEPAD + KEYBOARD + OBSERVER CAMERA) ---
def read_inputs(prev_btns, steer_axis):
    throttle = steering = 0.0
    toggle_rec = toggle_phase = reset_start = spawn_recov = rand_light = cycle_axis = quit_sim = False

    # Gamepad input via Pygame
    pygame.event.pump()
    btns = [False] * 8
    if joystick is not None:
        num_axes = joystick.get_numaxes()
        raw_steer = apply_deadzone(joystick.get_axis(steer_axis % max(1, num_axes)))
        raw_throt = -apply_deadzone(joystick.get_axis(1)) if num_axes > 1 else 0.0

        if abs(raw_steer) > 0.35 and abs(raw_throt) < 0.30:
            raw_throt = 0.0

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

        toggle_rec = btns[0] and not prev_btns[0]    # A: Toggle recording
        toggle_phase = btns[1] and not prev_btns[1]  # B: Toggle nominal / recovery
        reset_start = btns[2] and not prev_btns[2]   # X: Reset to start
        spawn_recov = btns[3] and not prev_btns[3]   # Y: Spawn recovery pose

    # PyBullet keyboard controls
    keys = p.getKeyboardEvents()
    if keys.get(ord("i"), 0) & p.KEY_IS_DOWN:
        throttle = 1.0
    if keys.get(ord("k"), 0) & p.KEY_IS_DOWN:
        throttle = -1.0
    if keys.get(ord("j"), 0) & p.KEY_IS_DOWN:
        steering = -1.0
    if keys.get(ord("l"), 0) & p.KEY_IS_DOWN:
        steering = 1.0

    # 3D observer camera pan & zoom
    cam = p.getDebugVisualizerCamera()
    yaw, pitch, dist, target = cam[8], cam[9], cam[10], list(cam[11])
    rad = np.radians(yaw)
    fwd = np.array([-np.sin(rad), np.cos(rad)])
    right = np.array([np.cos(rad), np.sin(rad)])
    moved = False

    if keys.get(p.B3G_UP_ARROW, 0) & p.KEY_IS_DOWN:
        target[0] += fwd[0] * CAM_PAN_SPEED; target[1] += fwd[1] * CAM_PAN_SPEED; moved = True
    if keys.get(p.B3G_DOWN_ARROW, 0) & p.KEY_IS_DOWN:
        target[0] -= fwd[0] * CAM_PAN_SPEED; target[1] -= fwd[1] * CAM_PAN_SPEED; moved = True
    if keys.get(p.B3G_LEFT_ARROW, 0) & p.KEY_IS_DOWN:
        target[0] -= right[0] * CAM_PAN_SPEED; target[1] -= right[1] * CAM_PAN_SPEED; moved = True
    if keys.get(p.B3G_RIGHT_ARROW, 0) & p.KEY_IS_DOWN:
        target[0] += right[0] * CAM_PAN_SPEED; target[1] += right[1] * CAM_PAN_SPEED; moved = True
    if keys.get(p.B3G_PAGE_UP, 0) & p.KEY_IS_DOWN:
        dist = max(0.25, dist - CAM_ZOOM_SPEED); moved = True
    if keys.get(p.B3G_PAGE_DOWN, 0) & p.KEY_IS_DOWN:
        dist = min(6.0, dist + CAM_ZOOM_SPEED); moved = True
    if moved:
        p.resetDebugVisualizerCamera(dist, yaw, pitch, target)

    # Action shortcuts
    if keys.get(p.B3G_SPACE, 0) & p.KEY_WAS_TRIGGERED:
        toggle_rec = True
    if keys.get(ord("m"), 0) & p.KEY_WAS_TRIGGERED:
        toggle_phase = True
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

    return (throttle, steering, toggle_rec, toggle_phase, reset_start,
            spawn_recov, rand_light, cycle_axis, quit_sim, btns)


# --- 6. MAIN DATA COLLECTION LOOP ---
reset_to_start()
sample_count = init_dataset_counter()
recording = False
phase = "nominal"
btn_states = [False] * 8
steer_axis = 0

print("\n=== BEHAVIOR CLONING DATA COLLECTION CONTROLS ===")
print("  Left Stick / D-Pad / I-J-K-L : Drive JetBot")
print("  Button A / Space             : Start / Pause recording")
print("  Button B / M                 : Toggle mode ('nominal' vs 'recovery')")
print("  Button X / R                 : Reset robot to start line")
print("  Button Y / T                 : Teleport to random near-wall recovery pose")
print("  Key 1 / Key 2                : Randomize lighting / Cycle steering axis")
print("  Arrows / PgUpDn              : Pan & zoom 3D observer camera")
print("  Key Q                        : Save and quit\n")

csv_file = open(CSV_PATH, mode="a", newline="")
csv_writer = csv.writer(csv_file)

step = 0
try:
    while p.isConnected():
        (throttle, steering, toggle_rec, toggle_phase, reset_start,
         spawn_recov, rand_light, cycle_axis, quit_sim, btn_states) = read_inputs(btn_states, steer_axis)

        if toggle_rec:
            recording = not recording
            print(f"Recording: {'ON' if recording else 'PAUSED'} (samples: {sample_count})")
        if toggle_phase:
            phase = "recovery" if phase == "nominal" else "nominal"
            print(f"Phase switched to: {phase.upper()}")
        if reset_start:
            recording = False
            reset_to_start()
            print("Reset to start line (recording paused).")
        if spawn_recov:
            recording = False
            spawn_off_center()
            print("Spawned at off-center recovery pose (press A/Space to record).")
        if rand_light:
            randomize_lighting()
        if cycle_axis:
            steer_axis = (steer_axis + 1) % 4
            print(f"Gamepad steering axis index: {steer_axis}")
        if quit_sim:
            break

        # Differential drive mixing
        base_v = throttle * MAX_SPEED
        turn_v = steering * STEER_SENSITIVITY * MAX_SPEED
        left_cmd = float(np.clip(base_v + turn_v, -1.0, 1.0))
        right_cmd = float(np.clip(base_v - turn_v, -1.0, 1.0))
        set_motors(left_cmd, right_cmd)

        p.stepSimulation()

        # Save clean frame & telemetry at 20 FPS
        if step % CAPTURE_EVERY_N_STEPS == 0:
            frame_bgr = get_camera_bgr(224, 224)

            if recording and (abs(throttle) > 0.05 or abs(steering) > 0.05):
                filename = f"frame_{sample_count:06d}.jpg"
                cv2.imwrite(os.path.join(IMAGES_DIR, filename), frame_bgr)
                csv_writer.writerow([
                    filename,
                    round(steering, 4),
                    round(throttle, 4),
                    round(left_cmd, 4),
                    round(right_cmd, 4),
                    phase,
                ])
                sample_count += 1
                if sample_count % 50 == 0:
                    csv_file.flush()

            # Build HUD preview window (saved images stay clean without overlays)
            hud = cv2.resize(frame_bgr, (336, 336), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(hud, (0, 0), (336, 52), (20, 20, 20), -1)
            cv2.putText(
                hud,
                f"{'REC' if recording else 'PAUSE'} | {phase.upper()} | N={sample_count}",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 0, 235) if recording else (0, 200, 255),
                2,
            )
            cv2.putText(
                hud,
                f"Thr:{throttle:+.2f} Str(ax{steer_axis}):{steering:+.2f} L/R:{left_cmd:+.2f}/{right_cmd:+.2f}",
                (8, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (210, 210, 210),
                1,
            )

            steer_x = int(168 + steering * 120)
            cv2.line(hud, (168, 315), (steer_x, 315), (0, 255, 120), 6)
            cv2.circle(hud, (168, 315), 4, (255, 255, 255), -1)

            cv2.imshow("JetBot Camera & BC Collector", hud)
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
    print(f"Session ended. Total dataset size: {sample_count} samples saved in '{DATASET_DIR}'.")