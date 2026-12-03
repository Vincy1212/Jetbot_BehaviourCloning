import os
import time
import numpy as np
import cv2
import pybullet as p
import pybullet_data
from bc_controller import JetBotBCController

# settings
# Define the physical clearance around the robot so the track is wide enough
# to allow smooth turns without immediately hitting the borders
SIDE_MARGIN_M = 0.03
# Set a high resolution for the procedural track texture so the edges
# look sharp when viewed close up by the simulated camera
TEX_W = 1600
TEX_H = 2000
ROAD_HALF_PX = 80

# Driving parameters for autonomous evaluation: allow a slightly higher max speed
# (0.50) to test how well the model generalizes across different speeds
MAX_SPEED = 0.50
STEER_SENSITIVITY = 0.80

# A gain multiplier helps the robot react decisively on sharp corners
# where regression models tend to slightly understeer toward the mean
STEER_GAIN = 1.3

# PyBullet runs its physics engine at 240 Hz by default. Capturing every 12 steps
# gives 20 FPS, which matches a realistic camera frame rate and avoids saving
# redundant, nearly identical consecutive images
CAPTURE_EVERY_N_STEPS = 12

# Movement speeds for the 3D observer camera so we can inspect the robot easily
CAM_PAN_SPEED = 0.025
CAM_ZOOM_SPEED = 0.04

# File and folder paths
script_dir = os.path.dirname(os.path.abspath(__file__))
URDF_PATH = os.path.join(script_dir, "jetbot.urdf")
TEXTURE_PATH = os.path.join(script_dir, "custom_jetbot_track.png")
MODEL_PATH = os.path.join(script_dir, "best_bc_resnet18.pth")

# generate a closed Catmull-Rom spline from a list of control points.
# he curve passes directly through every waypoint keeping tangent continuity, giving smooth, realistic corners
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


# Generates an unseen circuit with random corners
# Testing on a newly generated track verifies that the network truly learned
# lane following rather than memorizing the training track layout
def create_random_waypoints():
    rng = np.random.default_rng()
    # Minimum pixel distance required between non adjacent sections so the road never self intersects
    min_gap_px = (ROAD_HALF_PX + 14) * 2.4

    for _ in range(250):
        n_corners = int(rng.integers(7, 10))
        angles = np.sort(rng.uniform(0, 2.0 * np.pi, size=n_corners))
        # Reject layouts where two consecutive vertices are angularly too close
        if np.min(np.diff(np.append(angles, angles[0] + 2.0 * np.pi))) < 0.35:
            continue

        radii = rng.uniform(0.25, 0.46, size=n_corners)
        base_pts = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

        # Perturb edge midpoints inward or outward to create realistic S-curves and hairpins
        detailed_pts = []
        for i in range(n_corners):
            p_a = base_pts[i]
            p_b = base_pts[(i + 1) % n_corners]
            detailed_pts.append(p_a)

            edge = p_b - p_a
            length = np.linalg.norm(edge)
            if length > 0.18:
                normal = np.array([-edge[1], edge[0]]) / length
                mid = 0.5 * (p_a + p_b)
                inward = -1.0 if np.dot(normal, mid) > 0 else 1.0
                shift = inward * rng.uniform(0.08, 0.24) if rng.random() < 0.75 else -inward * rng.uniform(0.06, 0.16)
                detailed_pts.append(mid + normal * shift)

        # Normalize generated points to fit cleanly inside the mat margins
        pts = np.array(detailed_pts, dtype=np.float64)
        min_xy = pts.min(axis=0)
        max_xy = pts.max(axis=0)
        pts_norm = (pts - min_xy) / np.maximum(max_xy - min_xy, 1e-6)
        pts_norm[:, 0] = 0.14 + pts_norm[:, 0] * 0.72
        pts_norm[:, 1] = 0.11 + pts_norm[:, 1] * 0.78

        # Randomly flip direction so the model is tested on both clockwise and counter clockwise turns
        if rng.random() < 0.5:
            pts_norm = pts_norm[::-1]

        # Compute pairwise distances between sampled curve points to ensure no overlap occurs
        test_curve = interpolate_track(pts_norm * np.array([TEX_W, TEX_H]), samples_per_seg=25)
        n_test = len(test_curve)
        dists = np.linalg.norm(test_curve[:, None, :] - test_curve[None, :, :], axis=-1)
        idx_diff = np.abs(np.arange(n_test)[:, None] - np.arange(n_test)[None, :])
        idx_diff = np.minimum(idx_diff, n_test - idx_diff)

        if np.min(dists[idx_diff > int(n_test * 0.12)]) >= min_gap_px:
            return pts_norm

    # Safe fallback circuit if random generation fails to find a non-overlapping track
    return np.array([
        [0.16, 0.72], [0.16, 0.30], [0.28, 0.12], [0.45, 0.28],
        [0.56, 0.42], [0.68, 0.14], [0.85, 0.22], [0.84, 0.65],
        [0.70, 0.88], [0.50, 0.72], [0.32, 0.86], [0.18, 0.84],
    ], dtype=np.float64)


# Draws an oriented checkered start/finish line perpendicular to the road tangent
def draw_start_line(img, p_curr, p_next):
    tangent = (p_next - p_curr) / (np.linalg.norm(p_next - p_curr) + 1e-8)
    normal = np.array([-tangent[1], tangent[0]])

    sq = 16
    for r in range(-1, 1):
        for c in range(-5, 5):
            color = (245, 245, 245) if (r + c) % 2 == 0 else (25, 25, 25)
            corners = np.array([
                p_curr + tangent * (r * sq) + normal * (c * sq),
                p_curr + tangent * ((r + 1) * sq) + normal * (c * sq),
                p_curr + tangent * ((r + 1) * sq) + normal * ((c + 1) * sq),
                p_curr + tangent * (r * sq) + normal * ((c + 1) * sq),
            ], dtype=np.int32)
            cv2.fillPoly(img, [corners], color)


# Loads the existing track image if present, or builds a new random track texture
# returning the centerline points and start index
def load_or_build_track(save_path):
    exists = os.path.exists(save_path)

    if exists:
        waypoints = np.array([
            [0.16, 0.72], [0.16, 0.52], [0.16, 0.30], [0.21, 0.14],
            [0.33, 0.10], [0.43, 0.18], [0.46, 0.31], [0.53, 0.37],
            [0.61, 0.31], [0.65, 0.17], [0.76, 0.10], [0.85, 0.19],
            [0.86, 0.40], [0.86, 0.65], [0.82, 0.85], [0.70, 0.91],
            [0.57, 0.85], [0.48, 0.76], [0.37, 0.76], [0.27, 0.86],
            [0.18, 0.84],
        ], dtype=np.float64)
    else:
        print(f"'{os.path.basename(save_path)}' not found. Generating a new random track...")
        waypoints = create_random_waypoints()

    # Resample 1200 uniformly spaced points along the curve arc length
    dense = interpolate_track(waypoints * np.array([TEX_W, TEX_H]), samples_per_seg=80)
    seg_lens = np.linalg.norm(np.diff(np.vstack([dense, dense[0]]), axis=0), axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    uniform_s = np.linspace(0, cum_len[-1], 1200, endpoint=False)
    track_pts = np.column_stack([
        np.interp(uniform_s, cum_len, np.append(dense[:, 0], dense[0, 0])),
        np.interp(uniform_s, cum_len, np.append(dense[:, 1], dense[0, 1])),
    ])

    if not exists:
        rng = np.random.default_rng()
        img = np.full((TEX_H, TEX_W, 3), (54, 138, 52), dtype=np.uint8)
        noise = rng.integers(-8, 9, size=(TEX_H, TEX_W, 1), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        poly = track_pts.astype(np.int32).reshape((-1, 1, 2))
        kerb_w = 14

        # Draw white kerbs and red corner highlights matching the visual style of training data
        cv2.polylines(img, [poly], True, (242, 242, 242), (ROAD_HALF_PX + kerb_w) * 2, cv2.LINE_AA)
        for i in range(0, 1200, 14):
            v1 = track_pts[i] - track_pts[(i - 14) % 1200]
            v2 = track_pts[(i + 14) % 1200] - track_pts[i]
            if abs(np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], np.dot(v1, v2))) > 0.09:
                seg = track_pts[i:min(i + 8, 1200)].astype(np.int32).reshape((-1, 1, 2))
                if len(seg) > 1:
                    cv2.polylines(img, [seg], False, (36, 36, 215), (ROAD_HALF_PX + kerb_w) * 2, cv2.LINE_AA)

        cv2.polylines(img, [poly], True, (235, 235, 235), (ROAD_HALF_PX + 5) * 2, cv2.LINE_AA)
        cv2.polylines(img, [poly], True, (45, 45, 48), ROAD_HALF_PX * 2, cv2.LINE_AA)

        # Find the point with minimum curvature so the robot always spawns on a straight section
        curvatures = []
        for i in range(1200):
            v1 = track_pts[i] - track_pts[(i - 20) % 1200]
            v2 = track_pts[(i + 20) % 1200] - track_pts[i]
            curvatures.append(abs(np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], np.dot(v1, v2))))

        start_idx = int(np.argmin(curvatures))
        draw_start_line(img, track_pts[start_idx], track_pts[(start_idx + 5) % 1200])

        # Draw directional arrows along the centerline except right over the start line
        for i in range(0, 1200, 32):
            if min((i - start_idx) % 1200, (start_idx - i) % 1200) < 25:
                continue
            p_curr = track_pts[i]
            p_next = track_pts[(i + 5) % 1200]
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
    else:
        # Locate the standard starting position on the known circuit
        target_px = np.array([0.16 * TEX_W, 0.52 * TEX_H])
        start_idx = int(np.argmin(np.linalg.norm(track_pts - target_px, axis=1)))

    return track_pts, start_idx


# Load the trained PyTorch neural network wrapper before starting the simulation
controller = JetBotBCController(MODEL_PATH)
print(f"Loaded BC model on: {controller.device}")

track_pts_px, start_idx = load_or_build_track(TEXTURE_PATH)

# Initialize PyBullet GUI and gravity
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

# Load JetBot URDF and compute its bounding box width to scale the floor mat
robot_id = p.loadURDF(URDF_PATH, basePosition=[0, 0, 0.05])
min_y = float("inf")
max_y = float("-inf")
for link in range(-1, p.getNumJoints(robot_id)):
    box_min, box_max = p.getAABB(robot_id, link)
    min_y = min(min_y, box_min[1])
    max_y = max(max_y, box_max[1])

robot_width_m = float(np.clip(max_y - min_y, 0.10, 0.25))
lane_width_m = robot_width_m + 2.0 * SIDE_MARGIN_M
MAT_W = lane_width_m / ((2.0 * ROAD_HALF_PX) / TEX_W)
MAT_H = MAT_W * (TEX_H / TEX_W)

# Build a custom flat ground mesh with explicit UV mapping for crisp 1:1 texture rendering
hw = MAT_W / 2.0
hh = MAT_H / 2.0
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

# Convert 2D image coordinates into 3D world meters
track_m = np.column_stack([
    (track_pts_px[:, 0] / TEX_W - 0.5) * MAT_W,
    (0.5 - track_pts_px[:, 1] / TEX_H) * MAT_H,
])

# Align the starting pose and yaw orientation with the local tangent of the track
p_start = track_m[start_idx]
p_ahead = track_m[(start_idx + 5) % len(track_m)]
START_POS = [float(p_start[0]), float(p_start[1]), 0.04]
START_ORN = p.getQuaternionFromEuler([0.0, 0.0, float(np.arctan2(p_ahead[1] - p_start[1], p_ahead[0] - p_start[0]))])
CAM_DIST = max(MAT_W, MAT_H) * 0.95

# Map joint and link names from the URDF to their integer IDs
joints = {}
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    joints[info[1].decode("utf-8")] = i
    joints[info[12].decode("utf-8")] = i

LEFT_WHEEL = joints["left_wheel_hinge"]
RIGHT_WHEEL = joints["right_wheel_hinge"]
CAMERA_LINK = joints["camera_link"]

# Apply high lateral friction to drive wheels for grip, and zero friction to the chassis
for link in range(-1, p.getNumJoints(robot_id)):
    if link in (LEFT_WHEEL, RIGHT_WHEEL):
        p.changeDynamics(robot_id, link, lateralFriction=1.5, spinningFriction=0.02, rollingFriction=0.005)
    else:
        p.changeDynamics(robot_id, link, lateralFriction=0.0, spinningFriction=0.0, rollingFriction=0.0)


# Sends normalized [-1, 1] wheel velocity commands to the left and right motors
def set_motors(left, right, max_rad=16.0):
    p.setJointMotorControl2(robot_id, LEFT_WHEEL, p.VELOCITY_CONTROL, targetVelocity=left * max_rad, force=5.0)
    p.setJointMotorControl2(robot_id, RIGHT_WHEEL, p.VELOCITY_CONTROL, targetVelocity=right * max_rad, force=5.0)


# Resets the robot back to the starting line
def reset_to_start():
    p.resetBasePositionAndOrientation(robot_id, START_POS, START_ORN)
    p.resetBaseVelocity(robot_id, [0, 0, 0], [0, 0, 0])
    set_motors(0.0, 0.0)
    p.resetDebugVisualizerCamera(CAM_DIST, 0.0, -65.0, [0.0, 0.0, 0.0])


# Teleports the robot close to a random track border angled outward to evaluate
# if the trained model can autonomously recover from near-off-track states
def spawn_off_center():
    idx = np.random.randint(0, len(track_m))
    p_curr = track_m[idx]
    p_next = track_m[(idx + 5) % len(track_m)]
    tangent = (p_next - p_curr) / (np.linalg.norm(p_next - p_curr) + 1e-8)
    normal = np.array([-tangent[1], tangent[0]])

    side = np.random.choice([-1.0, 1.0])
    pos = p_curr + normal * (side * np.random.uniform(0.60, 0.85) * lane_width_m * 0.5)
    yaw = np.arctan2(tangent[1], tangent[0]) + side * np.radians(np.random.uniform(20.0, 45.0))

    p.resetBasePositionAndOrientation(robot_id, [pos[0], pos[1], 0.04], p.getQuaternionFromEuler([0, 0, yaw]))
    p.resetBaseVelocity(robot_id, [0, 0, 0], [0, 0, 0])
    set_motors(0.0, 0.0)


# Randomizes light source position and floor brightness to verify lighting robustness
def randomize_lighting():
    lx = np.random.uniform(-4, 4)
    ly = np.random.uniform(-4, 4)
    lz = np.random.uniform(0.8, 4.5)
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
    print(f"Lighting -> Brightness: {bright:.2f}")


# Captures a 224x224 BGR frame from the front camera matching the neural network input size
def get_camera_bgr(width=224, height=224):
    state = p.getLinkState(robot_id, CAMERA_LINK, computeForwardKinematics=True)
    pos = np.array(state[4])
    orn = state[5]
    rot = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)

    view = p.computeViewMatrix(pos.tolist(), (pos + rot[:, 0] * 0.5).tolist(), rot[:, 2].tolist())
    proj = p.computeProjectionMatrixFOV(fov=110.0, aspect=width / height, nearVal=0.02, farVal=5.0)
    _, _, rgba, _, _ = p.getCameraImage(width, height, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL)

    rgb = np.reshape(rgba, (height, width, 4))[:, :, :3].astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# Reads keyboard shortcuts and moves the 3D observer camera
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
        bool(keys.get(ord("1"), 0) & p.KEY_WAS_TRIGGERED),
        bool(keys.get(ord("q"), 0) & p.KEY_WAS_TRIGGERED),
    )

# Initialize state variables before starting the main evaluation loop
reset_to_start()
autopilot = True
steering = 0.0
left_cmd = 0.0
right_cmd = 0.0
last_time = time.perf_counter()
fps = 0.0

print("\nControls: Space = Pause/Resume | R = Reset | T = Recovery Test | 1 = Random Light | Arrows/PgUpDn = Camera | Q = Quit\n")

step = 0
try:
    while p.isConnected():
        toggle, reset, recov, light, quit_sim = handle_keys()
        if toggle:
            autopilot = not autopilot
            print(f"Autopilot: {'ACTIVE' if autopilot else 'PAUSED'}")
        if reset:
            reset_to_start()
            print("Reset to start line.")
        if recov:
            spawn_off_center()
            print("Spawned off-center for recovery test.")
        if light:
            randomize_lighting()
        if quit_sim:
            break

        # Query the neural network every 12 physics steps (20 Hz control loop)
        if step % CAPTURE_EVERY_N_STEPS == 0:
            now = time.perf_counter()
            fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now

            frame = get_camera_bgr(224, 224)

            if autopilot:
                # Predict steering angle and slow down automatically during sharp turns
                action = controller.predict(frame)
                steering = float(np.clip(action[0] * STEER_GAIN, -1.0, 1.0))
                throttle = 1.0 - 0.45 * abs(steering)

                # Differential drive mixing to compute left and right wheel speeds
                base_v = throttle * MAX_SPEED
                turn_v = steering * STEER_SENSITIVITY * MAX_SPEED
                left_cmd = float(np.clip(base_v + turn_v, -1.0, 1.0))
                right_cmd = float(np.clip(base_v - turn_v, -1.0, 1.0))
            else:
                steering = 0.0
                left_cmd = 0.0
                right_cmd = 0.0

            # Render telemetry HUD window to monitor inference FPS and predicted steering
            hud = cv2.resize(frame, (336, 336), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(hud, (0, 0), (336, 52), (20, 20, 20), -1)
            cv2.putText(
                hud,
                f"{'AUTOPILOT' if autopilot else 'PAUSED'} | {fps:.1f} Hz",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 0) if autopilot else (0, 200, 255),
                2,
            )
            cv2.putText(
                hud,
                f"Pred Str:{steering:+.3f} | L/R:{left_cmd:+.2f}/{right_cmd:+.2f}",
                (8, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (210, 210, 210),
                1,
            )

            steer_x = int(168 + steering * 120)
            cv2.line(hud, (168, 315), (steer_x, 315), (0, 255, 120), 6)
            cv2.circle(hud, (168, 315), 4, (255, 255, 255), -1)

            cv2.imshow("JetBot Virtual BC Test", hud)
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