import os
import time
import numpy as np
import cv2
import pygame
import pybullet as p
import pybullet_data

# Lateral road clearance and high texture resolution so the simulated track
# matches the exact physical proportions of the JetBot and renders good road edges
SIDE_MARGIN_M = 0.03
TEX_W = 1600
TEX_H = 2000
ROAD_HALF_PX = 80

# Driving parameters: cruise speed at 35% to keep manual driving smooth and preventing
# physics instability during tight turns, a 30% deadzone avoids analog stick drift
MAX_CRUISE_SPEED = 0.35
STEER_SENSITIVITY = 0.80
STICK_DEADZONE = 0.30

# Movement speeds for panning and zooming the 3D observer camera
CAMERA_PAN_SPEED = 0.025
CAMERA_ZOOM_SPEED = 0.04

# Resolve file paths relative to this script so the simulation runs on any machine
script_dir = os.path.dirname(os.path.abspath(__file__))
urdf_path = os.path.join(script_dir, "jetbot.urdf")
texture_path = os.path.join(script_dir, "custom_jetbot_track.png")

# Generates a closed Catmull-Rom spline passing directly through all control points
# with continuous tangents so corners are smooth rather than polygonal
def track(ctrl_pts, samples_per_seg=80):
    n = len(ctrl_pts)
    curve = []
    for i in range(n):
        p0 = ctrl_pts[(i - 1) % n]
        p1 = ctrl_pts[i]
        p2 = ctrl_pts[(i + 1) % n]
        p3 = ctrl_pts[(i + 2) % n]

        t = np.linspace(0, 1, samples_per_seg, endpoint=False)[:, None]
        t2 = t * t
        t3 = t2 * t

        pt = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        curve.append(pt)
    return np.vstack(curve)


# Procedurally draws the top-down circuit texture with grass noise, kerbs, lane lines,
# start/finish grid, and directional arrows to provide clear visual cues for the camera
def generate_track_texture(save_path):
    # Use a fixed random seed so the background grass texture remains identical across runs
    rng = np.random.default_rng(42)
    img = np.zeros((TEX_H, TEX_W, 3), dtype=np.uint8)
    img[:, :] = (54, 138, 52)
    noise = rng.integers(-8, 9, size=(TEX_H, TEX_W, 1), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Normalized [0, 1] circuit waypoints designed to include straights, hairpins, and S-curves
    waypoints_norm = np.array([
        [0.16, 0.72],
        [0.16, 0.52],
        [0.16, 0.30],
        [0.21, 0.14],
        [0.33, 0.10],
        [0.43, 0.18],
        [0.46, 0.31],
        [0.53, 0.37],
        [0.61, 0.31],
        [0.65, 0.17],
        [0.76, 0.10],
        [0.85, 0.19],
        [0.86, 0.40],
        [0.86, 0.65],
        [0.82, 0.85],
        [0.70, 0.91],
        [0.57, 0.85],
        [0.48, 0.76],
        [0.37, 0.76],
        [0.27, 0.86],
        [0.18, 0.84],
    ], dtype=np.float64)

    # Resample 1200 uniformly spaced points along the arc length so curvature checks
    # are computed at consistent spatial intervals around the circuit
    pts_px = waypoints_norm * np.array([TEX_W, TEX_H])
    dense_pts = track(pts_px, samples_per_seg=80)

    diffs = np.diff(np.vstack([dense_pts, dense_pts[0]]), axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum_len[-1]
    n_uniform = 1200
    uniform_s = np.linspace(0, total_len, n_uniform, endpoint=False)
    track_pts = np.column_stack([
        np.interp(uniform_s, cum_len, np.append(dense_pts[:, 0], dense_pts[0, 0])),
        np.interp(uniform_s, cum_len, np.append(dense_pts[:, 1], dense_pts[0, 1])),
    ])

    poly_pts = track_pts.astype(np.int32).reshape((-1, 1, 2))
    kerb_w = 14

    # Draw continuous white outer kerbs first
    cv2.polylines(img, [poly_pts], isClosed=True, color=(242, 242, 242),
                  thickness=(ROAD_HALF_PX + kerb_w) * 2, lineType=cv2.LINE_AA)

    # Overlay red kerb highlights on high-curvature segments to visually signal sharp turns
    for i in range(0, n_uniform, 14):
        p_prev = track_pts[(i - 14) % n_uniform]
        p_curr = track_pts[i]
        p_next = track_pts[(i + 14) % n_uniform]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        angle = np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], np.dot(v1, v2))
        if abs(angle) > 0.09:
            seg = track_pts[i:min(i + 8, n_uniform)].astype(np.int32).reshape((-1, 1, 2))
            if len(seg) > 1:
                cv2.polylines(img, [seg], isClosed=False, color=(36, 36, 215),
                              thickness=(ROAD_HALF_PX + kerb_w) * 2, lineType=cv2.LINE_AA)

    # Draw white lane borders and dark asphalt surface inside
    cv2.polylines(img, [poly_pts], isClosed=True, color=(235, 235, 235),
                  thickness=(ROAD_HALF_PX + 5) * 2, lineType=cv2.LINE_AA)
    cv2.polylines(img, [poly_pts], isClosed=True, color=(45, 45, 48),
                  thickness=ROAD_HALF_PX * 2, lineType=cv2.LINE_AA)

    # Draw a checkered start/finish line on the left straight as a visual landmark
    start_x = int(0.16 * TEX_W)
    start_y = int(0.52 * TEX_H)
    sq = 16
    for r in range(2):
        for c in range(-5, 5):
            col = (245, 245, 245) if (r + c) % 2 == 0 else (25, 25, 25)
            cv2.rectangle(img, (start_x + c * sq, start_y + (r - 1) * sq),
                          (start_x + (c + 1) * sq, start_y + r * sq), col, -1)

    # Draw white directional arrows along the centerline to indicate forward driving direction
    for i in range(20, n_uniform - 15, 32):
        p_curr = track_pts[i]
        p_next = track_pts[(i + 5) % n_uniform]
        tangent = p_next - p_curr
        tangent /= (np.linalg.norm(tangent) + 1e-8)
        normal = np.array([-tangent[1], tangent[0]])

        tip = p_curr + tangent * 18
        wing_l = p_curr - tangent * 14 + normal * 20
        wing_r = p_curr - tangent * 14 - normal * 20
        chevron = np.array([wing_l, tip, wing_r], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [chevron], isClosed=False, color=(240, 240, 240),
                      thickness=7, lineType=cv2.LINE_AA)

    # Add a dark border around the outer mat edges and save the generated PNG
    cv2.rectangle(img, (4, 4), (TEX_W - 5, TEX_H - 5), (25, 25, 25), 10)
    cv2.imwrite(save_path, img)
    return track_pts


# Initialize Pygame to read analog gamepad axes, keeping keyboard controls as fallback
pygame.init()
pygame.joystick.init()

joystick = None
if pygame.joystick.get_count() > 0:
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"Gamepad connected: {joystick.get_name()} (axes: {joystick.get_numaxes()})")
else:
    print("No gamepad detected. Keyboard driving enabled (I/J/K/L).")

track_pts_px = generate_track_texture(texture_path)

# Connect to PyBullet GUI and configure Earth gravity
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

# Load JetBot URDF temporarily at the origin to compute its exact bounding box width
robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0.05])

min_y = float("inf")
max_y = float("-inf")
for link_idx in range(-1, p.getNumJoints(robot_id)):
    aabb_min, aabb_max = p.getAABB(robot_id, link_idx)
    min_y = min(min_y, aabb_min[1])
    max_y = max(max_y, aabb_max[1])

# Scale the physical floor mat from the robot's measured width so the road proportions stay accurate
robot_width_m = float(np.clip(max_y - min_y, 0.10, 0.25))
lane_width_m = robot_width_m + 2.0 * SIDE_MARGIN_M
road_ratio = (2.0 * ROAD_HALF_PX) / TEX_W
MAT_WIDTH_M = lane_width_m / road_ratio
MAT_HEIGHT_M = MAT_WIDTH_M * (TEX_H / TEX_W)

print(f"Detected JetBot width: {robot_width_m * 100:.1f} cm")
print(f"Configured lane width: {lane_width_m * 100:.1f} cm (+{SIDE_MARGIN_M * 100:.1f} cm per side)")
print(f"Track mat dimensions:  {MAT_WIDTH_M:.2f} m x {MAT_HEIGHT_M:.2f} m")

# Build a custom flat ground mesh with explicit UV coordinates for 1:1 texture mapping
half_w = MAT_WIDTH_M / 2.0
half_h = MAT_HEIGHT_M / 2.0

floor_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half_w, half_h, 0.01])
floor_vis = p.createVisualShape(
    shapeType=p.GEOM_MESH,
    vertices=[
        [-half_w,  half_h, 0.0],
        [ half_w,  half_h, 0.0],
        [ half_w, -half_h, 0.0],
        [-half_w, -half_h, 0.0],
    ],
    indices=[0, 3, 2, 0, 2, 1],
    uvs=[
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
    ],
    normals=[[0.0, 0.0, 1.0]] * 4
)
floor_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=floor_col,
                             baseVisualShapeIndex=floor_vis, basePosition=[0, 0, -0.01])

tex_id = p.loadTexture(texture_path)
p.changeVisualShape(floor_id, -1, textureUniqueId=tex_id, specularColor=[0.05, 0.05, 0.05])

# Convert 2D image centerline pixels into 3D world meter coordinates
track_centerline_m = np.column_stack([
    (track_pts_px[:, 0] / TEX_W - 0.5) * MAT_WIDTH_M,
    (0.5 - track_pts_px[:, 1] / TEX_H) * MAT_HEIGHT_M,
])

START_POS = [
    (0.16 - 0.5) * MAT_WIDTH_M,
    (0.5 - 0.52) * MAT_HEIGHT_M,
    0.04
]
START_ORN = p.getQuaternionFromEuler([0.0, 0.0, np.pi / 2.0])

INIT_CAM_DIST = max(MAT_WIDTH_M, MAT_HEIGHT_M) * 0.95
INIT_CAM_YAW = 0.0
INIT_CAM_PITCH = -65.0
INIT_CAM_TARGET = [0.0, 0.0, 0.0]

# Map URDF joint and link names to their integer IDs instead of hardcoding indices
joint_map = {}
for i in range(p.getNumJoints(robot_id)):
    info = p.getJointInfo(robot_id, i)
    joint_map[info[1].decode("utf-8")] = i
    joint_map[info[12].decode("utf-8")] = i

LEFT_WHEEL = joint_map["left_wheel_hinge"]
RIGHT_WHEEL = joint_map["right_wheel_hinge"]
CAMERA_LINK = joint_map["camera_link"]

# Apply high lateral friction to drive wheels for grip and zero friction to chassis/caster
# so the robot pivots smoothly during differential turns
for link_idx in range(-1, p.getNumJoints(robot_id)):
    if link_idx in (LEFT_WHEEL, RIGHT_WHEEL):
        p.changeDynamics(
            robot_id,
            link_idx,
            lateralFriction=1.5,
            spinningFriction=0.02,
            rollingFriction=0.005
        )
    else:
        p.changeDynamics(
            robot_id,
            link_idx,
            lateralFriction=0.0,
            spinningFriction=0.0,
            rollingFriction=0.0
        )

# Sends normalized [-1.0, 1.0] angular velocity commands to the left and right wheel motors
def set_wheel_speeds(left_speed, right_speed, max_rad_per_sec=16.0):
    p.setJointMotorControl2(robot_id, LEFT_WHEEL, p.VELOCITY_CONTROL,
                            targetVelocity=left_speed * max_rad_per_sec, force=5.0)
    p.setJointMotorControl2(robot_id, RIGHT_WHEEL, p.VELOCITY_CONTROL,
                            targetVelocity=right_speed * max_rad_per_sec, force=5.0)

# Resets both the JetBot pose/velocities and the 3D observer camera to their initial state
def reset_simulation_state():
    p.resetBasePositionAndOrientation(robot_id, posObj=START_POS, ornObj=START_ORN)
    p.resetBaseVelocity(robot_id, linearVelocity=[0.0, 0.0, 0.0], angularVelocity=[0.0, 0.0, 0.0])
    set_wheel_speeds(0.0, 0.0)
    p.resetDebugVisualizerCamera(
        cameraDistance=INIT_CAM_DIST,
        cameraYaw=INIT_CAM_YAW,
        cameraPitch=INIT_CAM_PITCH,
        cameraTargetPosition=INIT_CAM_TARGET
    )

# Randomizes light angle, floor brightness, and color tint to test visual robustness across lighting changes
def randomize_lighting():
    lx = np.random.uniform(-4.0, 4.0)
    ly = np.random.uniform(-4.0, 4.0)
    lz = np.random.uniform(0.8, 4.5)
    p.configureDebugVisualizer(lightPosition=[lx, ly, lz])

    brightness = np.random.uniform(0.45, 1.35)
    warm_shift = np.random.uniform(-0.10, 0.10)
    r_tint = float(np.clip(brightness + warm_shift, 0.35, 1.45))
    g_tint = float(np.clip(brightness, 0.35, 1.45))
    b_tint = float(np.clip(brightness - warm_shift, 0.35, 1.45))
    p.changeVisualShape(floor_id, -1, rgbaColor=[r_tint, g_tint, b_tint, 1.0])

    bg = float(np.clip(brightness * 0.65, 0.20, 0.90))
    p.configureDebugVisualizer(rgbBackground=[bg, bg, bg])
    print(f"Lighting updated -> Brightness: {brightness:.2f}, LightPos: ({lx:.1f}, {ly:.1f}, {lz:.1f})")

# Captures a 224x224 RGB image from the JetBot's front camera
def get_jetbot_camera_image(width=224, height=224):
    link_state = p.getLinkState(robot_id, CAMERA_LINK, computeForwardKinematics=True)
    cam_pos = np.array(link_state[4])
    cam_orn = link_state[5]

    rot_matrix = np.array(p.getMatrixFromQuaternion(cam_orn)).reshape(3, 3)
    forward_vec = rot_matrix[:, 0]
    up_vec = rot_matrix[:, 2]

    view_matrix = p.computeViewMatrix(
        cameraEyePosition=cam_pos.tolist(),
        cameraTargetPosition=(cam_pos + forward_vec * 0.5).tolist(),
        cameraUpVector=up_vec.tolist()
    )
    proj_matrix = p.computeProjectionMatrixFOV(
        fov=110.0,
        aspect=float(width) / float(height),
        nearVal=0.02,
        farVal=5.0
    )
    _, _, rgb_img, _, _ = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL
    )
    return np.reshape(rgb_img, (height, width, 4))[:, :, :3].astype(np.uint8)

# Rescales analog stick values smoothly outside the deadzone so control starts without sudden jumps
def apply_deadzone(val, threshold=STICK_DEADZONE):
    if abs(val) < threshold:
        return 0.0
    sign = 1.0 if val > 0 else -1.0
    return sign * (abs(val) - threshold) / (1.0 - threshold)

# Reads gamepad axes/buttons via Pygame and keyboard/camera events via PyBullet
def process_all_inputs(prev_btn_states):
    throttle = 0.0
    steering = 0.0
    reset_triggered = False
    rand_light = False
    quit_triggered = False

    # Read gamepad sticks, D-pad, and buttons
    pygame.event.pump()
    curr_btn_states = [False] * 8
    if joystick is not None:
        num_axes = joystick.get_numaxes()
        raw_steer = apply_deadzone(joystick.get_axis(0)) if num_axes > 0 else 0.0
        raw_throt = -apply_deadzone(joystick.get_axis(1)) if num_axes > 1 else 0.0

        # Zero out small accidental forward/reverse drift during pure left/right stick turns
        if abs(raw_steer) > 0.35 and abs(raw_throt) < 0.30:
            raw_throt = 0.0

        steering = float(np.clip(raw_steer, -1.0, 1.0))
        throttle = float(np.clip(raw_throt, -1.0, 1.0))

        # Support D-pad input for digital steering and driving
        if joystick.get_numhats() > 0:
            hat_x, hat_y = joystick.get_hat(0)
            if hat_x != 0:
                steering = float(hat_x)
            if hat_y != 0:
                throttle = float(hat_y)

        num_btns = min(joystick.get_numbuttons(), 8)
        for b in range(num_btns):
            curr_btn_states[b] = bool(joystick.get_button(b))

        # Edge-triggered button checks so holding a button does not trigger repeatedly
        if curr_btn_states[2] and not prev_btn_states[2]:
            reset_triggered = True
        if curr_btn_states[3] and not prev_btn_states[3]:
            rand_light = True

    # Read PyBullet keyboard events for fallback driving and shortcuts
    keys = p.getKeyboardEvents()

    if ord('i') in keys and keys[ord('i')] & p.KEY_IS_DOWN:
        throttle = 1.0
    if ord('k') in keys and keys[ord('k')] & p.KEY_IS_DOWN:
        throttle = -1.0
    if ord('j') in keys and keys[ord('j')] & p.KEY_IS_DOWN:
        steering = -1.0
    if ord('l') in keys and keys[ord('l')] & p.KEY_IS_DOWN:
        steering = 1.0

    # Pan and zoom the 3D observer camera with arrow keys and PageUp/PageDown
    cam_info = p.getDebugVisualizerCamera()
    yaw, pitch, dist, target = cam_info[8], cam_info[9], cam_info[10], list(cam_info[11])
    yaw_rad = np.radians(yaw)
    fwd_vec = np.array([-np.sin(yaw_rad), np.cos(yaw_rad)])
    right_vec = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])
    moved = False

    if p.B3G_UP_ARROW in keys and keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN:
        target[0] += fwd_vec[0] * CAMERA_PAN_SPEED
        target[1] += fwd_vec[1] * CAMERA_PAN_SPEED
        moved = True
    if p.B3G_DOWN_ARROW in keys and keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN:
        target[0] -= fwd_vec[0] * CAMERA_PAN_SPEED
        target[1] -= fwd_vec[1] * CAMERA_PAN_SPEED
        moved = True
    if p.B3G_LEFT_ARROW in keys and keys[p.B3G_LEFT_ARROW] & p.KEY_IS_DOWN:
        target[0] -= right_vec[0] * CAMERA_PAN_SPEED
        target[1] -= right_vec[1] * CAMERA_PAN_SPEED
        moved = True
    if p.B3G_RIGHT_ARROW in keys and keys[p.B3G_RIGHT_ARROW] & p.KEY_IS_DOWN:
        target[0] += right_vec[0] * CAMERA_PAN_SPEED
        target[1] += right_vec[1] * CAMERA_PAN_SPEED
        moved = True
    if p.B3G_PAGE_UP in keys and keys[p.B3G_PAGE_UP] & p.KEY_IS_DOWN:
        dist = max(0.25, dist - CAMERA_ZOOM_SPEED)
        moved = True
    if p.B3G_PAGE_DOWN in keys and keys[p.B3G_PAGE_DOWN] & p.KEY_IS_DOWN:
        dist = min(6.0, dist + CAMERA_ZOOM_SPEED)
        moved = True

    if moved:
        p.resetDebugVisualizerCamera(dist, yaw, pitch, target)

    if ord('r') in keys and keys[ord('r')] & p.KEY_WAS_TRIGGERED:
        reset_triggered = True
    if ord('1') in keys and keys[ord('1')] & p.KEY_WAS_TRIGGERED:
        rand_light = True
    if ord('q') in keys and keys[ord('q')] & p.KEY_WAS_TRIGGERED:
        quit_triggered = True

    return throttle, steering, reset_triggered, rand_light, quit_triggered, curr_btn_states


# Initialize robot and camera at their default starting state
reset_simulation_state()
btn_states = [False] * 8

print("\nJETBOT SIMULATION & CONTROLLER CONTROLS")
print("  Gamepad Left Stick / D-Pad / I-J-K-L : Drive JetBot")
print("  Gamepad X / R                        : Reset JetBot and camera to start line")
print("  Gamepad Y / Key 1                    : Randomize ambient lighting")
print("  Arrow Keys / PgUpDn                  : Pan & zoom 3D observer camera freely")
print("  Ctrl + Left Drag                     : Orbit / tilt 3D camera angle with mouse")
print("  Q                                    : Quit simulation\n")

# Main simulation loop running at 240 Hz physics rate
step = 0
while p.isConnected():
    (throttle, steering, reset_triggered,
     rand_light, quit_triggered, btn_states) = process_all_inputs(btn_states)

    if reset_triggered:
        reset_simulation_state()
        print("Simulation reset to initial state.")
    if rand_light:
        randomize_lighting()
    if quit_triggered:
        break

    # Differential drive kinematics mixing forward speed and steering rate
    base_v = throttle * MAX_CRUISE_SPEED
    turn_v = steering * STEER_SENSITIVITY * MAX_CRUISE_SPEED
    left_cmd = float(np.clip(base_v + turn_v, -1.0, 1.0))
    right_cmd = float(np.clip(base_v - turn_v, -1.0, 1.0))
    set_wheel_speeds(left_cmd, right_cmd)

    p.stepSimulation()

    # Render onboard JetBot camera preview with live telemetry overlay every 8 steps (~30 FPS)
    if step % 8 == 0:
        frame_rgb = get_jetbot_camera_image(224, 224)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        hud_preview = cv2.resize(frame_bgr, (336, 336), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(hud_preview, (0, 0), (336, 36), (20, 20, 20), -1)
        telem_text = f"Thr:{throttle:+.2f} Str:{steering:+.2f} L/R:{left_cmd:+.2f}/{right_cmd:+.2f}"
        cv2.putText(hud_preview, telem_text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        center_x = 168
        steer_x = int(center_x + steering * 120)
        cv2.line(hud_preview, (center_x, 315), (steer_x, 315), (0, 255, 120), 6)
        cv2.circle(hud_preview, (center_x, 315), 4, (255, 255, 255), -1)

        cv2.imshow("JetBot Onboard Camera (224x224)", hud_preview)

        cv_key = cv2.waitKey(1) & 0xFF
        if cv_key == ord('r'):
            reset_simulation_state()
            print("Simulation reset to initial state.")
        elif cv_key == ord('q'):
            break

    step += 1
    time.sleep(1.0 / 240.0)

# Close OpenCV windows and terminate PyBullet and Pygame cleanly
cv2.destroyAllWindows()
pygame.quit()
p.disconnect()