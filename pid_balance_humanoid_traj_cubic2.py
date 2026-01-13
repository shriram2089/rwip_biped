import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# =========================================================
# 1. TUNING & CONFIG
# =========================================================
XML_FILE = "rwip_v4_KE_turn_hw2.xml" 

# -- GEARS --
GEAR_LEG   = 10.0   
GEAR_WHEEL = 10.0   

# -- BALANCE PID (PITCH) --
PITCH_KP = 800.0    
PITCH_KD = 60.0     
PITCH_KI = 0.0      
MAX_PITCH_TRQ = 5.0 # Torque Clamp

# -- RPM DAMPING --
RPM_DAMPING_ACTIVE = 0.020  
RPM_DAMPING_PARKED = 0.050  

# -- YAW PID --
# FIX 1: Reduced KP to prevent violent twisting
YAW_KP = 100.0      # Was 150.0
YAW_KD = 15.0

# -- LEG GAINS --
HIP_KP, HIP_KD   = 200.0, 10.0
KNEE_KP, KNEE_KD = 200.0, 10.0

# -- WALKING --
STEP_FREQ = 1.5     
MAX_STEP_AMP = 0.2  
KNEE_LIFT = 0.35    

WALK_ENABLED = False

# -- OFFSET --
TARGET_PITCH = np.radians(1.0) 
TARGET_YAW = 0.0

# =========================================================
# TRAJECTORY PLANNING CONFIG
# =========================================================
PLANNING_ENABLED = True
GOAL_X, GOAL_Y   = -10.0, 0.0 # 180 degree turn
LOOKAHEAD_DIST   = 0.5

# FIX 2: Extremely smooth turning to prevent snap-oversteer
TURN_SMOOTHING   = 0.01     # Was 0.05

YAW_TOLERANCE    = 0.8      
WAIT_TIME_START  = 3.0      

# =========================================================
# 2. HELPER MATH
# =========================================================
def get_yaw_from_quat(q):
    w, x, y, z = q
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    return np.arctan2(siny_cosp, cosy_cosp)

def get_pitch_from_quat(q):
    w, x, y, z = q
    sinp = 2 * (w * y - z * x)
    return np.arcsin(np.clip(sinp, -1, 1))

# =========================================================
# 3. GAIT GENERATOR (SOFT START INCLUDED)
# =========================================================
class GaitGenerator:
    def __init__(self):
        self.phase = 0.0 
        self.walk_start_time = None 
        
    def update(self, dt, is_walking, step_amp):
        if not is_walking:
            self.walk_start_time = None 
            return 0.0, 0.0, -0.1, -0.1 

        if self.walk_start_time is None:
            self.walk_start_time = time.time()

        # Soft start ramp
        elapsed = time.time() - self.walk_start_time
        ramp_factor = np.clip(elapsed / 2.0, 0.0, 1.0)
        
        current_amp = step_amp * ramp_factor
        current_lift = KNEE_LIFT * ramp_factor

        self.phase += (2 * np.pi * STEP_FREQ) * dt
        if self.phase > 2 * np.pi:
            self.phase -= 2 * np.pi
            
        hip_l = -current_amp * np.sin(self.phase)
        hip_r = -current_amp * np.sin(self.phase + np.pi)
        
        lift_l = max(0, np.sin(self.phase)) * current_lift
        lift_r = max(0, np.sin(self.phase + np.pi)) * current_lift
        
        knee_l = -0.1 - lift_l
        knee_r = -0.1 - lift_r
        
        return hip_l, hip_r, knee_l, knee_r

# =========================================================
# 4. TRAJECTORY PLANNER
# =========================================================
class TrajectoryPlanner:
    def __init__(self, start_x, start_y, start_yaw):
        self.start_time = time.time()
        self.waypoints = self.generate_cubic_curve(start_x, start_y, start_yaw)
        self.is_finished = False
        self.status = "INIT"
        print(f"[PLANNER] Cubic Curve generated. Start Heading: {np.degrees(start_yaw):.1f} deg")

    def generate_cubic_curve(self, sx, sy, start_yaw):
        dist = np.hypot(GOAL_X - sx, GOAL_Y - sy)
        P0 = np.array([sx, sy])
        P1 = np.array([sx + (dist * 0.5) * np.cos(start_yaw), sy + (dist * 0.5) * np.sin(start_yaw)])
        P2 = np.array([GOAL_X, sy]) 
        P3 = np.array([GOAL_X, GOAL_Y])
        
        t_values = np.linspace(0, 1, 200) 
        curve = []
        for t in t_values:
            point = ((1-t)**3 * P0) + (3 * (1-t)**2 * t * P1) + (3 * (1-t) * t**2 * P2) + (t**3 * P3)
            curve.append(point)
        return np.array(curve)

    def get_command(self, current_x, current_y, current_yaw):
        if time.time() - self.start_time < WAIT_TIME_START:
            self.status = "WAITING"
            return current_yaw, False, 0.0

        dist_to_goal = np.hypot(GOAL_X - current_x, GOAL_Y - current_y)
        stop_threshold = 0.5 if self.is_finished else 0.2

        if dist_to_goal < stop_threshold:
            self.status = "PARKED"
            if not self.is_finished:
                print(f"[PLANNER] Goal Reached! Engaging Parking Brake.")
                self.is_finished = True
            return current_yaw, False, 0.0

        if self.is_finished and dist_to_goal > 0.5:
             self.is_finished = False

        dists = np.linalg.norm(self.waypoints - np.array([current_x, current_y]), axis=1)
        closest_idx = np.argmin(dists)
        lookahead_idx = min(closest_idx + 5, len(self.waypoints) - 1)
        target_pt = self.waypoints[lookahead_idx]

        dx = target_pt[0] - current_x
        dy = target_pt[1] - current_y
        desired_yaw = np.arctan2(dy, dx)

        diff = desired_yaw - current_yaw
        while diff > np.pi: diff -= 2*np.pi
        while diff < -np.pi: diff += 2*np.pi
        
        new_target_yaw = current_yaw + (diff * TURN_SMOOTHING)

        # FIX 3: NEVER STOP WALKING
        # Even if error is huge, we keep a minimum step size (0.3x)
        # This keeps the feet moving, which provides stability during the twist.
        yaw_err = abs(diff)
        if yaw_err > np.radians(45):
            self.status = "SHARP TURN"
            return new_target_yaw, True, MAX_STEP_AMP * 0.3 
        elif yaw_err > np.radians(20):
            self.status = "SLOW TURN"
            return new_target_yaw, True, MAX_STEP_AMP * 0.5
        else:
            self.status = "FULL SPEED"
            return new_target_yaw, True, MAX_STEP_AMP

# =========================================================
# 5. INPUT & MAIN
# =========================================================
def on_press(key):
    global WALK_ENABLED, TARGET_YAW, TARGET_PITCH, PLANNING_ENABLED
    try:
        if key == keyboard.Key.esc:
            PLANNING_ENABLED = False
            print(">> OVERRIDE: Manual Control Engaged")
        if key.char == 'w':
            TARGET_PITCH += np.radians(0.5)
            print(f">> BAL: Lean BACK ({np.degrees(TARGET_PITCH):.1f} deg)")
        elif key.char == 's':
            TARGET_PITCH -= np.radians(0.5)
            print(f">> BAL: Lean FWD ({np.degrees(TARGET_PITCH):.1f} deg)")
    except AttributeError: pass

def main():
    global TARGET_YAW, WALK_ENABLED, TARGET_PITCH

    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    ids = { name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) 
            for name in ["hip_motor_L", "knee_motor_L", "wheel_motor_L",
                         "hip_motor_R", "knee_motor_R", "wheel_motor_R",
                         "wheel_motor_yaw"] }
    
    j_ids = {
        'hip_l': model.joint("hip_L").id, 'knee_l': model.joint("knee_L").id,
        'hip_r': model.joint("hip_R").id, 'knee_r': model.joint("knee_R").id
    }
    
    wheel_L_jnt = model.actuator_trnid[ids['wheel_motor_L'], 0]
    wheel_R_jnt = model.actuator_trnid[ids['wheel_motor_R'], 0]
    wheel_Y_jnt = model.actuator_trnid[ids['wheel_motor_yaw'], 0]

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    walker = GaitGenerator()
    planner = None 
    
    prev_pitch = 0.0
    prev_yaw = 0.0
    pitch_integral = 0.0
    is_first = True
    current_step_amp = MAX_STEP_AMP
    last_print = time.time()

    print("\n=== ROBUST CONTROLLER V12 (NO STOPPING) ===")
    print(" [MODE] Continuous motion enabled to stabilize turns.")
    print("===================================================\n")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.88 
        mujoco.mj_step(model, data) 
        
        init_q = data.qpos[3:7]
        init_yaw = get_yaw_from_quat(init_q)
        planner = TrajectoryPlanner(data.qpos[0], data.qpos[1], init_yaw)
        
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            
            # --- 1. SENSORS ---
            quat = data.qpos[3:7] 
            current_x = data.qpos[0]
            current_y = data.qpos[1]
            current_pitch = get_pitch_from_quat(quat)
            current_yaw   = get_yaw_from_quat(quat)
            
            vel_L = data.qvel[model.jnt_dofadr[wheel_L_jnt]].item()
            vel_R = data.qvel[model.jnt_dofadr[wheel_R_jnt]].item()
            
            if is_first:
                pitch_vel, yaw_vel = 0.0, 0.0
                prev_pitch, prev_yaw = current_pitch, current_yaw
                is_first = False
            else:
                pitch_vel = (current_pitch - prev_pitch) / dt
                yaw_vel   = (current_yaw - prev_yaw) / dt
                prev_pitch, prev_yaw = current_pitch, current_yaw

            # --- SAFETY CUTOFF ---
            if abs(np.degrees(current_pitch)) > 45.0:
                print(f"!! FALL DETECTED (Pitch: {np.degrees(current_pitch):.1f}) - CUTTING POWER !!")
                data.ctrl[:] = 0.0
                mujoco.mj_step(model, data)
                viewer.sync()
                continue

            # --- 2. PLANNER ---
            if PLANNING_ENABLED:
                TARGET_YAW, WALK_ENABLED, current_step_amp = planner.get_command(
                    current_x, current_y, current_yaw
                )
            else:
                current_step_amp = MAX_STEP_AMP

            # --- 3. GAIT ---
            t_hl, t_hr, t_kl, t_kr = walker.update(dt, WALK_ENABLED, current_step_amp)

            # --- 4. PID + DAMPING + CLAMPING ---
            p_error = current_pitch - TARGET_PITCH
            pitch_integral += p_error * dt
            pitch_integral = np.clip(pitch_integral, -5.0, 5.0)
            
            raw_torque = (PITCH_KP * p_error + PITCH_KI * pitch_integral + PITCH_KD * pitch_vel)
            
            avg_wheel_vel = (vel_L + vel_R) / 2.0
            damping_val = RPM_DAMPING_PARKED if planner.is_finished else RPM_DAMPING_ACTIVE
            damping_torque = -damping_val * avg_wheel_vel
            
            total_pitch_torque = raw_torque + damping_torque
            total_pitch_torque = np.clip(total_pitch_torque, -MAX_PITCH_TRQ, MAX_PITCH_TRQ)
            
            y_error = current_yaw - TARGET_YAW
            while y_error > np.pi: y_error -= 2*np.pi
            while y_error < -np.pi: y_error += 2*np.pi
            yaw_torque = (YAW_KP * y_error + YAW_KD * yaw_vel)

            # --- 5. CONTROL ---
            def get_qv(id): return (data.qpos[model.jnt_qposadr[id]].item(), data.qvel[model.jnt_dofadr[id]].item())
            q_hl, v_hl = get_qv(j_ids['hip_l'])
            q_kl, v_kl = get_qv(j_ids['knee_l'])
            q_hr, v_hr = get_qv(j_ids['hip_r'])
            q_kr, v_kr = get_qv(j_ids['knee_r'])

            data.ctrl[ids['hip_motor_L']]  = (-HIP_KP*(q_hl-t_hl) - HIP_KD*v_hl) / GEAR_LEG
            data.ctrl[ids['knee_motor_L']] = (-KNEE_KP*(q_kl-t_kl) - KNEE_KD*v_kl) / GEAR_LEG
            data.ctrl[ids['hip_motor_R']]  = (-HIP_KP*(q_hr-t_hr) - HIP_KD*v_hr) / GEAR_LEG
            data.ctrl[ids['knee_motor_R']] = (-KNEE_KP*(q_kr-t_kr) - KNEE_KD*v_kr) / GEAR_LEG
            
            data.ctrl[ids['wheel_motor_L']] = total_pitch_torque / GEAR_WHEEL
            data.ctrl[ids['wheel_motor_R']] = total_pitch_torque / GEAR_WHEEL
            data.ctrl[ids['wheel_motor_yaw']] = yaw_torque / GEAR_WHEEL

            # --- 6. DEBUG ---
            if time.time() - last_print > 0.2:
                rpm_Y = data.qvel[model.jnt_dofadr[wheel_Y_jnt]].item() * 9.55
                rpm_P = avg_wheel_vel * 9.55 
                status_msg = planner.status if PLANNING_ENABLED else "MANUAL"
                
                print(f"\n--- TIME: {data.time:.2f} s ---")
                print(f"STATUS   : {status_msg}")
                print(f"POSITION : X={current_x:.2f}, Y={current_y:.2f}")
                print(f"YAW      : Curr={np.degrees(current_yaw):.1f} / Tgt={np.degrees(TARGET_YAW):.1f} deg")
                print(f"PITCH    : {np.degrees(current_pitch):.2f} (Tgt: {np.degrees(TARGET_PITCH):.1f})")
                print(f"RPM      : Yaw={rpm_Y:.0f}, Pitch={rpm_P:.0f}")
                print("-" * 30)
                last_print = time.time()

            mujoco.mj_step(model, data)
            viewer.sync()
            
            elapsed = time.time() - step_start
            if dt - elapsed > 0: time.sleep(dt - elapsed)

    listener.stop()

if __name__ == "__main__":
    main()