import mujoco
import mujoco.viewer
import numpy as np
import time
import random
from pynput import keyboard

# =========================================================
# 1. CONFIGURATION
# =========================================================
XML_FILE = "rwip_v4_KE_turn_hw.xml" 

# -- ROBOT PHYSICS --
GEAR_LEG   = 10.0   
GEAR_WHEEL = 10.0   

# -- BALANCE CONTROLLER --
PITCH_KP = 800.0    
PITCH_KD = 60.0     
PITCH_KI = 0.0      
MAX_PITCH_TRQ = 5.0 

# -- YAW CONTROLLER --
YAW_KP = 150.0
YAW_KD = 15.0

# -- LEG CONTROLLER --
HIP_KP, HIP_KD   = 200.0, 10.0
KNEE_KP, KNEE_KD = 200.0, 10.0

# -- WALKING --
STEP_FREQ = 1.4     
MAX_STEP_AMP = 0.2  
KNEE_LIFT = 0.6     

# -- DISTURBANCE SETTINGS --
INITIAL_WAIT      = 5.0  
PUSH_INTERVAL_MIN = 3.0  
PUSH_INTERVAL_MAX = 6.0
PUSH_DURATION     = 0.15 

FORCE_SAGITTAL   = (30, 60)   
FORCE_TRANSVERSE = (20, 40)   
FORCE_VERTICAL   = (50, 100)  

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
# 3. DISTURBANCE MANAGER
# =========================================================
class DisturbanceManager:
    def __init__(self, model):
        self.torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.next_push_time = time.time() + INITIAL_WAIT
        self.active_push = None 
        self.last_push_desc = "None"
        print(f"[DISTURBANCE] System Armed. Warm-up for {INITIAL_WAIT}s...")
        
    def update(self, data):
        now = time.time()
        if self.active_push is None and now > self.next_push_time:
            push_type = random.choice(['sagittal', 'transverse', 'vertical'])
            force = np.zeros(6) 
            if push_type == 'sagittal':
                mag = random.uniform(*FORCE_SAGITTAL) * random.choice([-1, 1])
                force[0] = mag
                self.last_push_desc = f"FRONT/BACK ({mag:.1f}N)"
            elif push_type == 'transverse':
                mag = random.uniform(*FORCE_TRANSVERSE) * random.choice([-1, 1])
                force[1] = mag
                self.last_push_desc = f"SIDEWAYS ({mag:.1f}N)"
            elif push_type == 'vertical':
                mag = -random.uniform(*FORCE_VERTICAL) 
                force[2] = mag
                self.last_push_desc = f"DOWN SLAM ({mag:.1f}N)"

            self.active_push = (force, now + PUSH_DURATION)
            self.next_push_time = now + random.uniform(PUSH_INTERVAL_MIN, PUSH_INTERVAL_MAX)

        if self.active_push:
            force_vec, end_time = self.active_push
            if now < end_time:
                data.xfrc_applied[self.torso_id] = force_vec
                return True
            else:
                data.xfrc_applied[self.torso_id] = np.zeros(6)
                self.active_push = None
                return False
        return False

# =========================================================
# 4. GAIT GENERATOR
# =========================================================
class GaitGenerator:
    def __init__(self):
        self.phase = 0.0 
    def update(self, dt, is_walking):
        if not is_walking: return 0.0, 0.0, -0.1, -0.1 
        self.phase += (2 * np.pi * STEP_FREQ) * dt
        hip_l = -MAX_STEP_AMP * np.sin(self.phase)
        hip_r = -MAX_STEP_AMP * np.sin(self.phase + np.pi)
        lift_l = max(0, np.sin(self.phase)) * KNEE_LIFT
        lift_r = max(0, np.sin(self.phase + np.pi)) * KNEE_LIFT
        return hip_l, hip_r, -0.1 - lift_l, -0.1 - lift_r

# =========================================================
# 5. MAIN LOOP
# =========================================================
WALK_ENABLED = False 
TARGET_PITCH = np.radians(1.0)
TARGET_YAW = 0.0

def on_press(key):
    global WALK_ENABLED
    try:
        if key == keyboard.Key.space:
            WALK_ENABLED = not WALK_ENABLED
    except AttributeError: pass

def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    ids = { name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) 
            for name in ["hip_motor_L", "knee_motor_L", "wheel_motor_L",
                         "hip_motor_R", "knee_motor_R", "wheel_motor_R",
                         "wheel_motor_yaw"] }
    j_ids = { 'hip_l': model.joint("hip_L").id, 'knee_l': model.joint("knee_L").id,
              'hip_r': model.joint("hip_R").id, 'knee_r': model.joint("knee_R").id }
    
    wheel_L_jnt = model.actuator_trnid[ids['wheel_motor_L'], 0]
    wheel_R_jnt = model.actuator_trnid[ids['wheel_motor_R'], 0]
    wheel_Y_jnt = model.actuator_trnid[ids['wheel_motor_yaw'], 0]

    disturber = DisturbanceManager(model)
    walker = GaitGenerator()
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    print("\n=== DISTURBANCE REJECTION V4 (GYRO STABILIZED) ===")
    print(" [SPACE] Toggle Walk | [ESC] Quit")
    
    last_print = time.time()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.88 
        mujoco.mj_step(model, data)
        TARGET_YAW = get_yaw_from_quat(data.qpos[3:7])

        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep

            # --- SENSORS ---
            quat = data.qpos[3:7] 
            pitch = get_pitch_from_quat(quat)
            yaw   = get_yaw_from_quat(quat)
            
            vel_L = data.qvel[model.jnt_dofadr[wheel_L_jnt]].item()
            vel_R = data.qvel[model.jnt_dofadr[wheel_R_jnt]].item()
            vel_Y = data.qvel[model.jnt_dofadr[wheel_Y_jnt]].item()
            rpm_P = ((vel_L + vel_R)/2) * 9.55
            rpm_Y = vel_Y * 9.55

            # --- DISTURBANCE ---
            is_pushed = disturber.update(data)

            # --- CONTROLLER ---
            t_hl, t_hr, t_kl, t_kr = walker.update(dt, WALK_ENABLED)

            # Pitch PID
            p_error = pitch - TARGET_PITCH
            pitch_vel = data.qvel[4] if len(data.qvel) > 4 else 0
            pitch_torque = (PITCH_KP * p_error + PITCH_KD * pitch_vel)
            
            # RPM Limiter (Braking if too fast)
            avg_vel = (vel_L + vel_R) / 2.0
            if abs(rpm_P) > 15000: # Soft Limit
                pitch_torque += -0.05 * avg_vel # Strong braking
            else:
                pitch_torque += -0.02 * avg_vel # Normal Damping
                
            pitch_torque = np.clip(pitch_torque, -MAX_PITCH_TRQ, MAX_PITCH_TRQ)

            # --- FIX: YAW SUPPRESSION ---
            # If Pitch error > 10 deg, DISABLE YAW CONTROL to prevent Gyro Flip
            stability_factor = 1.0
            if abs(np.degrees(pitch)) > 10.0:
                stability_factor = 0.0 # Emergency Priority: PITCH ONLY
            elif abs(np.degrees(pitch)) > 5.0:
                stability_factor = 0.5 # Partial Suppression

            y_error = yaw - TARGET_YAW
            yaw_vel = data.qvel[5] if len(data.qvel) > 5 else 0
            yaw_torque = (YAW_KP * y_error + YAW_KD * yaw_vel) * stability_factor

            # --- APPLY ---
            def get_qv(id): return (data.qpos[model.jnt_qposadr[id]].item(), data.qvel[model.jnt_dofadr[id]].item())
            q_hl, v_hl = get_qv(j_ids['hip_l'])
            q_kl, v_kl = get_qv(j_ids['knee_l'])
            q_hr, v_hr = get_qv(j_ids['hip_r'])
            q_kr, v_kr = get_qv(j_ids['knee_r'])

            data.ctrl[ids['hip_motor_L']]  = (-HIP_KP*(q_hl-t_hl) - HIP_KD*v_hl) / GEAR_LEG
            data.ctrl[ids['knee_motor_L']] = (-KNEE_KP*(q_kl-t_kl) - KNEE_KD*v_kl) / GEAR_LEG
            data.ctrl[ids['hip_motor_R']]  = (-HIP_KP*(q_hr-t_hr) - HIP_KD*v_hr) / GEAR_LEG
            data.ctrl[ids['knee_motor_R']] = (-KNEE_KP*(q_kr-t_kr) - KNEE_KD*v_kr) / GEAR_LEG
            
            data.ctrl[ids['wheel_motor_L']] = pitch_torque / GEAR_WHEEL
            data.ctrl[ids['wheel_motor_R']] = pitch_torque / GEAR_WHEEL
            data.ctrl[ids['wheel_motor_yaw']] = yaw_torque / GEAR_WHEEL

            # --- LOGGING ---
            if time.time() - last_print > 0.2:
                p_deg = np.degrees(pitch)
                y_deg = np.degrees(yaw)
                
                if abs(p_deg) > 20.0: status = "!! FALLEN !!"
                elif abs(p_deg) > 5.0: status = "WOBBLING"
                else: status = "STABLE"

                push_msg = f"ACTIVE ({disturber.last_push_desc})" if is_pushed else "---"
                mode = "WALK" if WALK_ENABLED else "STAND"
                
                suppress_msg = "(SUPPRESSED)" if stability_factor == 0.0 else ""

                print(f"[{status:^10}] Mode: {mode} | Push: {push_msg}")
                print(f"   PITCH : {p_deg:6.1f}° (Trq: {pitch_torque:5.1f} Nm)")
                print(f"   YAW   : {y_deg:6.1f}° (Trq: {yaw_torque:5.1f} Nm) {suppress_msg}")
                print(f"   RPM   : Pitch={rpm_P:5.0f} | Yaw={rpm_Y:5.0f}")
                print("-" * 50)
                last_print = time.time()

            mujoco.mj_step(model, data)
            viewer.sync()
            
            elapsed = time.time() - step_start
            if dt - elapsed > 0: time.sleep(dt - elapsed)

    listener.stop()

if __name__ == "__main__":
    main()