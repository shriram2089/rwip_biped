import mujoco
import mujoco.viewer
import numpy as np
import time

# =========================================================
# 1. CONFIGURATION
# =========================================================
XML_FILE = "central_dual_wheel_biped.xml"
XML_FILE = "rwip_v4_KE_turn.xml" # Ensure this matches your file


# -- GOAL --
GOAL_X = 2.0
GOAL_Y = 2.0 

# -- GEARS --
GEAR_LEG   = 200.0   
GEAR_PITCH = 500.0   
GEAR_YAW   = 300.0   

# -- BALANCE PID --
PITCH_KP = 2500.0   
PITCH_KD = 200.0    
PITCH_KI = 400.0    
MAX_I_PITCH = 250.0  

# -- TURN PID --
YAW_KP = 200.0    
YAW_KD = 150.0     
YAW_KI = 20.0     
MAX_I_YAW = 20.0

# -- LEG GAINS --
HIP_KP, HIP_KD   = 150.0, 10.0
KNEE_KP, KNEE_KD = 500.0, 40.0  

# -- WALKING --
STEP_FREQ = 1.6       # Fast cadence to catch the aggressive lean
STEP_AMP_MAG = 0.35   
KNEE_BEND = -0.1  
KNEE_LIFT = 0.7   

# -- GLOBAL STATE --
# FIXED: Aggressive Forward Lean (+10 deg) to force Center of Mass over toes
TARGET_PITCH_WALK = np.radians(10.0) 
TARGET_PITCH_STAND = 0.0
TARGET_YAW = 0.0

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
# 3. GAIT GENERATOR
# =========================================================
class GaitGenerator:
    def __init__(self):
        self.phase = 0.0 
        self.soft_start_done = False
        self.start_angles = {} 
        self.amp_scalar = 0.0 
        
    def soft_start(self, dt, current_angles):
        if not self.start_angles:
            self.start_angles = current_angles.copy()
            return current_angles['hip_l'], current_angles['hip_r'], \
                   current_angles['knee_l'], current_angles['knee_r'], "INIT"

        speed = 0.5 * dt 
        targets = {'hip_l': 0.0, 'hip_r': 0.0, 'knee_l': KNEE_BEND, 'knee_r': KNEE_BEND}
        
        max_diff = 0.0
        for k in targets:
            diff = targets[k] - self.start_angles[k]
            if abs(diff) > 0.001:
                self.start_angles[k] += np.sign(diff) * min(abs(diff), speed)
                max_diff = max(max_diff, abs(diff))
        
        if max_diff < 0.01: self.soft_start_done = True
        return self.start_angles['hip_l'], self.start_angles['hip_r'], \
               self.start_angles['knee_l'], self.start_angles['knee_r'], "SOFT_START"

    def update(self, dt, is_walking, current_angles):
        if not self.soft_start_done:
            return self.soft_start(dt, current_angles)

        if is_walking:
            self.amp_scalar = min(1.0, self.amp_scalar + 0.5 * dt)
        else:
            self.amp_scalar = max(0.0, self.amp_scalar - 2.0 * dt)

        if self.amp_scalar < 0.01:
            return 0.0, 0.0, KNEE_BEND, KNEE_BEND, "STAND"

        self.phase += (2 * np.pi * STEP_FREQ) * dt
        if self.phase > 2 * np.pi: self.phase -= 2 * np.pi
            
        curr_amp = STEP_AMP_MAG * self.amp_scalar
        
        hip_l = curr_amp * np.sin(self.phase)
        hip_r = curr_amp * np.sin(self.phase + np.pi)
        
        lift_l = max(0, np.sin(self.phase)) * KNEE_LIFT
        lift_r = max(0, np.sin(self.phase + np.pi)) * KNEE_LIFT
        
        knee_l = KNEE_BEND - lift_l
        knee_r = KNEE_BEND - lift_r
        
        return hip_l, hip_r, knee_l, knee_r, "WALK"

# =========================================================
# 4. MAIN LOOP
# =========================================================
def main():
    global TARGET_YAW
    
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    ids = { name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) 
            for name in ["hip_motor_L", "knee_motor_L", "hip_motor_R", "knee_motor_R", 
                         "pitch_wheel_motor", "yaw_wheel_motor"] }
    
    j_ids = { 'hip_l': model.joint("hip_L").id, 'knee_l': model.joint("knee_L").id,
              'hip_r': model.joint("hip_R").id, 'knee_r': model.joint("knee_R").id }

    walker = GaitGenerator()
    
    pitch_integral = 0.0
    yaw_integral = 0.0
    prev_pitch = 0.0
    prev_yaw = 0.0
    is_first = True
    last_print = 0.0
    
    walk_enabled = False
    active_target_pitch = TARGET_PITCH_STAND
    last_nav_switch_time = 0.0

    print(f"{'TIME':<6} | {'STATE':<10} | {'POS (X,Y)':<14} | {'DIST':<6} | {'Y_ERR':<6}")
    print("-" * 75)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 1.15 
        step_start = time.time()

        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            t = data.time
            
            # --- 1. SENSORS ---
            quat = data.qpos[3:7] 
            current_pitch = get_pitch_from_quat(quat)
            current_yaw = get_yaw_from_quat(quat)
            pos_x, pos_y = data.qpos[0], data.qpos[1]
            
            if is_first:
                pitch_vel, yaw_vel = 0.0, 0.0
                prev_pitch, prev_yaw = current_pitch, current_yaw
                TARGET_YAW = current_yaw
                is_first = False
            else:
                pitch_vel = (current_pitch - prev_pitch) / dt
                yaw_diff = current_yaw - prev_yaw
                if yaw_diff > np.pi: yaw_diff -= 2*np.pi
                if yaw_diff < -np.pi: yaw_diff += 2*np.pi
                yaw_vel = yaw_diff / dt
                prev_pitch, prev_yaw = current_pitch, current_yaw

            if abs(np.degrees(current_pitch)) > 45.0:
                print("!!! FALL DETECTED - RESETTING !!!")
                mujoco.mj_resetData(model, data)
                data.qpos[2] = 1.15
                pitch_integral, yaw_integral = 0.0, 0.0
                walker = GaitGenerator()
                walk_enabled = False
                time.sleep(0.5)
                continue

            # --- 2. NAVIGATION LOGIC ---
            dx = GOAL_X - pos_x
            dy = GOAL_Y - pos_y
            dist = np.sqrt(dx**2 + dy**2)
            goal_yaw = np.arctan2(dy, dx)
            yaw_err = (goal_yaw - current_yaw + np.pi) % (2 * np.pi) - np.pi
            yaw_err_deg = np.degrees(yaw_err)

            nav_state = "THINKING"
            time_since_switch = t - last_nav_switch_time

            if dist < 0.2:
                walk_enabled = False
                active_target_pitch = TARGET_PITCH_STAND
                TARGET_YAW = current_yaw 
                nav_state = "ARRIVED"
            
            elif walk_enabled:
                if time_since_switch < 1.5:
                    nav_state = "COMMITTED"
                    TARGET_YAW = goal_yaw 
                elif abs(yaw_err_deg) > 20.0:
                    walk_enabled = False
                    last_nav_switch_time = t
                    nav_state = "STOPPING"
                else:
                    TARGET_YAW = goal_yaw 
                    active_target_pitch = TARGET_PITCH_WALK # +10 deg
                    nav_state = "WALKING"
            else:
                if abs(yaw_err_deg) > 5.0:
                    TARGET_YAW = goal_yaw
                    active_target_pitch = TARGET_PITCH_STAND
                    nav_state = "ALIGNING"
                else:
                    walk_enabled = True
                    last_nav_switch_time = t
                    nav_state = "STARTING"

            # --- 3. GAIT ---
            curr_angles = {
                'hip_l': data.qpos[model.jnt_qposadr[j_ids['hip_l']]][0] if not np.isscalar(data.qpos[model.jnt_qposadr[j_ids['hip_l']]]) else data.qpos[model.jnt_qposadr[j_ids['hip_l']]],
                'knee_l': data.qpos[model.jnt_qposadr[j_ids['knee_l']]][0] if not np.isscalar(data.qpos[model.jnt_qposadr[j_ids['knee_l']]]) else data.qpos[model.jnt_qposadr[j_ids['knee_l']]],
                'hip_r': data.qpos[model.jnt_qposadr[j_ids['hip_r']]][0] if not np.isscalar(data.qpos[model.jnt_qposadr[j_ids['hip_r']]]) else data.qpos[model.jnt_qposadr[j_ids['hip_r']]],
                'knee_r': data.qpos[model.jnt_qposadr[j_ids['knee_r']]][0] if not np.isscalar(data.qpos[model.jnt_qposadr[j_ids['knee_r']]]) else data.qpos[model.jnt_qposadr[j_ids['knee_r']]]
            }
            t_hl, t_hr, t_kl, t_kr, gait_state = walker.update(dt, walk_enabled, curr_angles)

            # --- 4. PID ---
            p_err = current_pitch - active_target_pitch
            pitch_integral += p_err * dt
            pitch_integral = np.clip(pitch_integral, -MAX_I_PITCH/PITCH_KI, MAX_I_PITCH/PITCH_KI)
            p_trq = PITCH_KP * p_err + PITCH_KI * pitch_integral + PITCH_KD * pitch_vel

            y_err_ctrl = (current_yaw - TARGET_YAW + np.pi) % (2 * np.pi) - np.pi
            yaw_integral += y_err_ctrl * dt
            yaw_integral = np.clip(yaw_integral, -MAX_I_YAW/YAW_KI, MAX_I_YAW/YAW_KI)
            y_trq = YAW_KP * y_err_ctrl + YAW_KI * yaw_integral + YAW_KD * yaw_vel

            tau_hl = -HIP_KP * (curr_angles['hip_l'] - t_hl) - HIP_KD * data.qvel[model.jnt_dofadr[j_ids['hip_l']]]
            tau_kl = -KNEE_KP * (curr_angles['knee_l'] - t_kl) - KNEE_KD * data.qvel[model.jnt_dofadr[j_ids['knee_l']]]
            tau_hr = -HIP_KP * (curr_angles['hip_r'] - t_hr) - HIP_KD * data.qvel[model.jnt_dofadr[j_ids['hip_r']]]
            tau_kr = -KNEE_KP * (curr_angles['knee_r'] - t_kr) - KNEE_KD * data.qvel[model.jnt_dofadr[j_ids['knee_r']]]

            data.ctrl[ids['hip_motor_L']]   = tau_hl / GEAR_LEG
            data.ctrl[ids['knee_motor_L']]  = tau_kl / GEAR_LEG
            data.ctrl[ids['hip_motor_R']]   = tau_hr / GEAR_LEG
            data.ctrl[ids['knee_motor_R']]  = tau_kr / GEAR_LEG
            
            data.ctrl[ids['pitch_wheel_motor']] = p_trq / GEAR_PITCH
            data.ctrl[ids['yaw_wheel_motor']]   = y_trq / GEAR_YAW

            if data.time - last_print > 0.2:
                print(f"{data.time:6.2f} | {nav_state:10} | {pos_x:5.2f}, {pos_y:5.2f}  | {dist:6.2f} | {yaw_err_deg:6.1f}")
                last_print = data.time

            mujoco.mj_step(model, data)
            viewer.sync()
            
            time_until_next = model.opt.timestep - (time.time() - step_start)
            if time_until_next > 0: time.sleep(time_until_next)

if __name__ == "__main__":
    main()