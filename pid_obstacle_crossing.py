import mujoco
import mujoco.viewer
import numpy as np
import time

# =========================================================
# 1. CONFIGURATION
# =========================================================
XML_FILE = "rwip_v4_KE_OC.xml" 

# -- GEARS --
GEAR_HIP   = 200.0
GEAR_KNEE  = 200.0
GEAR_WHEEL = 100.0 

# -- BALANCE PID --
BALANCE_KP = 1000.0   
BALANCE_KD = 80.0    
BALANCE_KI = 600.0
MAX_I_TERM = 150.0  

# -- LEG GAINS --
HIP_KP, HIP_KD   = 150.0, 10.0
KNEE_KP, KNEE_KD = 200.0, 15.0

# -- GEOMETRY --
L1 = 0.5
L2 = 0.5
MAX_REACH = L1 + L2 - 0.02 

# =========================================================
# 2. MATH HELPERS
# =========================================================
def get_bezier_point(t, p0, p1, p2):
    """Smooth bell curve trajectory"""
    return (1-t)**2 * p0 + 2*(1-t)*t * p1 + t**2 * p2

def inverse_kinematics(target_x, target_z):
    """Calculates Hip/Knee angles to place foot at (x,z) relative to hip"""
    r = np.sqrt(target_x**2 + target_z**2)
    if r > MAX_REACH:
        ratio = MAX_REACH / r
        target_x *= ratio
        target_z *= ratio
        r = MAX_REACH

    # Knee (Law of Cosines)
    cos_knee = (r**2 - L1**2 - L2**2) / (-2 * L1 * L2)
    cos_knee = np.clip(cos_knee, -1.0, 1.0)
    knee_angle = - (np.pi - np.arccos(cos_knee))
    
    # Hip
    alpha = np.arctan2(-target_z, target_x) 
    cos_beta = (L2**2 - L1**2 - r**2) / (-2 * L1 * r)
    cos_beta = np.clip(cos_beta, -1.0, 1.0)
    beta = np.arccos(cos_beta)
    
    hip_angle = (np.pi/2 - alpha) - beta
    
    return hip_angle, knee_angle

# =========================================================
# 3. MAIN CONTROLLER
# =========================================================
def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    # IDs
    ids = { name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) 
            for name in ["hip_motor_L", "knee_motor_L", "wheel_motor_L",
                         "hip_motor_R", "knee_motor_R", "wheel_motor_R"] }
    
    j_ids = {
        'hip_L': model.joint("hip_L").id, 'knee_L': model.joint("knee_L").id,
        'hip_R': model.joint("hip_R").id, 'knee_R': model.joint("knee_R").id
    }

    state = "SETTLE"
    traj_start_time = 0
    pitch_integral = 0.0
    prev_pitch = 0.0
    is_first = True
    last_debug_print = 0

    # -- Initial Targets --
    q_hip_L_target, q_knee_L_target = 0.0, 0.0
    q_hip_R_target, q_knee_R_target = 0.0, 0.0
    target_pitch_deg = 0.0 
    
    # Track foot positions for smooth interpolation
    l_foot_curr = np.array([0.0, -1.0])
    r_foot_curr = np.array([0.0, -1.0])

    print(f"{'TIME':<6} | {'STATE':<15} | {'PITCH':<8} | {'TRQ':<8} | {'ACTION'}")
    print("-" * 70)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        start_time = time.time()
        
        while viewer.is_running():
            step_start = time.time()
            current_time = data.time
            dt = model.opt.timestep

            # --- SENSORS ---
            pitch_rad = data.qpos[model.joint('root_pitch').qposadr[0]]
            pitch_deg = np.degrees(pitch_rad)
            
            if is_first:
                pitch_vel = 0.0
                prev_pitch = pitch_rad
                is_first = False
            else:
                pitch_vel = (pitch_rad - prev_pitch) / dt
                prev_pitch = pitch_rad

            # --- STATE MACHINE ---
            
            if state == "SETTLE":
                # Just stand still and stabilize
                if current_time > 1.0:
                    state = "PLAN_L"

            elif state == "PLAN_L":
                traj_start_time = current_time
                swing_duration = 2.0  
                
                # Trajectory: Ground -> Box
                p0 = np.array([0.0, -1.0]) 
                p2 = np.array([0.3, -0.9])  # On Box
                p1 = np.array([0.1, -0.6])  # High Arc
                
                state = "STEP_L"

            elif state == "STEP_L":
                t = (current_time - traj_start_time) / swing_duration
                if t >= 1.0:
                    t = 1.0
                    state = "SHIFT_FWD"
                    traj_start_time = current_time
                    l_foot_curr = p2 # Update current pos

                # Left swings, Right stands
                foot_pos = get_bezier_point(t, p0, p1, p2)
                q_hip_L_target, q_knee_L_target = inverse_kinematics(foot_pos[0], foot_pos[1])
                q_hip_R_target, q_knee_R_target = 0.0, 0.0 # Right leg stiff

            elif state == "SHIFT_FWD":
                # Shift weight forward aggressively
                t = (current_time - traj_start_time) / 2.0 
                if t >= 1.0:
                    t = 1.0
                    state = "PLAN_R"

                # 1. Pull Left Leg Back (Effective Move Forward)
                # From 0.3 (front) to -0.2 (under/behind body)
                curr_x = 0.3 + (-0.2 - 0.3) * t
                q_hip_L_target, q_knee_L_target = inverse_kinematics(curr_x, -0.9)
                l_foot_curr = np.array([curr_x, -0.9])

                # 2. Lean Forward into the step
                target_pitch_deg = 15.0 * np.sin(t * np.pi) # Wave lean
                
                # 3. Prepare Right Leg (Drag toe)
                q_hip_R_target, q_knee_R_target = 0.1, -0.1

            elif state == "PLAN_R":
                traj_start_time = current_time
                swing_duration = 1.5 
                
                p0 = np.array([-0.2, -1.0]) # Dragging behind
                p2 = np.array([0.2, -0.9])  # Landing forward
                p1 = np.array([0.0, -0.7])  # Mid height
                
                state = "STEP_R"

            elif state == "STEP_R":
                t = (current_time - traj_start_time) / swing_duration
                if t >= 1.0: 
                    t = 1.0
                    state = "CENTERING"
                    traj_start_time = current_time
                    r_foot_curr = p2

                # Right swings
                foot_pos = get_bezier_point(t, p0, p1, p2)
                q_hip_R_target, q_knee_R_target = inverse_kinematics(foot_pos[0], foot_pos[1])
                
                # Maintain Left Support
                q_hip_L_target, q_knee_L_target = inverse_kinematics(l_foot_curr[0], l_foot_curr[1])
                
                # Reduce Lean
                target_pitch_deg = 15.0 * (1.0 - t)

            elif state == "CENTERING":
                # Final Phase: Make it look natural by centering hips between feet
                t = (current_time - traj_start_time) / 2.0
                if t >= 1.0: 
                    t = 1.0
                    state = "DONE"

                # Current Feet relative to Hip: Left at -0.2, Right at +0.2
                # We want Hip exactly in middle.
                # Left Foot Target: -0.15 (Slightly wide stance)
                # Right Foot Target: +0.15 
                # Z Height: -0.95 (Stand tall)
                
                # Smoothly interpolate both legs to symmetric stance
                # Left
                lx = -0.2 + (-0.15 - (-0.2)) * t
                lz = -0.9 + (-0.95 - (-0.9)) * t
                q_hip_L_target, q_knee_L_target = inverse_kinematics(lx, lz)
                
                # Right
                rx = 0.2 + (0.15 - 0.2) * t
                rz = -0.9 + (-0.95 - (-0.9)) * t
                q_hip_R_target, q_knee_R_target = inverse_kinematics(rx, rz)
                
                target_pitch_deg = 0.0

            # --- BALANCE LOOP ---
            target_rad = np.radians(target_pitch_deg)
            error = pitch_rad - target_rad
            
            pitch_integral += error * dt
            limit = MAX_I_TERM / BALANCE_KI
            pitch_integral = np.clip(pitch_integral, -limit, limit)
            
            wheel_torque = (BALANCE_KP * error + 
                            BALANCE_KI * pitch_integral + 
                            BALANCE_KD * pitch_vel)

            # --- LEG CONTROL ---
            # Standard PD for legs
            q_l = data.qpos[model.jnt_qposadr[j_ids['hip_L']]]
            dq_l = data.qvel[model.jnt_dofadr[j_ids['hip_L']]]
            t_hip_l = -HIP_KP * (q_l - q_hip_L_target) - HIP_KD * dq_l
            
            q_lk = data.qpos[model.jnt_qposadr[j_ids['knee_L']]]
            dq_lk = data.qvel[model.jnt_dofadr[j_ids['knee_L']]]
            t_knee_l = -KNEE_KP * (q_lk - q_knee_L_target) - KNEE_KD * dq_lk

            q_r = data.qpos[model.jnt_qposadr[j_ids['hip_R']]]
            dq_r = data.qvel[model.jnt_dofadr[j_ids['hip_R']]]
            t_hip_r = -HIP_KP * (q_r - q_hip_R_target) - HIP_KD * dq_r
            
            q_rk = data.qpos[model.jnt_qposadr[j_ids['knee_R']]]
            dq_rk = data.qvel[model.jnt_dofadr[j_ids['knee_R']]]
            t_knee_r = -KNEE_KP * (q_rk - q_knee_R_target) - KNEE_KD * dq_rk

            # --- APPLY ---
            data.ctrl[ids['hip_motor_L']]   = t_hip_l / GEAR_HIP
            data.ctrl[ids['knee_motor_L']]  = t_knee_l / GEAR_KNEE
            data.ctrl[ids['wheel_motor_L']] = wheel_torque / GEAR_WHEEL
            
            data.ctrl[ids['hip_motor_R']]   = t_hip_r / GEAR_HIP
            data.ctrl[ids['knee_motor_R']]  = t_knee_r / GEAR_KNEE
            data.ctrl[ids['wheel_motor_R']] = wheel_torque / GEAR_WHEEL

            # --- TELEMETRY ---
            if current_time - last_debug_print > 0.2:
                print(f"{current_time:6.2f} | {state:15} | {pitch_deg:8.2f} | {wheel_torque:8.1f} | TgtPitch: {target_pitch_deg:.1f}")
                last_debug_print = current_time

            mujoco.mj_step(model, data)
            viewer.sync()
            
            if (model.opt.timestep - (time.time() - step_start)) > 0:
                time.sleep(model.opt.timestep - (time.time() - step_start))

if __name__ == "__main__":
    main()