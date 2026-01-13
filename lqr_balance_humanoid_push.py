import mujoco
import mujoco.viewer
import numpy as np
import time
import random

# =========================================================
# 1. HARDWARE & GAIN CONFIG
# =========================================================
GEAR_HIP   = 15.0
GEAR_KNEE  = 15.0   
GEAR_WHEEL = 40.0  # Increased headroom to handle high-force recovery

# ROBUST RECOVERY GAINS
# We significantly increased column 4 (dq1) to provide massive "braking" 
# when the robot is shoved.
K_LQR = np.array([
    [-280.0, -80.0, -0.005, -120.0, -25.0, -0.08], # Knee Row
    [350.0,  120.0,  0.02,   450.0,  80.0,  0.35]  # Wheel Row (High Damping)
])

HIP_KP = 50.0
HIP_KD = 5.0

def main():
    model = mujoco.MjModel.from_xml_path("rwip_v4_hw.xml")
    data = mujoco.MjData(model)
    
    # Joint & Actuator Mapping
    joints = {k: model.joint(k).id for k in ["hip_L", "hip_R", "knee_L", "knee_R", "wheel_joint_L", "wheel_joint_R"]}
    acts = {n: model.actuator(n).id for n in ["hip_motor_L", "knee_motor_L", "wheel_motor_L", "hip_motor_R", "knee_motor_R", "wheel_motor_R"]}

    pitch_integral = 0.0
    
    # Disturbance Variables
    next_push_time = 3.0  
    push_duration = 0.1   
    push_force = 0.0      

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.82 
        
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            
            # --- 1. STATE ESTIMATION ---
            w, x, y, z = data.qpos[3:7]
            q1 = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
            dq1 = data.qvel[4] 

            # Averaged states for 2D balance
            q2 = (data.qpos[model.jnt_qposadr[joints["knee_L"]]] + data.qpos[model.jnt_qposadr[joints["knee_R"]]]) / 2.0
            dq2 = (data.qvel[model.jnt_dofadr[joints["knee_L"]]] + data.qvel[model.jnt_dofadr[joints["knee_R"]]]) / 2.0
            
            q3 = (data.qpos[model.jnt_qposadr[joints["wheel_joint_L"]]] + data.qpos[model.jnt_qposadr[joints["wheel_joint_R"]]]) / 2.0
            dq3 = (data.qvel[model.jnt_dofadr[joints["wheel_joint_L"]]] + data.qvel[model.jnt_dofadr[joints["wheel_joint_R"]]]) / 2.0

            state = np.array([q1, q2, q3, dq1, dq2, dq3])

            # --- 2. DISTURBANCE LOGIC (RANDOM PUSH) ---
            data.xfrc_applied[model.body("torso").id, :] = 0.0
            
            if data.time >= next_push_time:
                if data.time < next_push_time + push_duration:
                    if push_force == 0.0: 
                        # Range: -15N to 15N
                        push_force = random.uniform(-15, 15)
                        print(f"T: {data.time:.2f} | !!! PUSHING with {push_force:.2f} N !!!")
                    
                    data.xfrc_applied[model.body("torso").id, 0] = push_force
                else:
                    push_force = 0.0
                    next_push_time = data.time + random.uniform(3.0, 5.0)

            # --- 3. LQR & CONTROL ---
            u = np.dot(K_LQR, state) 
            
            # Anti-Lean Integral
            pitch_integral = np.clip(pitch_integral + q1 * dt, -0.3, 0.3)
            
            ramp = min(data.time / 1.0, 1.0)
            knee_trq  = u[0] * ramp
            wheel_trq = (u[1] + pitch_integral * 15.0) * ramp

            # INCREASED SAFETY FUSE: Give it room to recover from a tilt
            if abs(np.degrees(q1)) > 70:
                knee_trq, wheel_trq, pitch_integral = 0.0, 0.0, 0.0

            # --- 4. APPLY ACTUATION ---
            wheel_cmd = np.clip(wheel_trq / GEAR_WHEEL, -1.0, 1.0)
            knee_cmd = np.clip(knee_trq / GEAR_KNEE, -1.0, 1.0)

            data.ctrl[acts["wheel_motor_L"]] = data.ctrl[acts["wheel_motor_R"]] = wheel_cmd
            data.ctrl[acts["knee_motor_L"]] = data.ctrl[acts["knee_motor_R"]] = knee_cmd

            # Hip PD (Keep torso vertical relative to legs)
            def get_hip_ctrl(j_name):
                q = data.qpos[model.jnt_qposadr[joints[j_name]]]
                dq = data.qvel[model.jnt_dofadr[joints[j_name]]]
                return (-HIP_KP * q - HIP_KD * dq) / GEAR_HIP

            data.ctrl[acts["hip_motor_L"]] = get_hip_ctrl("hip_L")
            data.ctrl[acts["hip_motor_R"]] = get_hip_ctrl("hip_R")

            # --- 5. LOGGING & SYNC ---
            if data.time % 0.5 < 0.0005:
                print(f"T: {data.time:.2f} | Pitch: {np.degrees(q1):7.2f}° | Wheel Trq: {wheel_trq:6.2f} Nm")

            mujoco.mj_step(model, data)
            viewer.sync()
            
            elapsed = time.time() - step_start
            if dt > elapsed:
                time.sleep(dt - elapsed)

if __name__ == "__main__":
    main()