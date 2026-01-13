import mujoco
import mujoco.viewer
import numpy as np
import time

# =========================================================
# 1. HARDWARE & GAIN CONFIG
# =========================================================
# Gear values should match your XML (Nm per 1.0 control input)
GEAR_HIP   = 15.0
GEAR_KNEE  = 15.0   
GEAR_WHEEL = 25.0  # Increased to 25 as per XML update for "catch" strength

# UPDATED: DAMPED LQR GAINS
# State Vector x = [q1, q2, q3, dq1, dq2, dq3]
# We increased columns 4 (dq1) and 6 (dq3) to ADD "BRAKING"
K_LQR = np.array([
    [-150.0, -60.0, -0.005, -100.0, -25.0, -0.04], # Knee Row (Balanced)
    [320.0,  120.0,  0.02,   280.0,  80.0,  0.25]  # Wheel Row (High Damping)
])


# K_LQR = np.array([
#     [-241.762551, -69.456207, -0.005429, -65.189248, -21.678123, -0.062272],
#     [310.651355, 79.867553, 0.014939, 83.666840, 26.344425, 0.161246],
# ])


# K_LQR = np.array([
#     [-304.37, -83.61, -0.005, -79.97, -26.33, -0.09], # Optimized Knee
#     [320.00,  120.00,  0.02,   277.75, 80.00,  0.25]  # Awesome Wheel (Matched Damping)
# ])

# Hip PD (To keep legs straight/stand still)
HIP_KP = 50.0
HIP_KD = 5.0

def main():
    model = mujoco.MjModel.from_xml_path("rwip_v4_hw.xml")
    data = mujoco.MjData(model)
    
    # Joint IDs
    joints = {
        "hip_L": model.joint("hip_L").id, "hip_R": model.joint("hip_R").id,
        "knee_L": model.joint("knee_L").id, "knee_R": model.joint("knee_R").id,
        "wheel_L": model.joint("wheel_joint_L").id, "wheel_R": model.joint("wheel_joint_R").id
    }
    
    # Actuator IDs
    acts = {n: model.actuator(n).id for n in 
            ["hip_motor_L", "knee_motor_L", "wheel_motor_L", 
             "hip_motor_R", "knee_motor_R", "wheel_motor_R"]}

    # Initialize integral term to fix any steady-state lean (Hardware prep)
    pitch_integral = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.82 # Start height
        
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            
            # --- 1. STATE ESTIMATION ---
            # Torso Pitch
            w, x, y, z = data.qpos[3:7]
            q1 = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
            dq1 = data.qvel[4] 

            # Averaged Joints
            q2 = (data.qpos[model.jnt_qposadr[joints["knee_L"]]] + 
                  data.qpos[model.jnt_qposadr[joints["knee_R"]]]) / 2.0
            dq2 = (data.qvel[model.jnt_dofadr[joints["knee_L"]]] + 
                   data.qvel[model.jnt_dofadr[joints["knee_R"]]]) / 2.0
            
            q3 = (data.qpos[model.jnt_qposadr[joints["wheel_L"]]] + 
                  data.qpos[model.jnt_qposadr[joints["wheel_R"]]]) / 2.0
            dq3 = (data.qvel[model.jnt_dofadr[joints["wheel_L"]]] + 
                   data.qvel[model.jnt_dofadr[joints["wheel_R"]]]) / 2.0

            state = np.array([q1, q2, q3, dq1, dq2, dq3])

            # --- 2. LQR CALCULATION ---
            # u = K * x (Note: sign discovery '+')
            u = np.dot(K_LQR, state) 
            
            # Anti-Lean Integral (Small correction to pull to exactly 0)
            pitch_integral = np.clip(pitch_integral + q1 * dt, -0.2, 0.2)
            
            # Slow ramp-up (1.0s) to let the robot settle
            ramp = min(data.time / 1.0, 1.0)
            knee_trq  = u[0] * ramp
            wheel_trq = (u[1] + pitch_integral * 10.0) * ramp

            # --- 3. SAFETY FUSE ---
            if abs(np.degrees(q1)) > 45:
                knee_trq, wheel_trq, pitch_integral = 0.0, 0.0, 0.0

            # --- 4. APPLY ACTUATION ---
            # Reaction Wheels
            wheel_cmd = np.clip(wheel_trq / GEAR_WHEEL, -1.0, 1.0)
            data.ctrl[acts["wheel_motor_L"]] = wheel_cmd
            data.ctrl[acts["wheel_motor_R"]] = wheel_cmd
            
            # Knees
            knee_cmd = np.clip(knee_trq / GEAR_KNEE, -1.0, 1.0)
            data.ctrl[acts["knee_motor_L"]] = knee_cmd
            data.ctrl[acts["knee_motor_R"]] = knee_cmd

            # Hips (Stand Still PD)
            def hip_pd(joint_id):
                q = data.qpos[model.jnt_qposadr[joint_id]]
                dq = data.qvel[model.jnt_dofadr[joint_id]]
                return -HIP_KP * q - HIP_KD * dq

            data.ctrl[acts["hip_motor_L"]] = hip_pd(joints["hip_L"]) / GEAR_HIP
            data.ctrl[acts["hip_motor_R"]] = hip_pd(joints["hip_R"]) / GEAR_HIP

            # --- 5. LOGGING ---
            if data.time % 0.1 < 0.0005:
                print(f"T: {data.time:.2f} | Pitch: {np.degrees(q1):7.2f}° | Wheel: {wheel_trq:6.2f} Nm")

            mujoco.mj_step(model, data)
            viewer.sync()
            
            elapsed = time.time() - step_start
            if dt > elapsed:
                time.sleep(dt - elapsed)

if __name__ == "__main__":
    main()