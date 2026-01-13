import mujoco
import mujoco.viewer
import numpy as np
import time
import random

# =========================================================
# 1. INITIAL CONFIG
# =========================================================
GEAR_WHEEL = 40.0
GEAR_KNEE  = 15.0

# Starting with your Hybrid Gold Gains
K_LQR = np.array([
    [-280.0, -80.0, -0.005, -120.0, -25.0, -0.08], 
    [320.0,  120.0,  0.02,   450.0,  80.0,  0.35]  
])

# Tuning step sizes
P_STEP = 10.0
D_STEP = 20.0

def main():
    model = mujoco.MjModel.from_xml_path("rwip_v4_hw.xml")
    data = mujoco.MjData(model)
    
    # Global-like access for the viewer callback
    global K_LQR
    
    joints = {k: model.joint(k).id for k in ["hip_L", "hip_R", "knee_L", "knee_R", "wheel_joint_L", "wheel_joint_R"]}
    acts = {n: model.actuator(n).id for n in ["hip_motor_L", "knee_motor_L", "wheel_motor_L", "hip_motor_R", "knee_motor_R", "wheel_motor_R"]}

    next_push_time = 3.0
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # --- KEYBOARD CALLBACK ---
        def key_callback(keycode):
            global K_LQR
            # Use arrow keys (MuJoCo constants or standard ASCII)
            if keycode == 265: # Up Arrow -> Increase Damping
                K_LQR[1, 3] += D_STEP
            elif keycode == 264: # Down Arrow -> Decrease Damping
                K_LQR[1, 3] -= D_STEP
            elif keycode == 262: # Right Arrow -> Increase Stiffness
                K_LQR[1, 0] += P_STEP
            elif keycode == 263: # Left Arrow -> Decrease Stiffness
                K_LQR[1, 0] -= P_STEP
            
            print(f"Update -> P: {K_LQR[1,0]:.1f} | D: {K_LQR[1,3]:.1f}")

        viewer.key_callback = key_callback
        
        print("\nLIVE TUNING ACTIVE:")
        print("UP/DOWN: Modify Wheel Damping (Kd)")
        print("LEFT/RIGHT: Modify Wheel Stiffness (Kp)")
        print("------------------------------------\n")

        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep

            # 1. State Estimation
            w, x, y, z = data.qpos[3:7]
            q1 = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
            dq1 = data.qvel[4] 
            
            q2 = (data.qpos[model.jnt_qposadr[joints["knee_L"]]] + data.qpos[model.jnt_qposadr[joints["knee_R"]]]) / 2.0
            dq2 = (data.qvel[model.jnt_dofadr[joints["knee_L"]]] + data.qvel[model.jnt_dofadr[joints["knee_R"]]]) / 2.0
            q3 = (data.qpos[model.jnt_qposadr[joints["wheel_joint_L"]]] + data.qpos[model.jnt_qposadr[joints["wheel_joint_R"]]]) / 2.0
            dq3 = (data.qvel[model.jnt_dofadr[joints["wheel_joint_L"]]] + data.qvel[model.jnt_dofadr[joints["wheel_joint_R"]]]) / 2.0

            state = np.array([q1, q2, q3, dq1, dq2, dq3])

            # 2. Random Push Logic
            data.xfrc_applied[model.body("torso").id, :] = 0.0
            if data.time >= next_push_time:
                if data.time < next_push_time + 0.1:
                    data.xfrc_applied[model.body("torso").id, 0] = 12.0 # Fixed 12N for testing
                else:
                    next_push_time = data.time + random.uniform(3.0, 5.0)

            # 3. Control Calculation
            u = np.dot(K_LQR, state)
            
            # Instant power (no ramp for tuning phase)
            wheel_trq = u[1]
            knee_trq = u[0]

            # Emergency Catch
            if abs(dq1) > 1.2:
                wheel_trq += np.sign(dq1) * 15.0

            # 4. Apply
            wheel_cmd = np.clip(wheel_trq / GEAR_WHEEL, -1.0, 1.0)
            knee_cmd = np.clip(knee_trq / GEAR_KNEE, -1.0, 1.0)
            data.ctrl[acts["wheel_motor_L"]] = data.ctrl[acts["wheel_motor_R"]] = wheel_cmd
            data.ctrl[acts["knee_motor_L"]] = data.ctrl[acts["knee_motor_R"]] = knee_cmd

            mujoco.mj_step(model, data)
            viewer.sync()
            
            elapsed = time.time() - step_start
            if dt > elapsed:
                time.sleep(dt - elapsed)

if __name__ == "__main__":
    main()