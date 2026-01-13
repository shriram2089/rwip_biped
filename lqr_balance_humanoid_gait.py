import mujoco
import mujoco.viewer
import numpy as np
import time

# =========================================================
# 1. GAIN & GAIT CONFIG
# =========================================================
GEAR_WHEEL = 40.0
GEAR_KNEE  = 15.0
GEAR_HIP   = 15.0

# Your "Awesome" Robust Gains (Optimized for 5kg class)
K_LQR = np.array([
    [-280.0, -80.0, -0.005, -120.0, -25.0, -0.08], 
    [350.0,  120.0,  0.02,   450.0,  80.0,  0.35]  
])

# GAIT PARAMETERS
GAIT_FREQ      = 1.8   # Steps per second (Slightly slower for stability)
HIP_AMPL       = 0.22  # Swing amplitude
KNEE_AMPL      = 0.18  # Lift amplitude
TARGET_PITCH_DEG = 3.0 # Forward lean to drive movement

def main():
    model = mujoco.MjModel.from_xml_path("rwip_v4_hw.xml")
    data = mujoco.MjData(model)
    
    # Mapping
    joints = {k: model.joint(k).id for k in ["hip_L", "hip_R", "knee_L", "knee_R", "wheel_joint_L", "wheel_joint_R"]}
    acts = {n: model.actuator(n).id for n in ["hip_motor_L", "knee_motor_L", "wheel_motor_L", "hip_motor_R", "knee_motor_R", "wheel_motor_R"]}

    print("\n--- BIPED STABLE WALK INITIALIZED ---")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.82 
        
        while viewer.is_running():
            step_start = time.time()
            t = data.time
            dt = model.opt.timestep

            # --- 1. STATE ESTIMATION ---
            w, x, y, z = data.qpos[3:7]
            q1 = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)) # Torso Pitch
            dq1 = data.qvel[4] 
            
            # --- 2. SOFT-START RAMPING ---
            # 0.0s - 2.0s: Stand still and settle
            # 2.0s - 4.0s: Gradually lean forward and start leg swing
            walk_ramp = min(max(t - 2.0, 0) / 2.0, 1.0) 
            
            current_target_pitch = np.radians(TARGET_PITCH_DEG) * walk_ramp
            pitch_error = q1 - current_target_pitch

            # Leg states
            q2 = (data.qpos[model.jnt_qposadr[joints["knee_L"]]] + data.qpos[model.jnt_qposadr[joints["knee_R"]]]) / 2.0
            dq2 = (data.qvel[model.jnt_dofadr[joints["knee_L"]]] + data.qvel[model.jnt_dofadr[joints["knee_R"]]]) / 2.0
            q3 = (data.qpos[model.jnt_qposadr[joints["wheel_joint_L"]]] + data.qpos[model.jnt_qposadr[joints["wheel_joint_R"]]]) / 2.0
            dq3 = (data.qvel[model.jnt_dofadr[joints["wheel_joint_L"]]] + data.qvel[model.jnt_dofadr[joints["wheel_joint_R"]]]) / 2.0

            # MASKED LQR STATE: 
            # We zero out Knee Angle (q2) and Knee Vel (dq2) so LQR doesn't fight the gait
            lqr_state = np.array([pitch_error, 0, q3, dq1, 0, dq3])

            # --- 3. SINE GAIT GENERATION ---
            phase_L = np.sin(2 * np.pi * GAIT_FREQ * t) * walk_ramp
            phase_R = np.sin(2 * np.pi * GAIT_FREQ * t + np.pi) * walk_ramp

            hip_target_L = phase_L * (HIP_AMPL * walk_ramp)
            hip_target_R = phase_R * (HIP_AMPL * walk_ramp)
            knee_target_L = max(0, phase_L) * (KNEE_AMPL * walk_ramp)
            knee_target_R = max(0, phase_R) * (KNEE_AMPL * walk_ramp)

            # --- 4. CONTROL CALCULATION ---
            u_lqr = np.dot(K_LQR, lqr_state)
            
            # Reaction Wheels: 100% LQR authority for pitch balance
            wheel_trq = u_lqr[1]

            # Knees: Gait tracking (PD) + small LQR assistance
            def knee_pd(j_id, target):
                q = data.qpos[model.jnt_qposadr[j_id]]
                dq = data.qvel[model.jnt_dofadr[j_id]]
                return (50.0 * (target - q) + 2.5 * (0 - dq))

            knee_trq_L = (u_lqr[0] * 0.3) + knee_pd(joints["knee_L"], knee_target_L)
            knee_trq_R = (u_lqr[0] * 0.3) + knee_pd(joints["knee_R"], knee_target_R)

            # Hips: Direct Sine Tracking
            def hip_pd(j_id, target):
                q = data.qpos[model.jnt_qposadr[j_id]]
                dq = data.qvel[model.jnt_dofadr[j_id]]
                return (80.0 * (target - q) + 4.0 * (0 - dq))

            hip_trq_L = hip_pd(joints["hip_L"], hip_target_L)
            hip_trq_R = hip_pd(joints["hip_R"], hip_target_R)

            # --- 5. APPLY ACTUATION ---
            data.ctrl[acts["wheel_motor_L"]] = data.ctrl[acts["wheel_motor_R"]] = np.clip(wheel_trq / GEAR_WHEEL, -1, 1)
            data.ctrl[acts["knee_motor_L"]] = np.clip(knee_trq_L / GEAR_KNEE, -1, 1)
            data.ctrl[acts["knee_motor_R"]] = np.clip(knee_trq_R / GEAR_KNEE, -1, 1)
            data.ctrl[acts["hip_motor_L"]] = np.clip(hip_trq_L / GEAR_HIP, -1, 1)
            data.ctrl[acts["hip_motor_R"]] = np.clip(hip_trq_R / GEAR_HIP, -1, 1)

            # --- 6. LOGGING ---
            if t % 0.5 < 0.0005:
                mode = "WALK" if t > 2.0 else "STAND"
                print(f"[{mode}] T: {t:.1f} | Pitch: {np.degrees(q1):5.1f} | Wheel: {wheel_trq:5.1f} Nm")

            # --- 7. STEP & SYNC ---
            mujoco.mj_step(model, data)
            viewer.sync()
            
            elapsed = time.time() - step_start
            if dt > elapsed:
                time.sleep(dt - elapsed)

if __name__ == "__main__":
    main()