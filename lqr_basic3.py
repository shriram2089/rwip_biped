import mujoco
import mujoco.viewer
import numpy as np
import time

# --- 1. SETUP ---
xml_path = "rwip_basic.xml" 
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)
mujoco.mj_resetData(model, data)

# --- 2. GAINS (From your MATLAB output) ---
# Row 1: Knee Logic
# Row 2: Wheel Logic
K = np.array([
    [-220.358717, -85.745260, -0.070073, -67.068711, -30.437459, -0.269555], 
    [-239.318956, -170.378111, -0.059943, -76.034560, -42.746769, -0.283449]
])

# --- 3. RUN WITH DEBUG PRINTS ---
with mujoco.viewer.launch_passive(model, data) as viewer:
    
    # 1. Start VERY small (0.01 rad is ~0.5 degrees)
    # If it fails here, the logic is inverted.
    data.qpos[0] = 0.01 
    
    start_time = time.time()
    step_count = 0
    
    print(f"{'STEP':<6} | {'ANGLE (rad)':<12} | {'CMD WHEEL (Nm)':<15} | {'ACTION'}")
    print("-" * 60)

    while viewer.is_running():
        # Get State
        state = np.concatenate([data.qpos, data.qvel])
        
        # Calculate Control u = -Kx
        u = -K @ state
        
        # MATLAB Row 1 -> Knee
        # MATLAB Row 2 -> Wheel
        raw_knee  = u[0]
        raw_wheel = u[1]
        
        # Clip
        knee_torque  = np.clip(raw_knee, -100, 100)
        wheel_torque = np.clip(raw_wheel, -100, 100)
        
        # --- DEBUG LOGIC ---
        # Print every 20 steps (approx every 0.04 seconds)
        if step_count % 20 == 0:
            angle = data.qpos[0]
            
            # DIAGNOSIS:
            # If Angle is POSITIVE (+0.01), Torque must be POSITIVE to correct it.
            # If Angle is POSITIVE and Torque is NEGATIVE, it will push it DOWN faster.
            action = "✅ Correcting"
            if (angle > 0 and wheel_torque < 0) or (angle < 0 and wheel_torque > 0):
                 action = "❌ ATTACKING (Wrong Sign!)"
            
            print(f"{step_count:<6} | {angle:<12.4f} | {wheel_torque:<15.2f} | {action}")

        # Safety Cutoff: If it falls more than 45 degrees, stop printing to save terminal
        if abs(data.qpos[0]) > 1.0:
            print("\n⚠️ ROBOT FELL. STOPPING.")
            break

        # Apply to XML Actuators
        # Actuator 0 = Wheel
        # Actuator 1 = Knee
        data.ctrl[0] = wheel_torque
        data.ctrl[1] = knee_torque
        
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
        step_count += 1