import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# =========================================================
# MJPC SETTINGS
# =========================================================
XML_FILE = "rwip_v4_terrain.xml"
HORIZON = 20        # Increased for better look-ahead on stairs
SAMPLES = 120        # Increased for better search coverage
ELITE_RATIO = 0.1   
PLANNING_STEP = 2  # Increased for performance (simulating 0.02s per plan)

# Refined Weights
W_PITCH  = 150.0    # Extreme priority on staying vertical
W_HEIGHT = 80.0     
W_VEL    = 40.0     
W_SMOOTH = 1.0      # Penalize large changes in torque

WALK_ENABLED = False

model = mujoco.MjModel.from_xml_path(XML_FILE)

class MJPC_Controller:
    def __init__(self, model):
        self.model = model
        self.nu = model.nu
        self.mean_plan = np.zeros((HORIZON, self.nu))
        self.std_plan = 0.3 * np.ones((HORIZON, self.nu))
        self.best_cost = float('inf')

    def get_cost(self, data):
        # 1. Pitch
        w, x, y, z = data.qpos[3:7]
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        
        # 2. Height
        height = data.qpos[2]
        
        # 3. Forward Velocity
        target_v = 0.8 if WALK_ENABLED else 0.0 # Faster target to climb stairs
        vel = data.qvel[0]
        
        # 4. Joint Limits (Physical Soft Constraint)
        # Penalize knees if they approach 0 (locking out) or max bend
        knee_L = data.qpos[model.joint('knee_L').qposadr]
        knee_R = data.qpos[model.joint('knee_R').qposadr]
        limit_cost = 0
        if knee_L > -0.1 or knee_L < -1.4: limit_cost += 10.0
        
        return (W_PITCH * pitch**2 + 
                W_HEIGHT * (height - 0.82)**2 + 
                W_VEL * (vel - target_v)**2 + 
                limit_cost)

    def optimize(self, current_data):
        costs = np.zeros(SAMPLES)
        noise = np.random.normal(0, self.std_plan, (SAMPLES, HORIZON, self.nu))
        samples = self.mean_plan + noise
        
        sim_data = mujoco.MjData(self.model)
        
        for i in range(SAMPLES):
            # Reset sim_data to current physical state
            sim_data.qpos[:] = current_data.qpos[:]
            sim_data.qvel[:] = current_data.qvel[:]
            sim_data.time = current_data.time
            
            sample_cost = 0
            for t in range(HORIZON):
                sim_data.ctrl[:] = np.clip(samples[i, t], -1, 1)
                mujoco.mj_step(self.model, sim_data)
                sample_cost += self.get_cost(sim_data)
            costs[i] = sample_cost

        # Debug Stats
        self.best_cost = np.min(costs)
        avg_cost = np.mean(costs)

        # Update Strategy (CEM)
        elites = np.argsort(costs)[:int(SAMPLES * ELITE_RATIO)]
        self.mean_plan = np.mean(samples[elites], axis=0)
        
        best_action = self.mean_plan[0].copy()
        self.mean_plan[:-1] = self.mean_plan[1:]
        self.mean_plan[-1] = 0
        
        return best_action, avg_cost

def on_press(key):
    global WALK_ENABLED
    try:
        if key == keyboard.Key.up: WALK_ENABLED = True
        elif key == keyboard.Key.down: WALK_ENABLED = False
    except: pass

def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    controller = MJPC_Controller(model)
    
    listener = keyboard.Listener(on_press=on_press); listener.start()

    print(f"\n{'TIME':>8} | {'PITCH':>7} | {'HEIGHT':>7} | {'BEST_COST':>10} | {'ACT_MEAN':>8}")
    print("-" * 60)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start_time = time.time()
            
            # GET CURRENT STATE
            w, x, y, z = data.qpos[3:7]
            pitch_deg = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
            height = data.qpos[2]
            
            # RUN OPTIMIZATION
            action, avg_cost = controller.optimize(data)
            data.ctrl[:] = action
            
            # DEBUG PRINT (Every 0.2s of simulation time)
            if data.time % 0.2 < model.opt.timestep * PLANNING_STEP:
                act_mag = np.mean(np.abs(action))
                print(f"{data.time:8.2f} | {pitch_deg:7.1f}° | {height:7.2f}m | {controller.best_cost:10.1f} | {act_mag:8.2f}")

            # STEP PHYSICS
            for _ in range(PLANNING_STEP):
                mujoco.mj_step(model, data)
            
            viewer.sync()
            
            # Maintain planning loop timing
            elapsed = time.time() - start_time
            if elapsed < 0.01:
                time.sleep(0.01 - elapsed)

if __name__ == "__main__":
    main()