import mujoco
import mujoco.viewer
import numpy as np
from scipy.optimize import minimize
import time

model = mujoco.MjModel.from_xml_path("rwip_v2_swingup.xml")
data = mujoco.MjData(model)

# --- REAL-TIME SYNC PARAMETERS ---
MPC_FREQ = 20.0  # Run MPC at 20Hz (Every 0.05s)
MPC_DT = 1.0 / MPC_FREQ
PHYSICS_DT = model.opt.timestep # 0.002s
# How many physics steps fit into one MPC step? (0.05 / 0.002 = 25 steps)
STEPS_PER_CONTROL = int(MPC_DT / PHYSICS_DT)

# Shorter Horizon (N=5) to speed up calculation, since we run physics faster now
N = 5  

def mpc_objective(u_flat, init_qpos, init_qvel):
    u_seq = u_flat.reshape((N, 2))
    cost = 0.0
    
    d_copy = mujoco.MjData(model)
    d_copy.qpos[:] = init_qpos
    d_copy.qvel[:] = init_qvel
    
    for i in range(N):
        d_copy.ctrl[:] = u_seq[i]
        
        # Predict forward by the SAME amount we step in real simulation
        # This matches the optimizer's prediction to the "burst" stepping below
        for _ in range(STEPS_PER_CONTROL):
            mujoco.mj_step(model, d_copy)
            
        # Cost: Upright (qpos[0]=0, qpos[1]=0)
        cost += 500.0 * (d_copy.qpos[0]**2) # Ankle
        cost += 500.0 * (d_copy.qpos[1]**2) # Knee
        
        # Penalize velocity heavily so it stops at top
        cost += 10.0 * (d_copy.qvel[0]**2 + d_copy.qvel[1]**2)
        
        # Minimal penalty on wheel speed (Let it spin fast!)
        cost += 0.001 * (d_copy.qvel[2]**2)
        cost += 0.1 * np.sum(u_seq[i]**2)
        
    return cost

print(f"Starting Real-Time MPC... (Stepping physics {STEPS_PER_CONTROL} times per MPC update)")

with mujoco.viewer.launch_passive(model, data) as viewer:
    mujoco.mj_step(model, data) # Warmup
    
    last_mpc_time = time.time()
    
    while viewer.is_running():
        loop_start = time.time()
        
        # 1. Get State
        qpos = data.qpos.copy()
        qvel = data.qvel.copy()
        
        # 2. Run Optimization
        # We assume this takes < 0.05s. If it takes longer, we will lag slightly.
        bounds = [(-1, 1), (-1, 1)] * N
        res = minimize(mpc_objective, np.zeros(N*2), args=(qpos, qvel), 
                       method='SLSQP', bounds=bounds, options={'maxiter': 3, 'ftol': 1e-2})
        
        best_u = res.x[:2]
        data.ctrl[:] = best_u
        
        # 3. BURST STEPPING (The Fix)
        # Advance physics by 0.05s instantly to match real-time expectation
        for _ in range(STEPS_PER_CONTROL):
            mujoco.mj_step(model, data)
        
        # 4. Update Visuals
        viewer.sync()
        
        # 5. Precision Timing
        # If optimization + physics was FASTER than 0.05s, sleep the difference.
        # If it was SLOWER, don't sleep (just catch up).
        processing_time = time.time() - loop_start
        if processing_time < MPC_DT:
            time.sleep(MPC_DT - processing_time)