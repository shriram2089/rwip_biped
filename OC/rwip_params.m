function params = rwip_params()
    % RWIP_PARAMS
    % Physical parameters for a 5kg-class planar biped with reaction wheels.
    
    params.g = 9.81;

    % --- 1. GEOMETRY (Meters) ---
    l_thigh = 0.22;
    l_shank = 0.22;
    l_torso = 0.30;
    
    % --- 2. MASSES (kg) ---
    m_torso = 1.8;
    m_thigh = 0.45;
    m_shank = 0.30;
    m_rw    = 0.9;  % 20% of total mass
    
    % --- 3. COM LOCATIONS (Meters from proximal joint) ---
    c_thigh = 0.10; 
    c_shank = 0.10;
    c_torso = 0.15;
    
    % --- 4. INERTIAS (kg*m^2) ---
    % Slender rod approx for legs, Box for torso, Disk for Wheel
    I_thigh = (1/12) * m_thigh * l_thigh^2;
    I_shank = (1/12) * m_shank * l_shank^2;
    I_torso = 0.03; 
    I_rw    = 0.5 * m_rw * (0.06^2); % 6cm radius disk
    
    % --- 5. LIMITS ---
    % Torque Limits (Nm)
    params.tau_hip_max  = 12.0;
    params.tau_knee_max = 12.0;
    params.tau_rw_max   = 2.5;  % Nominal limit (overridden in experiments)
    
    % Joint Limits (Rad)
    params.q_min = [-pi/3; -pi; -pi; -pi; -pi; -Inf]; % [theta, hip_sw, knee_sw, hip_st, knee_st, rw]
    params.q_max = [ pi/3;  pi;  pi;  pi;  pi;  Inf];
    
    % --- 6. GROUPING FOR SYMBOLIC FUNCTIONS ---
    % These vectors match the arguments required by get_M and get_G
    params.masses   = [m_torso, m_thigh, m_shank, m_rw];
    params.lengths  = [l_torso, l_thigh, l_shank];
    params.coms     = [c_torso, c_thigh, c_shank];
    params.inertias = [I_torso, I_thigh, I_shank, I_rw];
end