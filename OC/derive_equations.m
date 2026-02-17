function derive_equations()
    % DERIVE_EQUATIONS
    % Symbolically derives the Equations of Motion (Lagrangian)
    % and generates optimized MATLAB functions.

    disp('Deriving equations of motion... this may take a moment.');
    
    syms theta qh_sw qk_sw qh_st qk_st phi_rw real
    syms dtheta dqh_sw dqk_sw dqh_st dqk_st dphi_rw real
    syms g real
    % Parameter vectors
    syms m_torso m_thigh m_shank m_rw real
    syms l_torso l_thigh l_shank real
    syms c_torso c_thigh c_shank real
    syms I_torso I_thigh I_shank I_rw real

    % State Vectors
    q  = [theta; qh_sw; qk_sw; qh_st; qk_st; phi_rw];
    dq = [dtheta; dqh_sw; dqk_sw; dqh_st; dqk_st; dphi_rw];

    % --- KINEMATICS ---
    % Stance Foot fixed at (0,0)
    
    % Angles (Absolute)
    th_th_st = theta + qh_st;           % Stance Thigh
    th_sk_st = th_th_st + qk_st;        % Stance Shank
    
    th_th_sw = theta + qh_sw;           % Swing Thigh
    th_sk_sw = th_th_sw + qk_sw;        % Swing Shank

    % Position Vectors
    p_knee_st = l_shank * [sin(th_sk_st); cos(th_sk_st); 0];
    p_hip     = p_knee_st + l_thigh * [sin(th_th_st); cos(th_th_st); 0];
    
    % COMs
    p_c_sk_st = c_shank * [sin(th_sk_st); cos(th_sk_st); 0];
    p_c_th_st = p_knee_st + c_thigh * [sin(th_th_st); cos(th_th_st); 0];
    p_c_torso = p_hip + c_torso * [sin(theta); cos(theta); 0];
    
    % Swing Leg (Hip Downwards)
    p_knee_sw = p_hip + l_thigh * [sin(th_th_sw); -cos(th_th_sw); 0];
    p_c_th_sw = p_hip + c_thigh * [sin(th_th_sw); -cos(th_th_sw); 0];
    p_c_sk_sw = p_knee_sw + c_shank * [sin(th_sk_sw); -cos(th_sk_sw); 0];
    
    % Reaction Wheel (Mounted on Stance Thigh, offset)
    p_rw = p_knee_st + 0.1 * [sin(th_th_st); cos(th_th_st); 0]; 

    % Velocities (Linear)
    v_c_sk_st = jacobian(p_c_sk_st, q) * dq;
    v_c_th_st = jacobian(p_c_th_st, q) * dq;
    v_c_torso = jacobian(p_c_torso, q) * dq;
    v_c_th_sw = jacobian(p_c_th_sw, q) * dq;
    v_c_sk_sw = jacobian(p_c_sk_sw, q) * dq;
    v_rw      = jacobian(p_rw, q)      * dq;

    % Velocities (Angular)
    w_rw_abs = (dtheta + dqh_st + dphi_rw);

    % --- ENERGY ---
    % Kinetic
    T_trans = 0.5 * ( ...
        m_shank*(v_c_sk_st.'*v_c_sk_st) + m_thigh*(v_c_th_st.'*v_c_th_st) + ...
        m_torso*(v_c_torso.'*v_c_torso) + m_thigh*(v_c_th_sw.'*v_c_th_sw) + ...
        m_shank*(v_c_sk_sw.'*v_c_sk_sw) + m_rw*(v_rw.'*v_rw) );

    T_rot = 0.5 * ( ...
        I_shank*(dtheta+dqh_st+dqk_st)^2 + I_thigh*(dtheta+dqh_st)^2 + ...
        I_torso*(dtheta)^2 + I_thigh*(dtheta+dqh_sw)^2 + ...
        I_shank*(dtheta+dqh_sw+dqk_sw)^2 + I_rw*(w_rw_abs)^2 );

    T = T_trans + T_rot;

    % Potential
    V = g * ( m_shank*p_c_sk_st(2) + m_thigh*p_c_th_st(2) + m_torso*p_c_torso(2) + ...
              m_thigh*p_c_th_sw(2) + m_shank*p_c_sk_sw(2) + m_rw*p_rw(2) );

    % --- EULER-LAGRANGE MATRICES ---
    M = hessian(T, dq);
    G = jacobian(V, q).';
    
    % Input Matrix B (Controls: hip_sw, knee_sw, hip_st, knee_st, rw)
    % Initialize as Symbolic to satisfy matlabFunction
    B = sym(zeros(6,5)); 
    B(2,1)=1; B(3,2)=1; B(4,3)=1; B(5,4)=1; B(6,5)=1;

    % --- SAVE FILES ---
    matlabFunction(M, 'File', 'get_M', 'Vars', {q, [m_torso, m_thigh, m_shank, m_rw], [l_torso, l_thigh, l_shank], [c_torso, c_thigh, c_shank], [I_torso, I_thigh, I_shank, I_rw]});
    matlabFunction(G, 'File', 'get_G', 'Vars', {q, g, [m_torso, m_thigh, m_shank, m_rw], [l_torso, l_thigh, l_shank], [c_torso, c_thigh, c_shank]});
    
    % B is now symbolic, so this will work:
    matlabFunction(B, 'File', 'get_B', 'Vars', {});
    
    disp('Success! Created get_M.m, get_G.m, and get_B.m');
end