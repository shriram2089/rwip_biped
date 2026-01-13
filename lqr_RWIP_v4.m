clear; clc;
%% 1. SYSTEM PARAMETERS (Realistic Hardware Design)
g_val = 9.81;

% Legs (Combined Left + Right)
m_legs_val = 1.6;    % 0.8kg per leg
l_leg_val  = 0.5;    % Segment length
d_leg_val  = 0.25;   % CoM of leg segment
I_leg_val  = 0.01;   % Lowered for hardware realism

% Torso (Realistic 2.5kg)
m_torso_val = 2.5;
l_torso_val = 0.25;  % Distance from Hip to Torso CoM (scaled down)
I_torso_val = 0.1;   

% Reaction Wheels (Total of 2 Wheels: 0.75kg each)
mw_total_val = 1.5;  
rw_val       = 0.10; % Slightly smaller radius for hardware
Iw_total_val = 0.5 * mw_total_val * rw_val^2; 

% Damping (Realistic joint friction)
b_vals = [0.05, 0.05, 0.01]; 

%% 2. SYMBOLIC DYNAMICS
syms q1 q2 q3 dq1 dq2 dq3 real
J1 = I_leg_val + m_legs_val*d_leg_val^2 + (m_torso_val + mw_total_val)*l_leg_val^2;
J2 = I_torso_val + m_torso_val*l_torso_val^2 + mw_total_val*l_torso_val^2;
J3 = Iw_total_val;
mu = l_leg_val * (m_torso_val*l_torso_val + mw_total_val*l_torso_val);

% Mass Matrix M
M_sym = [ ...
    J1 + J2 + J3 + 2*mu*cos(q2),   J2 + J3 + mu*cos(q2),   J3;
    J2 + J3 + mu*cos(q2),          J2 + J3,                J3;
    J3,                            J3,                     J3 ...
];

% Gravity Vector G
G1 = -g_val * ( (m_legs_val*d_leg_val + (m_torso_val+mw_total_val)*l_leg_val)*sin(q1) + (m_torso_val*l_torso_val + mw_total_val*l_torso_val)*sin(q1+q2) );
G2 = -g_val * ( (m_torso_val*l_torso_val + mw_total_val*l_torso_val)*sin(q1+q2) );
G_sym = [G1; G2; 0];

S_sym = [0,  0; 1, -1; 0,  1];

%% 3. LINEARIZATION
q_eq = {0, 0, 0};
M_eq = double(subs(M_sym, {q1, q2, q3}, q_eq));
JG_eq = double(subs(jacobian(G_sym, [q1, q2, q3]), {q1, q2, q3}, q_eq));

A = [zeros(3,3), eye(3,3); -inv(M_eq)*JG_eq, -inv(M_eq)*diag(b_vals)];
B = [zeros(3,2); inv(M_eq)*S_sym];

%% 4. LQR DESIGN (Gentler Weights for Hardware)
% Weights for [q1, q2, q3, dq1, dq2, dq3]
Q = diag([1000, 200, 0.01, 250, 50, 1]); 

% --- Increase R significantly (The "Smoothness" knob) ---
% Increasing R reduces the K values across the board.
R = diag([150, 25]);


% Q = diag([...
%     600, ...   % q1: Ankle Pitch (Moderate stiffness)
%     150, ...   % q2: Knee Pitch (Lower stiffness)
%     0.01, ...  % q3: Wheel Position (Don't care where the wheel stops)
%     2500, ...  % dq1: Ankle Vel (MASSIVE damping for the 'Awesome' feel)
%     400, ...   % dq2: Knee Vel (Moderate damping)
%     5 ...      % dq3: Wheel Vel (High enough to prevent runaway)
% ]);
% 
% % 3. Make the Knee Motor VERY expensive so the Wheel takes over.
% % R = [Knee_Motor_Cost, Wheel_Motor_Cost]
% R = diag([250, 15]);

[K, ~, ~] = lqr(A, B, Q, R);

fprintf('\n--- COPY INTO PYTHON ---\n');
fprintf('K_LQR = np.array([\n');
for i=1:2
    fprintf('    [%f, %f, %f, %f, %f, %f],\n', K(i,:));
end
fprintf('])\n');