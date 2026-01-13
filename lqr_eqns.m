clear; clc;

%% 1. SYSTEM PARAMETERS (Must match rwip_knife_edge_fixed.xml)
g_val = 9.81;

% Lower Leg
m1_val = 1.0;
l1_val = 0.5;
d1_val = 0.235; 
I1_val = 0.02;

% Upper Leg
m2_val = 1.0;
l2_val = 0.5;
d2_val = 0.25;  
I2_val = 0.02;

% Reaction Wheel
mw_val = 3.0;
r_val  = 0.15;
Iw_val = 0.5 * mw_val * r_val^2; % 0.03375

% --- DAMPING PARAMETERS ---
% Necessary for numerical stability in LQR calculation
b_ankle = 0.05;
b_knee  = 0.05;
b_wheel = 0.01;

%% 2. SYMBOLIC DYNAMICS
syms q1 q2 q3 dq1 dq2 dq3 real

% Inertial Constants
J1 = I1_val + m1_val*d1_val^2 + (m2_val + mw_val)*l1_val^2;
J2 = I2_val + m2_val*d2_val^2 + mw_val*l2_val^2;
J3 = Iw_val;
mu = l1_val * (m2_val*d2_val + mw_val*l2_val);

c2 = cos(q2);
s1 = sin(q1);
s12 = sin(q1 + q2);

% --- Mass Matrix M ---
M_sym = [ ...
    J1 + J2 + J3 + 2*mu*c2,   J2 + J3 + mu*c2,   J3;
    J2 + J3 + mu*c2,          J2 + J3,           J3;
    J3,                       J3,                J3 ...
];

% --- Gravity Vector G ---
G1 = -g_val * ( (m1_val*d1_val + m2_val*l1_val + mw_val*l1_val)*s1 + (m2_val*d2_val + mw_val*l2_val)*s12 );
G2 = -g_val * ( (m2_val*d2_val + mw_val*l2_val)*s12 );
G3 = 0;
G_sym = [G1; G2; G3];

% --- Actuator Map S ---
S_sym = [0, 0; 1, 0; 0, 1];

% --- Damping Matrix D ---
D_val = diag([b_ankle, b_knee, b_wheel]);

%% 3. LINEARIZATION
% Equilibrium: Upright (q=0)
q_eq = {0, 0, 0};

% Numerical Matrices at Equilibrium
M_eq = double(subs(M_sym, {q1, q2, q3}, q_eq));
Jac_G = jacobian(G_sym, [q1, q2, q3]);
JG_eq = double(subs(Jac_G, {q1, q2, q3}, q_eq));

% --- Construct State-Space (dx = Ax + Bu) ---
n = 3;
A_bot_pos = -inv(M_eq) * JG_eq; % Position stiffness
A_bot_vel = -inv(M_eq) * D_val; % Velocity damping

A = [zeros(n,n), eye(n,n);
     A_bot_pos,  A_bot_vel];

% B Matrix
B_bot = inv(M_eq) * S_sym;
B = [zeros(n,2);
     B_bot];

%% 4. CHECK CONTROLLABILITY
Co = ctrb(A, B);
if rank(Co) < 6
    disp('ERROR: System is Uncontrollable!');
else
    disp('System is Controllable. Proceeding to LQR...');
end

%% 5. LQR DESIGN
% Q Matrix: [Ankle, Knee, Wheel, dAnkle, dKnee, dWheel]
% FIX: The 3rd element (Wheel Pos) is 0.1, not 0. This prevents the error.
Q = diag([600, 200, 0.1, 20, 20, 1]); 

% R Matrix: [Knee_Motor, Wheel_Motor]
% Wheel is 0.5 (Cheap enough to work, expensive enough not to clip)
R = diag([20, 0.5]);

% Solve
[K, S_sol, e] = lqr(A, B, Q, R);

%% 6. PRINT RESULTS
fprintf('\n--- COPY THIS INTO PYTHON ---\n');
fprintf('K = np.array([\n');
fprintf('    [%f, %f, %f, %f, %f, %f],  # Knee Torque\n', K(1,:));
fprintf('    [%f, %f, %f, %f, %f, %f]   # Wheel Torque\n', K(2,:));
fprintf('])\n');