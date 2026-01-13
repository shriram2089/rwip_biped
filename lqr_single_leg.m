clear; clc; close all;

%% 1. SYSTEM PARAMETERS (Matching your 'rwip.xml')
g = 9.81;

% --- Lower Leg ---
m1 = 0.5;   % Mass (kg)
l1 = 0.5;   % Length (m)
d1 = 0.25;  % Distance to COM (m)
I1 = 0.01;  % Inertia Y-axis (kg*m^2)

% --- Upper Leg ---
m2 = 0.5;   
l2 = 0.5;
d2 = 0.25;
I2 = 0.01;

% --- Reaction Wheel ---
mw = 4.0;
r_w = 0.15;       % Approx radius from STL scale
Iw = 0.08;        % Inertia from XML (diaginertia Y)

% --- Damping (Estimated for Stability) ---
b_ankle = 0.05;
b_knee  = 0.5;
b_wheel = 0.01;

%% 2. SYMBOLIC DYNAMICS
disp('Deriving Dynamics...');
syms q1 q2 q3 dq1 dq2 dq3 ddq1 ddq2 ddq3 u_knee u_wheel real

% q1 = Ankle Angle (Absolute, 0 = Vertical)
% q2 = Knee Angle (Relative to Lower Leg, 0 = Straight)
% q3 = Wheel Angle (Relative to Upper Leg)

% --- Kinematics (Positions) ---
% Unit vectors
e1 = [sin(q1); cos(q1); 0]; 
e2 = [sin(q1+q2); cos(q1+q2); 0];

% Positions
p1 = d1 * e1;               % COM Lower Leg
pK = l1 * e1;               % Knee Joint
p2 = pK + d2 * e2;          % COM Upper Leg
pW = pK + l2 * e2;          % Wheel Center

% Velocities (v = dp/dt)
v1 = jacobian(p1, q1)*dq1;
v2 = jacobian(p2, [q1, q2])*[dq1; dq2];
vW = jacobian(pW, [q1, q2])*[dq1; dq2];

% Angular Velocities
w1 = dq1;
w2 = dq1 + dq2;
w3 = dq1 + dq2 + dq3;

% --- Energies ---
% Kinetic Energy (T)
T1 = 0.5*m1*(v1.'*v1) + 0.5*I1*w1^2;
T2 = 0.5*m2*(v2.'*v2) + 0.5*I2*w2^2;
TW = 0.5*mw*(vW.'*vW) + 0.5*Iw*w3^2;
T = simplify(T1 + T2 + TW);

% Potential Energy (V) - Y is up
V1 = m1*g*p1(2);
V2 = m2*g*p2(2);
VW = mw*g*pW(2);
V = simplify(V1 + V2 + VW);

% Lagrangian
L = T - V;

% --- Equations of Motion (Euler-Lagrange) ---
q = [q1; q2; q3];
dq = [dq1; dq2; dq3];
ddq = [ddq1; ddq2; ddq3];

% Generalized Forces
% Knee torque acts between q1 and q2. Wheel torque acts between q2 and q3.
% tau vector corresponding to [q1, q2, q3]
F = [0; u_knee; u_wheel]; 

% Dissipation (Damping)
D = diag([b_ankle, b_knee, b_wheel]);
F_diss = -D * dq;

% Derive EOM: M(q)ddq + C(q,dq) + G(q) = F + F_diss
% We only need Linearized M and G for A/B matrices at equilibrium.
% Using gradient/hessian shortcut for linearization.

%% 3. LINEARIZATION
disp('Linearizing...');

% Equilibrium Point (Upright, Stationary)
q_eq = [0; 0; 0];
dq_eq = [0; 0; 0];
u_eq = [0; 0];

% --- Mass Matrix M(q) ---
% Extract coeffs of ddq from EOM (or derived manually)
% A cleaner way in code: Jacobian of dL/d(dq) wrt dq
dL_ddq = jacobian(L, dq);
M_sym = jacobian(dL_ddq, dq);
M_val = double(subs(M_sym, [q; dq], [q_eq; dq_eq]));

% --- Gravity Matrix G_jac ---
% dV/dq is gravity vector. Jacobian of that is Stiffness matrix K.
dV_dq = jacobian(V, q).';
K_sym = jacobian(dV_dq, q);
K_val = double(subs(K_sym, [q; dq], [q_eq; dq_eq]));

% --- Input Matrix S ---
% Maps [u_knee; u_wheel] to [q1; q2; q3]
S_val = [0, 0; 
         1, 0; 
         0, 1];

% --- State Space Construction ---
% x = [q; dq]
% dx = A x + B u
% A = [0, I; -M^-1 * K, -M^-1 * D]
% B = [0; M^-1 * S]

M_inv = inv(M_val);

A_bot_pos = -M_inv * K_val;   % Stiffness part
A_bot_vel = -M_inv * D;       % Damping part

A = [zeros(3,3), eye(3,3);
     A_bot_pos,  A_bot_vel];

B = [zeros(3,2);
     M_inv * S_val];

%% 4. LQR DESIGN
disp('Calculating LQR...');

% --- TUNING WEIGHTS ---
% Q: State Costs [Ang1, Ang2, Ang3, Vel1, Vel2, Vel3]
% 1. High Cost on Ankle (q1) -> Keep upright!
% 2. High Cost on Knee (q2)  -> Keep straight!
% 3. Low Cost on Wheel (q3)  -> Don't care about position
Q_diag = [1000, 1000, 0.01,  100, 100, 1.0];
Q = diag(Q_diag);

% R: Input Costs [Knee_Torque, Wheel_Torque]
% 1. Knee: Expensive (20) -> Stiff logic, don't jitter
% 2. Wheel: Cheap (0.5)   -> Use maximum power to balance
R = diag([100, 10]);

% Calculate Gain
[K, S_sol, P] = lqr(A, B, Q, R);

%% 5. OUTPUT
disp('--------------------------------------------------');
disp('COPY THIS MATRIX INTO PYTHON:');
disp('--------------------------------------------------');
fprintf('K_LQR = np.array([\n');
fprintf('    [%f, %f, %f, %f, %f, %f],  # Knee Torque\n', K(1,:));
fprintf('    [%f, %f, %f, %f, %f, %f]   # Wheel Torque\n', K(2,:));
fprintf('])\n');
disp('--------------------------------------------------');
disp('Eigenvalues of Closed Loop System (should be all negative real part):');
disp(eig(A - B*K));