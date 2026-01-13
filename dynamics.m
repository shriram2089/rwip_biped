clear; clc;

%% 1. DEFINE SYMBOLIC VARIABLES
syms q1 q2 q3 dq1 dq2 dq3 real
syms m1 m2 mw real  % Masses: Lower, Upper, Wheel
syms l1 l2 real     % Lengths
syms d1 d2 real     % Distances to COM
syms I1 I2 Iw real  % Moments of Inertia
syms g real         % Gravity

%% 2. DEFINE INERTIAL GROUPS (Simplified Constants)
% These group the physical parameters to make the matrix cleaner
% J1: Effective inertia of Link 1 rotating at pivot (carrying Link 2 + Wheel)
J1 = I1 + m1*d1^2 + (m2 + mw)*l1^2;

% J2: Effective inertia of Link 2 rotating at knee (carrying Wheel)
J2 = I2 + m2*d2^2 + mw*l2^2;

% J3: Inertia of Wheel
J3 = Iw;

% mu: Coupling inertia (leverage of upper body on lower body)
mu = l1 * (m2*d2 + mw*l2);

% Trigonometric shortcuts
c2 = cos(q2);
s2 = sin(q2);
s1 = sin(q1);
s12 = sin(q1 + q2);

%% 3. CONSTRUCT MATRICES
% --- Mass Matrix M(q) ---
M = [ ...
    J1 + J2 + J3 + 2*mu*c2,   J2 + J3 + mu*c2,   J3;
    J2 + J3 + mu*c2,          J2 + J3,           J3;
    J3,                       J3,                J3 ...
    ];

% --- Coriolis Matrix C(q, dq) ---
% Note: Typically C*dq gives the vector of Coriolis forces.
% This is the matrix form.
C = [ ...
    -mu*s2*dq2,   -mu*s2*(dq1 + dq2),   0;
     mu*s2*dq1,    0,                   0;
     0,            0,                   0 ...
    ];

% --- Gravity Vector G(q) ---
% Potential Energy derivative
G1_term = -g * ( (m1*d1 + m2*l1 + mw*l1)*s1 + (m2*d2 + mw*l2)*s12 );
G2_term = -g * ( (m2*d2 + mw*l2)*s12 );
G3_term = 0;

G = [G1_term; G2_term; G3_term];

%% 4. NUMERICAL SUBSTITUTION (Your Robot Parameters)
% Based on 'rwip_knife_edge_fixed.xml'

% Constants
val_g = 9.81;

% Lower Leg (Box + Shaft)
val_m1 = 1.0;
val_l1 = 0.5;
% Approx COM for lower leg (weighted avg of box at 0 and shaft)
val_d1 = 0.235; 
% Approx Inertia (1/12 mL^2 + parallel axis) - Simplified estimate
val_I1 = 0.02; 

% Upper Leg (Capsule)
val_m2 = 1.0;
val_l2 = 0.5;
val_d2 = 0.25; % Midpoint
val_I2 = 0.02;

% Wheel
val_mw = 3.0;
val_r = 0.15;
val_Iw = 0.5 * val_mw * val_r^2; % 0.03375

% Create a list of substitutions
params = {m1, m2, mw, l1, l2, d1, d2, I1, I2, Iw, g};
values = {val_m1, val_m2, val_mw, val_l1, val_l2, val_d1, val_d2, val_I1, val_I2, val_Iw, val_g};

%% 5. EVALUATE AT UPRIGHT EQUILIBRIUM
% q = [0, 0, 0], dq = [0, 0, 0]
q_upright = [0, 0, 0];
dq_upright = [0, 0, 0];

% Substitute parameters first
M_num = subs(M, params, values);
G_num = subs(G, params, values);

% Substitute state (q=0)
M_final = double(subs(M_num, {q1, q2, q3}, q_upright));
G_final = double(subs(G_num, {q1, q2, q3}, q_upright));

%% 6. PRINT RESULTS
fprintf('--------------------------------------------------\n');
fprintf('  DYNAMICS FOR KNIFE-EDGE RWIP\n');
fprintf('--------------------------------------------------\n');
fprintf('Mass Matrix M (at Upright Equilibrium):\n');
disp(M_final);

fprintf('Gravity Vector G (at Upright Equilibrium):\n');
% Should be zero because sin(0)=0
disp(G_final); 

fprintf('--------------------------------------------------\n');
fprintf('  TEST CASE: TILTED STATE\n');
fprintf('  q_ankle = 0.1 rad (~5.7 deg)\n');
fprintf('--------------------------------------------------\n');

% Substitute q = [0.1, 0, 0]
M_tilt = double(subs(M_num, {q1, q2, q3}, [0.1, 0, 0]));
G_tilt = double(subs(G_num, {q1, q2, q3}, [0.1, 0, 0]));

fprintf('Gravity Vector G (Tilted):\n');
fprintf('Note: Negative means gravity is pulling q1 (Ankle) "down" (further negative)\n');
disp(G_tilt);

fprintf('Mass Matrix M (Tilted):\n');
disp(M_tilt);