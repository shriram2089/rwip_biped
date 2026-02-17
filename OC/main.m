clear; clc; close all;

params = rwip_params();

%% Experiment setup
h_grid = linspace(0.01, 0.35, 150);   % obstacle heights
w_obs  = 0.12;                        % obstacle width
Hclr   = 0.03;                        % foot clearance
x0     = 0.08;                        % takeoff distance

Tsw = 0.5;
Nt  = 50;
t   = linspace(0,Tsw,Nt);

feasible_noRW = false(size(h_grid));
feasible_RW   = false(size(h_grid));

theta_req_store = zeros(size(h_grid));

%% MAIN LOOP
for k = 1:length(h_grid)

    h = h_grid(k);

    % Build swing foot trajectory
    [P0,P1,P2,P3] = build_swing_bezier(x0, w_obs, h, Hclr);

    theta_req_max = 0;

    % Sweep swing
    for i = 1:Nt
        s = t(i)/Tsw;

        [x_sw, ~] = bezier_swing_foot(s, P0, P1, P2, P3);

        % Required torso lean to reach foot forward
        theta_req = atan2(x_sw, ...
            params.l_thigh + params.l_shank + params.c_torso);

        theta_req_max = max(theta_req_max, abs(theta_req));
    end

    theta_req_store(k) = theta_req_max;

    % ============================
    % NO REACTION WHEEL
    % ============================
    feasible_noRW(k) = theta_req_max <= params.theta_max;

    % ============================
    % WITH REACTION WHEEL (TORQUE LIMITED)
    % ============================
    h_com = params.l_thigh + params.l_shank + params.c_torso;
    x_com = h_com * sin(theta_req_max);

    tau_grav = params.m_total * params.g * x_com;

    % RW can cancel only bounded torque
    tau_net = max(tau_grav - params.tau_rw_max, 0);

    theta_eff = tau_net / (params.m_total * params.g * h_com);

    feasible_RW(k) = theta_eff <= params.theta_max;
end

%% Extract max feasible obstacle
h_noRW = max(h_grid(feasible_noRW));
h_RW   = max(h_grid(feasible_RW));

fprintf('\n===== RESULTS =====\n');
fprintf('Max obstacle WITHOUT RW : %.3f m\n', h_noRW);
fprintf('Max obstacle WITH RW    : %.3f m\n', h_RW);
fprintf('Improvement Δh          : %.3f m\n', h_RW - h_noRW);

%% ========== PLOTS ==========
figure; hold on; grid on;
plot(h_grid, feasible_noRW, 'r', 'LineWidth',2);
plot(h_grid, feasible_RW,   'b', 'LineWidth',2);
xlabel('Obstacle height h (m)');
ylabel('Feasible');
legend('No Reaction Wheel','With Reaction Wheel','Location','SouthEast');
title('Reaction Wheel Strictly Enlarges Feasible Obstacle Set');

figure; hold on; grid on;
plot(h_grid, theta_req_store, 'k','LineWidth',2);
yline(params.theta_max,'r--','Pitch limit');
xlabel('Obstacle height (m)');
ylabel('Required torso pitch (rad)');
title('Pitch constraint activation');
