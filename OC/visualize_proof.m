function visualize_proof()
    % VISUALIZE_PROOF
    % Animates the "No RW" vs "With RW" case side-by-side.
    % Uses the solver to regenerate the specific trajectories for plotting.

    clc; clear; close all;
    params = rwip_params();
    
    % --- 1. RE-SOLVE BASELINE (0.3m target, 0 Nm) ---
    fprintf('Regenerating Baseline (No RW) Trajectory...\n');
    params.tau_rw_max = 0;
    % Force it to try 0.3m (known feasible limit)
    [~, X_base] = solve_specific_height(0.30, params);
    
    % --- 2. RE-SOLVE ASSISTED (0.5m target, 2 Nm) ---
    fprintf('Regenerating Assisted (With RW) Trajectory...\n');
    params.tau_rw_max = 2.0;
    % Force it to do 0.5m (impressive height)
    [~, X_assist] = solve_specific_height(0.50, params);
    
    % --- 3. ANIMATION ---
    f = figure('Color','w', 'Position', [100 100 1200 500]);
    
    N = 20; ns = 12;
    state_base   = reshape(X_base(1:N*ns), ns, N);
    state_assist = reshape(X_assist(1:N*ns), ns, N);
    
    for k = 1:N
        % Plot Baseline
        subplot(1,2,1); cla; hold on;
        draw_robot(state_base(:,k), params, 0.30, 'k', 'r');
        title('Baseline (No RW): 0.3m Obstacle');
        axis equal; axis([-0.2 1.0 -0.1 0.8]); grid on;
        
        % Plot Assisted
        subplot(1,2,2); cla; hold on;
        draw_robot(state_assist(:,k), params, 0.50, 'b', 'g');
        title('Assisted (RW): 0.5m Obstacle');
        axis equal; axis([-0.2 1.0 -0.1 0.8]); grid on;
        
        drawnow;
        pause(0.05);
    end
end

function [fval, X_opt] = solve_specific_height(h_target, params)
    % Helper to solve for a specific fixed height to get clean plots
    N = 20; n_state = 12; n_ctrl = 5;
    [lb, ub] = get_bounds(N, n_state, n_ctrl, params);
    
    % Fix height in bounds
    lb(end) = h_target; ub(end) = h_target;
    
    x0 = get_moving_guess(N, n_state, n_ctrl);
    x0(end) = h_target;
    
    options = optimoptions('fmincon', 'Display', 'none', 'Algorithm', 'sqp', 'MaxFunctionEvaluations', 20000);
    obj = @(X) 0; % No objective, just feasibility
    con = @(X) constraints(X, N, n_state, n_ctrl, params);
    
    [X_opt, fval] = fmincon(obj, x0, [], [], [], [], lb, ub, con, options);
end

% --- COPY HELPERS FROM PREVIOUS SCRIPT ---
% (Paste the constraints, dynamics_func, swing_foot_kinematics, 
%  get_bounds, get_moving_guess, get_M, get_G, get_B, rwip_params here 
%  OR ensure they are in the MATLAB path)

function draw_robot(x, p, h_obs, color_rob, color_obs)
    q = x(1:6);
    l1 = p.lengths(2); l2 = p.lengths(3);
    
    % Kinematics
    x_hip = l2*sin(q(1)+q(4)+q(5)) + l1*sin(q(1)+q(4));
    z_hip = l2*cos(q(1)+q(4)+q(5)) + l1*cos(q(1)+q(4));
    
    [x_sw, z_sw] = swing_foot_kinematics(q, p);
    
    % Draw Ground & Obstacle
    plot([-1 2], [0 0], 'k-');
    rectangle('Position', [0.4, 0, 0.2, h_obs], 'FaceColor', color_obs, 'EdgeColor', 'none', 'FaceAlpha', 0.3);
    
    % Draw Robot
    % Stance Leg
    plot([0, x_hip], [0, z_hip], [color_rob '-'], 'LineWidth', 2);
    % Swing Leg
    plot([x_hip, x_sw], [z_hip, z_sw], [color_rob '-'], 'LineWidth', 2);
    % Torso/Head
    plot(x_hip, z_hip, 'ko', 'MarkerSize', 10, 'MarkerFaceColor', 'y');
    
    % Draw Reaction Wheel (Visual indicator of torque)
    % Just a circle on the hip
    r_vis = 0.05;
    rectangle('Position', [x_hip-r_vis, z_hip-r_vis, 2*r_vis, 2*r_vis], 'Curvature', [1 1], 'EdgeColor', 'k');
end