function solve_visual_proof()
    % SOLVE_VISUAL_PROOF
    % Reverts to full Trajectory Optimization.
    % Solves for a specific high obstacle (0.45m) to demonstrate RW capability.
    % Generates the stick-figure plots you requested.

    clc; clear; close all;
    params = rwip_params();
    
    % Target Obstacle Height (High enough to fail without RW)
    h_target = 0.45; 
    
    fprintf('=== VISUAL PROOF: CROSSING %.2fm OBSTACLE ===\n', h_target);
    
    % 1. Run PASSIVE (No Torque) -> Should Fail or Look Bad
    fprintf('1. Testing Passive Robot (0 Nm)... ');
    params.tau_rw_max = 0;
    [success_pass, X_pass] = solve_trajectory(h_target, params);
    
    if success_pass
        fprintf('SUCCESS (Unexpected for high obstacle)\n');
    else
        fprintf('FAILED (Expected)\n');
    end

    % 2. Run ACTIVE (With Reaction Wheel) -> Should Succeed
    fprintf('2. Testing Active Robot (3.0 Nm)... ');
    params.tau_rw_max = 3.0;
    [success_act, X_act] = solve_trajectory(h_target, params);
    
    if success_act
        fprintf('SUCCESS\n');
    else
        fprintf('FAILED\n');
    end
    
    % 3. VISUALIZATION (The Plot You Want)
    figure('Color','w', 'Position', [100 100 1200 600]);
    
    % Plot Passive Attempt
    subplot(1,2,1); hold on; grid on;
    title('Passive (0 Nm): Limit Reached');
    draw_scenario(h_target);
    if ~isempty(X_pass)
        animate_robot(X_pass, params, 'r'); % Red robot
    else
        text(0.2, 0.4, 'Solver Failed (Infeasible)', 'Color','r', 'FontSize',14);
    end
    axis([-0.2 1.0 -0.1 0.8]); axis equal;
    
    % Plot Active Attempt
    subplot(1,2,2); hold on; grid on;
    title(sprintf('Active (3 Nm): Crossing %.2fm', h_target));
    draw_scenario(h_target);
    if ~isempty(X_act)
        animate_robot(X_act, params, 'b'); % Blue robot
    end
    axis([-0.2 1.0 -0.1 0.8]); axis equal;
end

function [success, X_opt] = solve_trajectory(h_obs, params)
    N = 20; n_state = 12; n_ctrl = 5;
    
    [lb, ub] = get_bounds(N, n_state, n_ctrl, params);
    x0 = get_crossing_guess(N, n_state, n_ctrl, h_obs);
    
    % We minimize EFFORT (Control^2) to find smooth motions
    obj = @(X) sum(X(N*n_state+1:end).^2);
    con = @(X) constraints(X, N, n_state, n_ctrl, params, h_obs);
    
    options = optimoptions('fmincon', 'Display','iter', ...
        'Algorithm','sqp', 'MaxFunctionEvaluations', 40000, ...
        'ConstraintTolerance', 1e-3);
    
    try
        [X_opt, ~, exitflag] = fmincon(obj, x0, [],[],[],[], lb, ub, con, options);
        % Check strict feasibility
        [c, ceq] = constraints(X_opt, N, n_state, n_ctrl, params, h_obs);
        success = max([c; abs(ceq)]) < 5e-3;
    catch
        success = false; X_opt = [];
    end
end

function [c, ceq] = constraints(X, N, ns, nc, params, h_obs)
    T_dur = 1.2; dt = T_dur/(N-1);
    state = reshape(X(1:N*ns), ns, N);
    ctrl = reshape(X(N*ns+1:end), nc, N);
    
    ceq = []; c = [];
    
    % 1. Dynamics
    for k=1:N-1
        [dx1] = dynamics(state(:,k), ctrl(:,k), params);
        [dx2] = dynamics(state(:,k+1), ctrl(:,k+1), params);
        ceq = [ceq; state(:,k+1) - state(:,k) - 0.5*dt*(dx1+dx2)];
    end
    
    % 2. Task (Start -> End)
    q_start = state(1:6,1); q_end = state(1:6,N);
    [x_sw_s,~] = swing_kin(q_start, params);
    [x_sw_e,~] = swing_kin(q_end, params);
    
    ceq = [ceq; x_sw_s - 0.0]; % Start at 0
    ceq = [ceq; x_sw_e - 0.8]; % End past obstacle
    
    % 3. Obstacle Avoidance
    obs_min=0.4; obs_max=0.6;
    for k=1:N
        q = state(1:6,k);
        [x_f, z_f] = swing_kin(q, params);
        
        if x_f > obs_min && x_f < obs_max
            c = [c; h_obs - z_f + 0.02]; % Clear height
        else
            c = [c; -z_f]; % Ground
        end
        
        % Balance (Pitch Limit)
        c = [c; abs(q(1)) - deg2rad(35)];
    end
end

function animate_robot(X, p, color)
    N=20; ns=12;
    state = reshape(X(1:N*ns), ns, N);
    
    % Draw "Ghost" frames to show full path at once
    for k=1:3:N
        q = state(1:6,k);
        l1=p.lengths(2); l2=p.lengths(3);
        
        % Kinematics
        x_k = l2*sin(q(1)+q(4)+q(5)); z_k = l2*cos(q(1)+q(4)+q(5));
        x_h = x_k + l1*sin(q(1)+q(4)); z_h = z_k + l1*cos(q(1)+q(4));
        [x_f, z_f] = swing_kin(q, p);
        
        % Draw Links
        plot([0, x_k, x_h], [0, z_k, z_h], [color '-o'], 'LineWidth', 1.5, 'MarkerSize',4); % Stance
        plot([x_h, x_f], [z_h, z_f], [color '-o'], 'LineWidth', 1.5, 'MarkerSize',4); % Swing
    end
    
    % Highlight Final Pose
    q = state(1:6,end);
    [x_f, z_f] = swing_kin(q, p);
    plot(x_f, z_f, [color 'x'], 'MarkerSize', 10, 'LineWidth', 3);
end

function dx = dynamics(x, u, p)
    q = x(1:6); dq = x(7:12);
    M = get_M(q, p.masses, p.lengths, p.coms, p.inertias);
    G = get_G(q, p.g, p.masses, p.lengths, p.coms);
    B = get_B();
    D = diag([0.5, 0.1, 0.1, 0.1, 0.1, 0.01]);
    ddq = M \ (B*u - G - D*dq);
    dx = [dq; ddq];
end

function [x,z] = swing_kin(q, p)
    [x,z] = swing_foot_kinematics(q, p);
end

function draw_scenario(h)
    rectangle('Position', [0.4, 0, 0.2, h], 'FaceColor', [0.8 0.2 0.2], 'FaceAlpha', 0.5);
    yline(0, 'k', 'LineWidth', 2);
end

function x0 = get_crossing_guess(N, ns, nc, h)
    q_s = zeros(6,1); 
    q_e = [0; deg2rad(45); 0; deg2rad(-30); 0; 0];
    X_s = zeros(ns, N);
    for k=1:N
        s = (k-1)/(N-1);
        X_s(1:6, k) = (1-s)*q_s + s*q_e;
        X_s(2, k) = X_s(2, k) + (h*2)*sin(s*pi); % Arc guess
    end
    x0 = [X_s(:); zeros(N*nc,1)];
end

function [lb, ub] = get_bounds(N, ns, nc, p)
    lb_q = repmat(p.q_min, N, 1); ub_q = repmat(p.q_max, N, 1);
    lb_dq = -10*ones(6*N,1); ub_dq = 10*ones(6*N,1);
    lim = [p.tau_hip_max; p.tau_knee_max; p.tau_hip_max; p.tau_knee_max; p.tau_rw_max];
    lb_u = repmat(-lim, N, 1); ub_u = repmat(lim, N, 1);
    lb = [lb_q; lb_dq; lb_u]; ub = [ub_q; ub_dq; ub_u];
end