%% 1. SYSTEM MATRICES (Ensure these are in your workspace)
% A = ... (from your symbolic script)
% B = ... (from your symbolic script)

%% 2. THE TARGET "AWESOME K"
K_target = [ ...
    -150.0, -60.0, -0.005, -100.0, -25.0, -0.04;  % Knee Row
     320.0,  120.0,  0.02,   280.0,  80.0,  0.25   % Wheel Row
];

%% 3. LOG-SPACE INITIAL GUESS
% We search for exponents: 10^x. 
% [q1, q2, q3, dq1, dq2, dq3, r1, r2]
% A guess of 3 means 10^3 = 1000.
x0 = [3, 2, -2, 3, 2, 0, 2, 1]; 

%% 4. OPTIMIZATION OPTIONS
% Increase MaxFunEvals and use a tighter tolerance
options = optimset('Display', 'iter', ...
                   'MaxFunEvals', 15000, ...
                   'MaxIter', 5000, ...
                   'TolFun', 1e-8, ...
                   'TolX', 1e-8);

%% 5. RUN THE OPTIMIZER
fprintf('Searching in Log-Space for Q and R weights...\n');
[x_opt, fval] = fminsearch(@(x) lqr_log_cost_func(x, A, B, K_target), x0, options);

%% 6. EXTRACT AND RECONSTRUCT RESULTS
Q_diag = 10.^x_opt(1:6);
R_diag = 10.^x_opt(7:8);

Q_final = diag(Q_diag);
R_final = diag(R_diag);

[K_final, ~, ~] = lqr(A, B, Q_final, R_final);

fprintf('\n================ RESULTS ================\n');
fprintf('--- OPTIMIZED Q DIAGONAL ---\n');
disp(Q_diag');
fprintf('--- OPTIMIZED R DIAGONAL ---\n');
disp(R_diag');
fprintf('--- RESULTING K MATRIX ---\n');
disp(K_final);
fprintf('--- TARGET K ERROR (SSE) ---\n');
disp(fval);
fprintf('=========================================\n');

%% 7. LOG-SPACE COST FUNCTION
function cost = lqr_log_cost_func(x, A, B, K_target)
    % Convert exponents back to actual weights
    % Using 10^x ensures weights are always positive
    Q = diag(10.^x(1:6));
    R = diag(10.^x(7:8));
    
    try
        [K_test, ~, ~] = lqr(A, B, Q, R);
        
        % Calculate error
        error_matrix = (K_test - K_target);
        
        % WEIGHTING: Prioritize matching the Damping (Columns 4, 5, 6)
        % This forces MATLAB to focus on the 'Awesome' feel
        error_matrix(:, 4:6) = error_matrix(:, 4:6) * 5; 
        
        % Sum of squared errors
        cost = sum(sum(error_matrix.^2));
    catch
        % Penalty for unstable LQR solutions
        cost = 1e20;
    end
end