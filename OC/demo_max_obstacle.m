clear; clc;
params = rwip_params();

h_vals = linspace(0.01, 0.30, 100);

h_noRW = 0;
h_RW   = 0;

for h = h_vals
    if check_feasibility(h, params, false)
        h_noRW = h;
    end
    if check_feasibility(h, params, true)
        h_RW = h;
    end
end

fprintf('Max obstacle WITHOUT RW: %.3f m\n', h_noRW);
fprintf('Max obstacle WITH RW:    %.3f m\n', h_RW);
fprintf('Improvement Δh:          %.3f m\n', h_RW - h_noRW);

figure; hold on; grid on;
plot(h_vals, h_vals <= h_noRW, 'r', 'LineWidth',2);
plot(h_vals, h_vals <= h_RW,   'b', 'LineWidth',2);
legend('No RW','With RW');
xlabel('Obstacle height (m)');
ylabel('Feasible');
title('Reaction Wheel Enlarges Feasible Obstacle Set');
