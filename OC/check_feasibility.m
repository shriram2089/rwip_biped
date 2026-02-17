function feasible = check_feasibility(h, params, useRW)

% Required torso lean for obstacle
theta_req = atan2(h, params.l_thigh + params.l_shank);

if ~useRW
    feasible = abs(theta_req) <= params.theta_max;
else
    % RW assists → effective pitch reduced
    theta_eff = theta_req * (params.I_torso / ...
        (params.I_torso + params.I_rw));

    feasible = abs(theta_eff) <= params.theta_max;
end

end
