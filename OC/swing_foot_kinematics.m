function [x_sw, z_sw] = swing_foot_kinematics(q, params)
    % Computes swing foot tip position in world frame
    
    theta = q(1);
    qh_sw = q(2);
    qk_sw = q(3);
    qh_st = q(4);
    qk_st = q(5);
    
    l1 = params.lengths(2); % l_thigh
    l2 = params.lengths(3); % l_shank
    
    % Stance leg kinematics (up from foot to hip)
    th_sk_st = theta + qh_st + qk_st;
    th_th_st = theta + qh_st;
    
    x_hip = l2*sin(th_sk_st) + l1*sin(th_th_st);
    z_hip = l2*cos(th_sk_st) + l1*cos(th_th_st);
    
    % Swing leg kinematics (down from hip to foot)
    th_th_sw = theta + qh_sw;
    th_sk_sw = th_th_sw + qk_sw;
    
    x_sw = x_hip + l1*sin(th_th_sw) + l2*sin(th_sk_sw);
    z_sw = z_hip - l1*cos(th_th_sw) - l2*cos(th_sk_sw);
end