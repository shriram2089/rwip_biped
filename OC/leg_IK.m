function [qh, qk] = leg_IK(x, z, params)

l1 = params.l_thigh;
l2 = params.l_shank;

D = (x^2 + z^2 - l1^2 - l2^2)/(2*l1*l2);
D = max(min(D,1),-1);

qk = atan2(-sqrt(1-D^2), D);

qh = atan2(x, z) ...
   - atan2(l2*sin(qk), l1 + l2*cos(qk));

end
