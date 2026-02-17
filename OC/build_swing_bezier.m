function [P0, P1, P2, P3] = build_swing_bezier(x0, w, h, H)

alpha = 0.5;

P0 = [x0, 0];
P1 = [x0 + alpha*w,     h + H];
P2 = [x0 + (1-alpha)*w, h + H];
P3 = [x0 + w,           h];

end
