function ddtheta = centroidal_pitch_dynamics(x_com, ddphi_rw, params)

Ic = params.I_torso ...
   + 2*(params.I_thigh + params.m_thigh*params.c_thigh^2) ...
   + 2*(params.I_shank + params.m_shank*params.c_shank^2);

Irw = params.I_rw;
m   = params.m_total;
g   = params.g;

ddtheta = (m*g*x_com - Irw*ddphi_rw) / (Ic + Irw);

end
