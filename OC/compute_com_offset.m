function xcom = compute_com_offset(theta, params)

h_com = params.l_thigh + params.l_shank + params.c_torso;
xcom = h_com * sin(theta);

end
