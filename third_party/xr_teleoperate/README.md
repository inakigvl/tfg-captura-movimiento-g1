# robot_arm_ik.py modificado (xr_teleoperate)

`ik_normalizado.py` y `captura_en_vivo_udp.py` usan una versión modificada del IK
de brazos de [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate)
(Apache 2.0, © Unitree Robotics), que además de las manos sigue la posición de los codos.

Uso: copiar `robot_arm_ik.py` sobre `xr_teleoperate/teleop/robot_control/robot_arm_ik.py`
(guardar antes el original). Probado sobre el commit 7e5026e de xr_teleoperate.
Los cambios exactos están en `cambios_robot_arm_ik.patch`.
