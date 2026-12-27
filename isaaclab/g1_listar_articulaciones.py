# Estructura basada en los tutoriales de Isaac Lab v2.3.2.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. BSD-3-Clause (ver LICENSE-IsaacLab).
# Modificado para este TFG.

"""Carga el Unitree G1 (29 DOF) en Isaac Lab con la base fija y lista sus articulaciones.

Uso (desde C:\\IsaacLab, con el venv ienv activo):
    isaaclab.bat -p scripts\\g1_listar_articulaciones.py

Cierra la ventana de Isaac Sim con la X para terminar.
Basado en scripts/tutorials/01_assets/run_articulation.py (Isaac Lab v2.3.2).
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Carga el G1 y lista sus articulaciones.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Todo lo demas va despues de lanzar la app."""

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext

from isaaclab_assets.robots.unitree import G1_29DOF_CFG  # isort:skip


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, 0.0, 1.8], [0.0, 0.0, 0.9])

    # Suelo y luz
    cfg = sim_utils.GroundPlaneCfg()
    cfg.func("/World/defaultGroundPlane", cfg)
    cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    cfg.func("/World/Light", cfg)

    # G1 con base fija (como indica el docstring de G1_29DOF_CFG)
    g1_cfg = G1_29DOF_CFG.copy()
    g1_cfg.spawn.articulation_props.fix_root_link = True
    g1_cfg.prim_path = "/World/Robot"
    robot = Articulation(cfg=g1_cfg)

    sim.reset()

    print("\n[G1] Articulaciones en el orden interno de Isaac Lab:")
    for i, nombre in enumerate(robot.joint_names):
        print(f"  {i:2d}  {nombre}")
    print(f"[G1] Total: {len(robot.joint_names)} articulaciones\n", flush=True)

    # Guardar la lista en un archivo (no depende de la redireccion de consola)
    with open("g1_articulaciones.txt", "w", encoding="utf-8") as f:
        for i, nombre in enumerate(robot.joint_names):
            f.write(f"{i}\t{nombre}\n")
    print("[G1] Lista guardada en g1_articulaciones.txt", flush=True)

    print("[INFO]: Setup complete...")
    sim_dt = sim.get_physics_dt()
    while simulation_app.is_running():
        # Mantener la pose por defecto
        robot.set_joint_position_target(robot.data.default_joint_pos)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)


if __name__ == "__main__":
    main()
    simulation_app.close()
