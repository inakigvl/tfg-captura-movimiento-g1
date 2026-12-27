# Estructura basada en los tutoriales de Isaac Lab v2.3.2.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. BSD-3-Clause (ver LICENSE-IsaacLab).
# Modificado para este TFG.

"""Reproduce en Isaac Lab un CSV de angulos articulares del Unitree G1 (29 DOF).

Formato esperado del CSV (el que guarda captura_en_vivo_udp.py --guardar):
    stamp_sec, stamp_nanosec, <nombre_articulacion>_joint, ...   (angulos en RADIANES)

Las columnas se asignan a las articulaciones POR NOMBRE (el orden interno de Isaac Lab
es distinto). Los dedos (no incluidos en el CSV) se quedan en su pose por defecto.
Base del robot fija. La reproduccion es cinematica: en cada paso se escribe el estado
articular, sin dinamica, para comparar la pose con la de Unity.

Uso (desde C:\\IsaacLab, venv ienv activo):
    isaaclab.bat -p scripts\\g1_reproducir_csv.py --csv C:\\ruta\\angulos.csv
    isaaclab.bat -p scripts\\g1_reproducir_csv.py --csv C:\\ruta\\angulos.csv --loop

Al terminar la reproduccion (sin --loop) el programa se cierra solo.
"""

import argparse
import csv

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Reproduce un CSV de angulos en el G1.")
parser.add_argument("--csv", type=str, required=True, help="Ruta al CSV de angulos (radianes).")
parser.add_argument("--loop", action="store_true", help="Repetir la reproduccion en bucle.")
parser.add_argument("--speed", type=float, default=1.0, help="Velocidad de reproduccion (1.0 = tiempo real de la simulacion).")
parser.add_argument("--espera", type=float, default=0.0, help="Segundos con la pose inicial quieta antes de empezar (para arrancar el grabador).")
parser.add_argument("--final", type=float, default=0.0, help="Segundos con la ultima pose quieta antes de cerrar.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Todo lo demas va despues de lanzar la app."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext

from isaaclab_assets.robots.unitree import G1_29DOF_CFG  # isort:skip


def cargar_csv(ruta):
    """Devuelve (t [s desde el inicio], nombres_articulaciones, angulos [N, J] en rad)."""
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        lector = csv.reader(f)
        cabecera = next(lector)
        filas = [fila for fila in lector if fila]
    datos = np.array(filas, dtype=np.float64)
    i_sec = cabecera.index("stamp_sec")
    i_nsec = cabecera.index("stamp_nanosec")
    t = datos[:, i_sec] + datos[:, i_nsec] * 1e-9
    t = t - t[0]
    cols = [i for i, c in enumerate(cabecera) if c not in ("stamp_sec", "stamp_nanosec")]
    nombres = [cabecera[i] for i in cols]
    return t, nombres, datos[:, cols]


def main():
    t_csv, nombres_csv, ang_csv = cargar_csv(args_cli.csv)
    print(f"[CSV] {len(t_csv)} filas, {t_csv[-1]:.2f} s, {len(nombres_csv)} articulaciones", flush=True)

    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, 0.0, 1.8], [0.0, 0.0, 0.9])

    cfg = sim_utils.GroundPlaneCfg()
    cfg.func("/World/defaultGroundPlane", cfg)
    cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    cfg.func("/World/Light", cfg)

    g1_cfg = G1_29DOF_CFG.copy()
    g1_cfg.spawn.articulation_props.fix_root_link = True
    g1_cfg.prim_path = "/World/Robot"
    robot = Articulation(cfg=g1_cfg)

    sim.reset()

    # Emparejar columnas del CSV con articulaciones de Isaac Lab POR NOMBRE
    faltan = [n for n in nombres_csv if n not in robot.joint_names]
    if faltan:
        raise RuntimeError(f"Estas columnas del CSV no existen en el robot: {faltan}")
    ids = [robot.joint_names.index(n) for n in nombres_csv]
    print(f"[G1] {len(ids)} articulaciones del CSV asignadas por nombre "
          f"(de {len(robot.joint_names)} del robot)", flush=True)

    sim_dt = sim.get_physics_dt()
    duracion = float(t_csv[-1])
    print(f"[INFO]: Reproduciendo (dt de fisica = {sim_dt:.4f} s)...", flush=True)

    # t_sim negativo = fase de espera con la pose del primer fotograma (np.interp fija los extremos)
    t_sim = -args_cli.espera
    while simulation_app.is_running():
        # Angulos del CSV interpolados linealmente en el instante actual
        t_q = min(t_sim, duracion)
        fila = np.array([np.interp(t_q, t_csv, ang_csv[:, j]) for j in range(ang_csv.shape[1])])

        pos = robot.data.default_joint_pos.clone()
        pos[:, ids] = torch.tensor(fila, dtype=pos.dtype, device=pos.device)
        vel = torch.zeros_like(pos)
        robot.write_joint_state_to_sim(pos, vel)
        robot.set_joint_position_target(pos)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)

        t_sim += sim_dt * args_cli.speed
        if t_sim > duracion + args_cli.final:
            if args_cli.loop:
                t_sim = 0.0
            else:
                print("[INFO]: Reproduccion terminada.", flush=True)
                break


if __name__ == "__main__":
    main()
    simulation_app.close()
