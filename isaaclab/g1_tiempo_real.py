# Estructura basada en los tutoriales de Isaac Lab v2.3.2.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers. BSD-3-Clause (ver LICENSE-IsaacLab).
# Modificado para este TFG.

"""Isaac Lab: mueve el Unitree G1 (29 DOF) en tiempo real con angulos recibidos por UDP.

Recibe paquetes JSON en 127.0.0.1:<puerto> con este formato (angulos en RADIANES):
    {"joints": {"left_shoulder_pitch_joint": 0.25, "left_elbow_joint": 0.8, ...}}
Las articulaciones se asignan POR NOMBRE. Las que no lleguen se quedan en su ultimo valor
(o en la pose por defecto al principio). Base fija; reproduccion cinematica.

Uso (desde C:\\IsaacLab, venv ienv activo):
    isaaclab.bat -p scripts\\g1_tiempo_real.py
    isaaclab.bat -p scripts\\g1_tiempo_real.py --puerto 5005

Prueba sin camara (en OTRA terminal, con cualquier Python):
    python enviar_csv_udp.py C:\\ruta\\angulos.csv

Cierra con la X de la ventana (puede tardar) o Ctrl+C en la terminal.
"""

import argparse
import json
import socket
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1 en tiempo real por UDP.")
parser.add_argument("--puerto", type=int, default=5005, help="Puerto UDP de escucha (127.0.0.1).")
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


def abrir_socket(puerto):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", puerto))
    s.setblocking(False)
    return s


def leer_ultimo_paquete(sock):
    """Vacia el buffer del socket y devuelve el ULTIMO diccionario de articulaciones recibido (o None)."""
    ultimo = None
    n = 0
    while True:
        try:
            datos, _ = sock.recvfrom(65535)
        except BlockingIOError:
            break
        except ConnectionResetError:  # Windows: aviso de ICMP, se ignora
            continue
        try:
            msg = json.loads(datos.decode("utf-8"))
            ultimo = msg["joints"]
            n += 1
        except (ValueError, KeyError, UnicodeDecodeError):
            continue  # paquete mal formado: se descarta
    return ultimo, n


def main():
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

    nombres = list(robot.joint_names)
    indice = {n: i for i, n in enumerate(nombres)}
    sim_dt = sim.get_physics_dt()

    # Limites articulares (si el atributo existe) para no enviar posiciones imposibles
    limites = getattr(robot.data, "soft_joint_pos_limits", None)
    if limites is None:
        print("[AVISO] No encuentro soft_joint_pos_limits; no se recortan los angulos.", flush=True)

    pos = robot.data.default_joint_pos.clone()
    vel = torch.zeros_like(pos)
    desconocidas = set()

    sock = abrir_socket(args_cli.puerto)
    print(f"[INFO]: Escuchando UDP en 127.0.0.1:{args_cli.puerto}. Esperando datos...", flush=True)

    t_ultimo_paquete = None
    paquetes_total = 0
    t_informe = time.perf_counter()
    paquetes_ventana = 0

    while simulation_app.is_running():
        joints, n = leer_ultimo_paquete(sock)
        if joints is not None:
            paquetes_total += n
            paquetes_ventana += n
            t_ultimo_paquete = time.perf_counter()
            for nombre, valor in joints.items():
                i = indice.get(nombre)
                if i is None:
                    if nombre not in desconocidas:
                        desconocidas.add(nombre)
                        print(f"[AVISO] Articulacion desconocida (ignorada): {nombre}", flush=True)
                    continue
                pos[:, i] = float(valor)
            if limites is not None:
                pos = torch.max(torch.min(pos, limites[..., 1]), limites[..., 0])

        robot.write_joint_state_to_sim(pos, vel)
        robot.set_joint_position_target(pos)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)

        ahora = time.perf_counter()
        if ahora - t_informe >= 2.0:
            hz = paquetes_ventana / (ahora - t_informe)
            if t_ultimo_paquete is None:
                print("[INFO]: Sin datos todavia...", flush=True)
            else:
                edad = ahora - t_ultimo_paquete
                print(f"[INFO]: {hz:.1f} paquetes/s recibidos, ultimo hace {edad:.2f} s "
                      f"(total {paquetes_total})", flush=True)
            paquetes_ventana = 0
            t_informe = ahora

    sock.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
