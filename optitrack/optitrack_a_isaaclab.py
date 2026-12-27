"""
OptiTrack (MOCAP4ROS2, tópico /rigid_bodies) -> IK por orientaciones -> UDP -> g1_tiempo_real.py

Cada sólido rígido de Motive se asocia por su NOMBRE a un segmento del cuerpo y se usa
como si fuera una IMU (orientación del segmento). Envía los mismos paquetes que
captura_en_vivo_udp.py e imus_a_isaaclab.py:
    {"joints": {"<nombre>_joint": <radianes>, ...}}

Calibración: postura neutra (brazos relajados abajo, codos estirados) y ENTER en esta terminal.

Uso (terminal con ROS 2 Humble cargado, SIN conda activo):
    sudo apt install ros-humble-pinocchio          # una sola vez
    python3 optitrack_a_isaaclab.py --urdf RUTA/g1_body29_hand14.urdf --mapa body1:brazo_izq
    python3 optitrack_a_isaaclab.py --urdf ... --mapa pelvis_rb:pelvis,brazo_rb:brazo_izq,antebrazo_rb:antebrazo_izq

Necesita en la misma carpeta: ik_orientacion_imus.py
"""

import argparse
import json
import socket
import sys
import threading
import time

import numpy as np
import pinocchio as pin
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from mocap4r2_interfaces.msg import RigidBodies

from ik_orientacion_imus import IKOrientacion

SEGMENTO_A_ESLABON = {
    "pelvis": "pelvis",
    "pecho": "torso_link",
    "brazo_izq": "left_shoulder_yaw_link",
    "antebrazo_izq": "left_wrist_roll_link",
    "brazo_der": "right_shoulder_yaw_link",
    "antebrazo_der": "right_wrist_roll_link",
    "muslo_izq": "left_hip_yaw_link",
    "espinilla_izq": "left_knee_link",
    "muslo_der": "right_hip_yaw_link",
    "espinilla_der": "right_knee_link",
}


class OptitrackAIsaac(Node):
    def __init__(self, args):
        super().__init__("optitrack_a_isaaclab")

        # --- nombre del sólido en Motive -> segmento ---
        self.mapa = {}
        for par in args.mapa.split(","):
            nombre, seg = (p.strip() for p in par.split(":"))
            if seg not in SEGMENTO_A_ESLABON:
                sys.exit(f"Segmento desconocido '{seg}'. Opciones: {', '.join(SEGMENTO_A_ESLABON)}")
            self.mapa[nombre] = seg
        self.cuerpo_pelvis = next((n for n, s in self.mapa.items() if s == "pelvis"), None)
        self.seg_ids = {n: k + 1 for k, n in enumerate(n for n, s in self.mapa.items() if s != "pelvis")}
        segmentos_ik = {0: "pelvis", **{self.seg_ids[n]: SEGMENTO_A_ESLABON[self.mapa[n]] for n in self.seg_ids}}

        self.ik = IKOrientacion(args.urdf, segmentos_ik)
        model = self.ik.model
        self.idx_q = {model.names[j]: model.joints[j].idx_q for j in range(1, model.njoints)}
        self.articulaciones = [model.names[j] for j in range(1, model.njoints) if "hand" not in model.names[j]]

        if "pecho" not in self.mapa.values():
            for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
                if n in self.idx_q:
                    self.ik.q_min[self.idx_q[n]] = self.ik.q_max[self.idx_q[n]] = 0.0
            self.get_logger().info("Sin sólido de pecho: cintura bloqueada en 0.")
        if self.cuerpo_pelvis is None:
            self.get_logger().info("Sin sólido de pelvis: se supone el cuerpo quieto (pelvis fija).")

        self.ultimos = {}               # nombre -> R mundo-sólido (solo si tracking_valid)
        self.perdidos = {}              # nombre -> frames sin seguimiento
        self.calibrado = False
        self.pedir_calibracion = threading.Event()
        self.avisado = False

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.destino = (args.ip, args.puerto_udp)
        self.enviados, self.t_info, self.ms_ik = 0, time.time(), []

        self.create_subscription(RigidBodies, args.topico, self.al_recibir, qos_profile_sensor_data)
        self.create_timer(1.0 / args.hz, self.paso)

        threading.Thread(target=self.escuchar_teclado, daemon=True).start()
        self.get_logger().info(f"Asignación: {self.mapa}. Destino UDP {self.destino}.")
        self.get_logger().info("Postura neutra (brazos abajo, codos estirados) y ENTER para calibrar.")

    def escuchar_teclado(self):
        for _ in sys.stdin:
            self.pedir_calibracion.set()

    def al_recibir(self, msg):
        for rb in msg.rigid_bodies:
            if rb.name not in self.mapa:
                continue
            if not rb.tracking_valid:
                self.perdidos[rb.name] = self.perdidos.get(rb.name, 0) + 1
                continue                       # se mantiene la última orientación válida
            o = rb.pose.orientation             # ROS: (x, y, z, w)
            q = pin.Quaternion(o.w, o.x, o.y, o.z)   # pinocchio: (w, x, y, z)
            q.normalize()
            self.ultimos[rb.name] = q.toRotationMatrix()

    def lecturas(self):
        lect = {0: self.ultimos[self.cuerpo_pelvis] if self.cuerpo_pelvis else np.eye(3)}
        lect.update({self.seg_ids[n]: self.ultimos[n] for n in self.seg_ids})
        return lect

    def paso(self):
        faltan = [n for n in self.mapa if n not in self.ultimos]

        if self.pedir_calibracion.is_set():
            if faltan:
                if not self.avisado:
                    self.get_logger().warn(f"Calibración pendiente: faltan los sólidos {faltan}")
                    self.avisado = True
            else:
                self.pedir_calibracion.clear()
                self.avisado = False
                self.ik.calibrar(self.lecturas())
                self.ik.q = self.ik.q_neutra.copy()
                self.calibrado = True
                self.get_logger().info("Calibrado. Enviando ángulos.")

        if not self.calibrado or faltan:
            return

        t0 = time.perf_counter()
        q, _ = self.ik.resolver(self.lecturas())
        self.ms_ik.append((time.perf_counter() - t0) * 1000)
        joints = {n: float(q[self.idx_q[n]]) for n in self.articulaciones}
        self.sock.sendto(json.dumps({"joints": joints}).encode("utf-8"), self.destino)
        self.enviados += 1

        ahora = time.time()
        if ahora - self.t_info >= 2.0:
            moviendo = " ".join(f"{n}={np.degrees(q[self.idx_q[n]]):.1f}"
                                for n in self.articulaciones if abs(q[self.idx_q[n]]) > np.radians(2))
            perd = f" | sin seguimiento: {self.perdidos}" if self.perdidos else ""
            self.get_logger().info(f"{self.enviados / (ahora - self.t_info):.0f} envíos/s | "
                                   f"IK {np.median(self.ms_ik):.2f} ms | {moviendo[:200]}{perd}")
            self.enviados, self.t_info, self.ms_ik, self.perdidos = 0, ahora, [], {}


def main():
    ap = argparse.ArgumentParser(description="OptiTrack (MOCAP4ROS2) -> IK -> UDP (Isaac Lab)")
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--mapa", default="body1:brazo_izq",
                    help="nombre_en_Motive:segmento, separados por comas. Segmentos: " + ", ".join(SEGMENTO_A_ESLABON))
    ap.add_argument("--topico", default="/rigid_bodies")
    ap.add_argument("--ip", default="127.0.0.1")
    ap.add_argument("--puerto-udp", type=int, default=5005)
    ap.add_argument("--hz", type=float, default=100.0)
    args = ap.parse_args()

    rclpy.init()
    nodo = OptitrackAIsaac(args)
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
