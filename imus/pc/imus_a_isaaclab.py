"""
IMUs (central ESP-NOW por USB) -> IK por orientaciones -> UDP -> g1_tiempo_real.py (Isaac Lab).

Envia los mismos paquetes que captura_en_vivo_udp.py:
    {"joints": {"<nombre>_joint": <radianes>, ...}}
asi que g1_tiempo_real.py los recibe sin cambios.

Calibracion: ponte de pie con los brazos relajados hacia abajo y los codos estirados
(la postura 0 del G1) y pulsa ENTER en esta terminal. Puedes recalibrar cuando quieras.
Hasta la primera calibracion no se envia nada.

Uso (entorno con pinocchio, p. ej. g1ik, en la carpeta de este script):
    python imus_a_isaaclab.py --urdf C:\\...\\g1_body29_hand14.urdf --puerto COM11 --mapa 0:brazo_izq
    python imus_a_isaaclab.py --urdf ... --mapa 0:brazo_izq,1:antebrazo_izq
    python imus_a_isaaclab.py --urdf ... --simular 2 --mapa 0:brazo_izq,1:antebrazo_izq   (sin hardware)

Si no hay ningun nodo asignado a 'pelvis', se supone que el cuerpo no se mueve (pelvis fija):
sirve para pruebas en una silla o de pie quieto, pero inclinarse se confundiria con mover los brazos.

Necesita en la misma carpeta: receptor_imus.py e ik_orientacion_imus.py.
"""

import argparse
import json
import socket
import sys
import threading
import time

import numpy as np
import pinocchio as pin

from receptor_imus import fuente_serie, fuente_simulada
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


def quat_a_matriz(w, x, y, z):
    q = pin.Quaternion(w, x, y, z)
    q.normalize()
    return q.toRotationMatrix()


def main():
    ap = argparse.ArgumentParser(description="IMUs -> IK por orientaciones -> UDP (Isaac Lab)")
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--puerto", default="COM11")
    ap.add_argument("--baudios", type=int, default=921600)
    ap.add_argument("--simular", type=int, default=0, help="Nodos falsos (0 = usar la central real)")
    ap.add_argument("--mapa", default="0:brazo_izq",
                    help="id_nodo:segmento separados por comas. Segmentos: " + ", ".join(SEGMENTO_A_ESLABON))
    ap.add_argument("--ip", default="127.0.0.1")
    ap.add_argument("--puerto-udp", type=int, default=5005)
    ap.add_argument("--hz", type=float, default=100.0, help="Frecuencia maxima de calculo y envio")
    args = ap.parse_args()

    # --- Asignacion nodo -> segmento ---
    mapa = {}
    for par in args.mapa.split(","):
        nodo, seg = par.split(":")
        seg = seg.strip()
        if seg not in SEGMENTO_A_ESLABON:
            sys.exit(f"Segmento desconocido '{seg}'. Opciones: {', '.join(SEGMENTO_A_ESLABON)}")
        mapa[int(nodo)] = seg
    nodo_pelvis = next((n for n, s in mapa.items() if s == "pelvis"), None)
    # El IK numera los segmentos con enteros; 0 queda reservado para la pelvis
    seg_ids = {n: k + 1 for k, n in enumerate(n for n, s in mapa.items() if s != "pelvis")}
    segmentos_ik = {0: "pelvis", **{seg_ids[n]: SEGMENTO_A_ESLABON[mapa[n]] for n in seg_ids}}

    ik = IKOrientacion(args.urdf, segmentos_ik)
    model = ik.model
    articulaciones = [model.names[j] for j in range(1, model.njoints) if "hand" not in model.names[j]]
    idx_q = {model.names[j]: model.joints[j].idx_q for j in range(1, model.njoints)}

    # Sin IMU de pecho, la cintura no es observable: se bloquea en 0 para que el IK
    # no reparta la orientacion de los brazos entre hombro y cintura.
    if "pecho" not in mapa.values():
        for nombre in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
            if nombre in idx_q:
                ik.q_min[idx_q[nombre]] = ik.q_max[idx_q[nombre]] = 0.0
        print("[imus] Sin nodo de pecho: cintura bloqueada en 0.")

    print(f"[imus] Asignacion: {', '.join(f'nodo {n} -> {s}' for n, s in mapa.items())}")
    if nodo_pelvis is None:
        print("[imus] Sin nodo de pelvis: se supone el cuerpo quieto (pelvis fija).")
    print("[imus] Ponte en postura neutra (brazos abajo, codos estirados) y pulsa ENTER para calibrar.")

    # --- ENTER en la terminal = calibrar ---
    pedir_calibracion = threading.Event()
    def escuchar_teclado():
        for _ in sys.stdin:
            pedir_calibracion.set()
    threading.Thread(target=escuchar_teclado, daemon=True).start()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    destino = (args.ip, args.puerto_udp)
    fuente = fuente_simulada(args.simular) if args.simular > 0 else fuente_serie(args.puerto, args.baudios)

    ultimos = {}            # id de nodo -> R mundo-sensor
    calibrado = False
    avisado = False
    t_ultimo_calculo = 0.0
    periodo = 1.0 / args.hz
    enviados, t_info, ms_ik = 0, time.time(), []

    try:
        for linea in fuente:
            partes = linea.split(",") if linea else []
            if len(partes) == 11:
                try:
                    nodo = int(partes[0])
                    if nodo in mapa:
                        ultimos[nodo] = quat_a_matriz(*(float(v) for v in partes[4:8]))
                except ValueError:
                    pass

            ahora = time.time()
            faltan = [n for n in mapa if n not in ultimos]

            if pedir_calibracion.is_set():
                if faltan:
                    if not avisado:
                        print(f"[imus] Calibracion pendiente: esperando datos de los nodos {faltan}...")
                        avisado = True
                else:
                    pedir_calibracion.clear()
                    avisado = False
                    lect = {0: ultimos[nodo_pelvis] if nodo_pelvis is not None else np.eye(3)}
                    lect.update({seg_ids[n]: ultimos[n] for n in seg_ids})
                    ik.calibrar(lect)
                    ik.q = ik.q_neutra.copy()
                    calibrado = True
                    print("[imus] Calibrado. Enviando angulos a Isaac Lab.")

            if not calibrado or faltan or ahora - t_ultimo_calculo < 0.9 * periodo:
                continue
            t_ultimo_calculo = ahora

            lect = {0: ultimos[nodo_pelvis] if nodo_pelvis is not None else np.eye(3)}
            lect.update({seg_ids[n]: ultimos[n] for n in seg_ids})
            t0 = time.perf_counter()
            q, _ = ik.resolver(lect)
            ms_ik.append((time.perf_counter() - t0) * 1000)

            joints = {nombre: float(q[idx_q[nombre]]) for nombre in articulaciones}
            sock.sendto(json.dumps({"joints": joints}).encode("utf-8"), destino)
            enviados += 1

            if ahora - t_info >= 2.0:
                print(f"[imus] {enviados / (ahora - t_info):.0f} envios/s | IK {np.median(ms_ik):.2f} ms | "
                      + " ".join(f"{n}={np.degrees(q[idx_q[n]]):6.1f}"
                                 for n in articulaciones if abs(q[idx_q[n]]) > np.radians(2))[:200])
                enviados, t_info, ms_ik = 0, ahora, []
    except KeyboardInterrupt:
        pass
    print("\nFin.")


if __name__ == "__main__":
    main()
