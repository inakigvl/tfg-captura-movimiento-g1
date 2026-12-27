"""Webcam -> MediaPipe Pose -> normalizacion + IK de brazos (xr_teleoperate) -> UDP -> Isaac Lab.

Usa las funciones de ik_normalizado.py (en esta misma carpeta):
  normalizacion, objetivos_brazos, brazo_atascado, calcular_piernas_cintura, LEG_WAIST_NAMES, LIMITES.
Cada fotograma con pose detectada genera UN paquete UDP:
    {"joints": {"<nombre>_joint": <radianes>, ...}}
que recibe g1_tiempo_real.py (Isaac Lab).

Colocar este archivo junto a ik_normalizado.py y EJECUTAR DESDE xr_teleoperate\\teleop
(el IK carga el URDF con ruta relativa):
    cd <xr_teleoperate>\\teleop
    python RUTA\\captura_en_vivo_udp.py --modelo RUTA\\pose_landmarker_full.task

Requiere en el MISMO Python: pinocchio, casadi, mediapipe, opencv-python, numpy.
Salir: tecla q con la ventana de la camara enfocada.
"""

import argparse
import csv
import json
import os
import socket
import sys
import time

import cv2
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

import ik_normalizado as ikn

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Indices de MediaPipe Pose para los puntos que usa ik_normalizado.py
INDICE_PUNTO = {
    "left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16, "left_pinky": 17, "right_pinky": 18,
    "left_index": 19, "right_index": 20, "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26, "left_ankle": 27, "right_ankle": 28,
}


def abrir_camara(indices=range(4), intentos_lectura=15):
    for indice in indices:
        for nombre, backend in (("CAP_DSHOW", cv2.CAP_DSHOW), ("CAP_MSMF", cv2.CAP_MSMF), ("defecto", cv2.CAP_ANY)):
            cap = cv2.VideoCapture(indice, backend)
            if not cap.isOpened():
                cap.release()
                continue
            for _ in range(intentos_lectura):
                ok, _f = cap.read()
                if ok:
                    print(f"[camara] OK: indice {indice} / {nombre}", flush=True)
                    return cap
                time.sleep(0.05)
            cap.release()
    return None


def fila_desde_pose(world):
    """Convierte los world landmarks de MediaPipe en el diccionario que esperan las funciones de ik_normalizado."""
    fila = {}
    for nombre, i in INDICE_PUNTO.items():
        p = world[i]
        fila[f"{nombre}_wx"], fila[f"{nombre}_wy"], fila[f"{nombre}_wz"] = p.x, p.y, p.z
    return fila


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=os.path.join(AQUI, "pose_landmarker_full.task"),
                    help="Ruta a pose_landmarker_full.task")
    ap.add_argument("--ip", default="127.0.0.1")
    ap.add_argument("--puerto", type=int, default=5005)
    ap.add_argument("--guardar", default=None,
                    help="Opcional: CSV (radianes; formato stamp_sec, stamp_nanosec, <articulacion>...) con lo enviado.")
    ap.add_argument("--sin-ventana", action="store_true", help="No mostrar la ventana de la camara.")
    args = ap.parse_args()

    if not os.path.exists(args.modelo):
        sys.exit(f"No encuentro el modelo de MediaPipe: {args.modelo}")

    detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.modelo),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))

    ik = ikn.G1_29_ArmIK(Unit_Test=False, Visualization=False)
    nombres_brazos = list(ik.reduced_robot.model.names[1:])
    print(f"[IK] articulaciones de brazos: {nombres_brazos}", flush=True)

    cap = abrir_camara()
    if cap is None:
        sys.exit("No se pudo leer ninguna camara.")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    destino = (args.ip, args.puerto)
    print(f"[UDP] enviando a {destino}. Pulsa q en la ventana de la camara para salir.", flush=True)

    f_csv = writer = None
    if args.guardar:
        f_csv = open(args.guardar, "w", newline="", encoding="utf-8")
        writer = csv.writer(f_csv)

    t0 = time.perf_counter()
    ultimo_ts = -1
    reiniciar = False
    frames_malos = 0
    enviados = sin_pose = 0
    t_inf = time.perf_counter()
    ms_acum = 0.0
    n_acum = 0
    cabecera_escrita = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("cap.read() fallo: la camara dejo de entregar frames.", flush=True)
                break

            t_ini = time.perf_counter()
            ts = int((t_ini - t0) * 1000)
            if ts <= ultimo_ts:
                ts = ultimo_ts + 1
            ultimo_ts = ts

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            if res.pose_world_landmarks:
                fila = fila_desde_pose(res.pose_world_landmarks[0])

                # --- Brazos: misma logica que ik_normalizado.py ---
                N = ikn.normalizacion(fila)
                m_izq, m_der, c_izq, c_der = ikn.objetivos_brazos(N)
                q_ini = np.zeros(ik.reduced_robot.model.nq) if reiniciar else None
                q_brazos, _ = ik.solve_ik(m_izq, m_der, c_izq, c_der, q_ini)
                malo = ikn.brazo_atascado(ik, q_brazos, m_izq, m_der, c_izq, c_der)
                frames_malos = frames_malos + 1 if malo else 0
                reiniciar = frames_malos >= 5
                if reiniciar:
                    frames_malos = 0

                # --- Piernas y cintura (grados -> recortados a LIMITES -> radianes) ---
                grados = ikn.calcular_piernas_cintura(fila)
                grados = [float(np.clip(a, *ikn.LIMITES[n])) for a, n in zip(grados, ikn.LEG_WAIST_NAMES)]

                joints = {n: float(v) for n, v in zip(nombres_brazos, q_brazos)}              # ya en radianes
                joints.update({n: float(np.radians(g)) for n, g in zip(ikn.LEG_WAIST_NAMES, grados)})

                sock.sendto(json.dumps({"joints": joints}).encode("utf-8"), destino)
                enviados += 1

                if writer is not None:
                    if not cabecera_escrita:
                        columnas = list(joints.keys())
                        writer.writerow(["stamp_sec", "stamp_nanosec"] + columnas)
                        cabecera_escrita = True
                    t = time.time()
                    writer.writerow([int(t), int((t % 1) * 1e9)] + [joints[c] for c in columnas])
                    f_csv.flush()
            else:
                sin_pose += 1

            ms_acum += (time.perf_counter() - t_ini) * 1000
            n_acum += 1
            ahora = time.perf_counter()
            if ahora - t_inf >= 2.0:
                print(f"[INFO] {n_acum / (ahora - t_inf):.1f} fotogramas/s | {ms_acum / n_acum:.0f} ms por fotograma "
                      f"(pose+IK) | enviados {enviados} | sin pose {sin_pose}", flush=True)
                t_inf, ms_acum, n_acum = ahora, 0.0, 0

            if not args.sin_ventana:
                cv2.imshow("Camara", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        if f_csv:
            f_csv.close()
        print(f"Fin. Paquetes enviados: {enviados}", flush=True)


if __name__ == "__main__":
    main()
