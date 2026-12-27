"""
Mide cuánto tarda MediaPipe Pose por frame con cada modelo (lite / full / heavy)
sobre un mismo vídeo, y guarda un CSV de pose por modelo (mismo formato que
video_pose_csv.py) para poder pasarlos después por ik_normalizado.py / medir_ik.py.

Uso (con el Python que tiene mediapipe):
    python medir_mediapipe.py video.mp4
    python medir_mediapipe.py video.mp4 --modelos lite full --max-frames 300

Los archivos pose_landmarker_<modelo>.task deben estar en la carpeta actual
(o indicar otra con --carpeta-modelos).
"""
import argparse
import csv
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

NOMBRES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]
FRAMES_CALENTAMIENTO = 10   # los primeros frames son más lentos (carga del modelo); no cuentan


def cabecera():
    c = ["frame", "timestamp_ms", "t_mediapipe_ms"]
    for n in NOMBRES:
        c += [f"{n}_x", f"{n}_y", f"{n}_z", f"{n}_vis"]
    for n in NOMBRES:
        c += [f"{n}_wx", f"{n}_wy", f"{n}_wz"]
    return c


def fila(n_frame, ts, t_ms, res):
    f = [n_frame, ts, f"{t_ms:.3f}"]
    if res.pose_landmarks:
        for p in res.pose_landmarks[0]:
            f += [f"{p.x:.5f}", f"{p.y:.5f}", f"{p.z:.5f}", f"{p.visibility:.5f}"]
    else:
        f += [""] * (len(NOMBRES) * 4)
    if res.pose_world_landmarks:
        for p in res.pose_world_landmarks[0]:
            f += [f"{p.x:.5f}", f"{p.y:.5f}", f"{p.z:.5f}"]
    else:
        f += [""] * (len(NOMBRES) * 3)
    return f


def medir_modelo(video, ruta_modelo, salida_csv, max_frames):
    opciones = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=ruta_modelo),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    detector = vision.PoseLandmarker.create_from_options(opciones)

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tiempos, detectados, n = [], 0, 0

    with open(salida_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecera())
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and n >= max_frames):
                break
            ts = int(round(n * 1000.0 / fps))
            imagen = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            t0 = time.perf_counter()
            res = detector.detect_for_video(imagen, ts)      # solo se cronometra MediaPipe
            t_ms = (time.perf_counter() - t0) * 1000.0

            if n >= FRAMES_CALENTAMIENTO:
                tiempos.append(t_ms)
            detectados += bool(res.pose_world_landmarks)
            w.writerow(fila(n, ts, t_ms, res))
            n += 1

    cap.release()
    detector.close()
    return np.array(tiempos), detectados, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--modelos", nargs="+", default=["lite", "full", "heavy"])
    ap.add_argument("--carpeta-modelos", default=".")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = vídeo completo")
    args = ap.parse_args()

    nombre = os.path.splitext(os.path.basename(args.video))[0]
    resultados = []
    for modelo in args.modelos:
        ruta = os.path.join(args.carpeta_modelos, f"pose_landmarker_{modelo}.task")
        if not os.path.exists(ruta):
            print(f"[!] No existe {ruta}, se salta el modelo '{modelo}'")
            continue
        salida = f"pose_{nombre}_{modelo}.csv"
        print(f"Procesando con '{modelo}'...")
        t, det, n = medir_modelo(args.video, ruta, salida, args.max_frames)
        resultados.append((modelo, t, det, n, salida))

    print("\nTiempo de MediaPipe por frame (sin contar los primeros "
          f"{FRAMES_CALENTAMIENTO} frames). Presupuesto a 30 fps: 33,3 ms\n")
    print(f"{'modelo':<8}{'media':>9}{'mediana':>9}{'p95':>9}{'máx':>9}{'fps máx':>9}{'detección':>11}")
    for modelo, t, det, n, _ in resultados:
        if len(t) == 0:
            print(f"{modelo:<8} sin datos suficientes")
            continue
        print(f"{modelo:<8}{t.mean():9.1f}{np.median(t):9.1f}{np.percentile(t, 95):9.1f}"
              f"{t.max():9.1f}{1000 / np.median(t):9.1f}{100 * det / n:10.1f}%")
    print("\nCSV de pose generados (se pueden pasar a ik_normalizado.py o medir_ik.py):")
    for r in resultados:
        print("  ", r[4])
