"""
Pasa MediaPipe Pose y Hands a un vídeo y guarda las coordenadas 3D (world
landmarks) de cada fotograma en un CSV, más un vídeo con el esqueleto dibujado.

Uso: python video_pose_csv.py video.mp4 [salida.csv] [salida.mp4]
"""
import sys
import csv
import os
from datetime import datetime

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH_CUERPO = "pose_landmarker_full.task"
MODEL_PATH_MANO = "hand_landmarker.task"

if len(sys.argv) < 2:
    sys.exit("Uso: python video_pose_csv.py ruta_al_video.mp4 [ruta_salida.csv]")

VIDEO_PATH = sys.argv[1]

# nombre del vídeo + fecha y hora, para no sobrescribir ejecuciones anteriores
nombre_video = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
sufijo = f"{nombre_video}_{datetime.now():%Y%m%d_%H%M%S}"

if len(sys.argv) >= 3:
    CSV_PATH = sys.argv[2]
else:
    CSV_PATH = f"pose_{sufijo}.csv"

if len(sys.argv) >= 4:
    VIDEO_OUT_PATH = sys.argv[3]
else:
    VIDEO_OUT_PATH = f"pose_{sufijo}.mp4"

opciones_cuerpo = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH_CUERPO),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
)

opciones_manos = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH_MANO),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)

detector_cuerpo = vision.PoseLandmarker.create_from_options(opciones_cuerpo)
detector_manos = vision.HandLandmarker.create_from_options(opciones_manos)

# Nombres de los 33 puntos de MediaPipe Pose, en su orden (índices 0-32).
# "left"/"right" son los de la PERSONA, no los de la imagen.
NOMBRES = [
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

INDICES_UTILES = list(range(11, len(NOMBRES)))

CONEXIONES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (18, 20), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

NOMBRES_MANO = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

CONEXIONES_MANO = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

LADOS = ("left", "right")
MUNECA_POSE = {"left": 15, "right": 16}

def asignar_manos(res_cuerpo, res_manos, ancho, alto):
    # cada mano detectada se asigna al lado cuya muñeca (de Pose) tiene más cerca
    asignacion = {"left": None, "right": None}
    n = len(res_manos.hand_landmarks)
    if n == 0:
        return asignacion

    if res_cuerpo.pose_landmarks:
        pose = res_cuerpo.pose_landmarks[0]

        def dist(i_mano, lado):
            m = res_manos.hand_landmarks[i_mano][0]
            p = pose[MUNECA_POSE[lado]]
            return ((m.x - p.x) * ancho) ** 2 + ((m.y - p.y) * alto) ** 2

        if n == 1:
            lado = min(LADOS, key=lambda l: dist(0, l))
            asignacion[lado] = 0
        else:
            directo = dist(0, "left") + dist(1, "right")
            cruzado = dist(0, "right") + dist(1, "left")
            if directo <= cruzado:
                asignacion = {"left": 0, "right": 1}
            else:
                asignacion = {"left": 1, "right": 0}
    else:
        for i, cat in enumerate(res_manos.handedness):
            lado = cat[0].category_name.lower()
            if lado in asignacion and asignacion[lado] is None:
                asignacion[lado] = i

    return asignacion
    
def dibujar_pose(imagen_bgr, resultado):
    if not resultado.pose_landmarks:
        return imagen_bgr

    alto, ancho, _ = imagen_bgr.shape
    for persona in resultado.pose_landmarks:
        puntos_px = [(int(p.x * ancho), int(p.y * alto)) for p in persona]
        for inicio, fin in CONEXIONES:
            cv2.line(imagen_bgr, puntos_px[inicio], puntos_px[fin], (0, 255, 0), 2)
        for x, y in puntos_px:
            cv2.circle(imagen_bgr, (x, y), 4, (0, 0, 255), -1)
    return imagen_bgr

def dibujar_manos(imagen_bgr, res_manos, asignacion):
    alto, ancho, _ = imagen_bgr.shape
    colores = {"left": (255, 128, 0), "right": (0, 200, 255)}   # BGR
    for lado, i in asignacion.items():
        if i is None:
            continue
        puntos_px = [(int(p.x * ancho), int(p.y * alto))
                     for p in res_manos.hand_landmarks[i]]
        for inicio, fin in CONEXIONES_MANO:
            cv2.line(imagen_bgr, puntos_px[inicio], puntos_px[fin], colores[lado], 2)
        for x, y in puntos_px:
            cv2.circle(imagen_bgr, (x, y), 3, (255, 255, 255), -1)
    return imagen_bgr
    
def cabecera_csv():
    cabecera = ["frame", "timestamp_ms"]
    for i in INDICES_UTILES:
        nombre = NOMBRES[i]
        cabecera += [f"{nombre}_wx", f"{nombre}_wy", f"{nombre}_wz"]
    for lado in LADOS:
        for nombre in NOMBRES_MANO:
            base = f"{lado}_hand_{nombre}"
            cabecera += [f"{base}_wx", f"{base}_wy", f"{base}_wz"]
    return cabecera


def formatear(valor):
    return "" if valor is None else f"{valor:.5f}"


def fila_csv(n_frame, timestamp_ms, res_cuerpo, res_manos, asignacion):
    fila = [n_frame, timestamp_ms]

    if res_cuerpo.pose_world_landmarks:
        puntos = res_cuerpo.pose_world_landmarks[0]
        for i in INDICES_UTILES:
            p = puntos[i]
            fila += [formatear(p.x), formatear(p.y), formatear(p.z)]
    else:
        fila += [""] * (len(INDICES_UTILES) * 3)

    for lado in LADOS:
        i = asignacion[lado]
        if i is not None:
            for p in res_manos.hand_world_landmarks[i]:
                fila += [formatear(p.x), formatear(p.y), formatear(p.z)]
        else:
            fila += [""] * (len(NOMBRES_MANO) * 3)

    return fila


cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    sys.exit(f"No se pudo abrir el vídeo: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    sys.exit("No se pudo leer el fps del vídeo")
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_writer = cv2.VideoWriter(VIDEO_OUT_PATH, fourcc, fps, (ancho, alto))
if not video_writer.isOpened():
    sys.exit(f"No se pudo crear el vídeo de salida {VIDEO_OUT_PATH}")

cv2.namedWindow("Video", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Video", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

ultimo_timestamp = -1
n_frame = 0

with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(cabecera_csv())

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # tiempo a partir del fps del vídeo; MediaPipe exige que sea creciente
        timestamp_ms = int(round(n_frame * 1000.0 / fps))
        if timestamp_ms <= ultimo_timestamp:
            timestamp_ms = ultimo_timestamp + 1
        ultimo_timestamp = timestamp_ms

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        res_cuerpo = detector_cuerpo.detect_for_video(mp_image, timestamp_ms)
        res_manos = detector_manos.detect_for_video(mp_image, timestamp_ms)

        alto, ancho, _ = frame.shape
        asignacion = asignar_manos(res_cuerpo, res_manos, ancho, alto)

        writer.writerow(fila_csv(n_frame, timestamp_ms, res_cuerpo, res_manos, asignacion))
        n_frame += 1
        
        frame = dibujar_pose(frame, res_cuerpo)
        frame = dibujar_manos(frame, res_manos, asignacion)
        
        cv2.imshow("Video", frame)
        video_writer.write(frame)
        # waitKey(1): procesa tan rápido como puede, no a la velocidad del vídeo
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        if total_frames > 0 and n_frame % 100 == 0:
            print(f"  {n_frame}/{total_frames} frames procesados...")

cap.release()
video_writer.release()
cv2.destroyAllWindows()
print(f"{n_frame} frames guardados en {CSV_PATH}")
print(f"Vídeo con el esqueleto dibujado guardado en {VIDEO_OUT_PATH}")
