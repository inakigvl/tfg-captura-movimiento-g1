"""Prueba en directo de MediaPipe Pose y Hands con la cámara (q para salir)."""
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH_CUERPO = "pose_landmarker_full.task"
MODEL_PATH_MANO = "hand_landmarker.task"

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

NOMBRES_CUERPO = [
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

NOMBRES_MANO = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

INDICES_UTILES = list(range(11, len(NOMBRES_CUERPO)))

CONEXIONES_CUERPO = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

CONEXIONES_MANO = [
    (0, 1), (1, 2), (2, 3), (3, 4), #Pulgar
    (0, 5), (5, 6), (6, 7), (7, 8), #Indice
    (5, 9), (9, 10), (10, 11), (11, 12), #Corazon
    (9, 13), (13, 14), (14, 15), (15, 16), #Anular
    (13, 17), (17, 18), (18, 19), (19, 20) #Meñique
]


def dibujar_pose(imagen_bgr, resultado):
    if not resultado.pose_landmarks:
        return imagen_bgr

    alto, ancho, _ = imagen_bgr.shape

    for persona in resultado.pose_landmarks:
        puntos_px = [(int(p.x * ancho), int(p.y * alto)) for p in persona]

        for inicio, fin in CONEXIONES_CUERPO:
            cv2.line(imagen_bgr, puntos_px[inicio], puntos_px[fin],
                     (0, 255, 0), 2)

        for x, y in puntos_px:
            cv2.circle(imagen_bgr, (x, y), 4, (0, 0, 255), -1)

    return imagen_bgr

def dibujar_manos(imagen_bgr, resultado):
    if not resultado.hand_landmarks:
        return imagen_bgr

    alto, ancho, _ = imagen_bgr.shape

    for manos in resultado.hand_landmarks:
        puntos_px = [(int(p.x * ancho), int(p.y * alto)) for p in manos]

        for inicio, fin in CONEXIONES_MANO:
            cv2.line(imagen_bgr, puntos_px[inicio], puntos_px[fin],
                     (0, 255, 0), 2)

        for x, y in puntos_px:
            cv2.circle(imagen_bgr, (x, y), 4, (0, 0, 255), -1)

    return imagen_bgr


def formatear(valor):
    return "" if valor is None else f"{valor:.5f}"


cap = cv2.VideoCapture(0)
cv2.namedWindow("Camara", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Camara", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

t0 = time.perf_counter()
ultimo_timestamp = -1
n_frame = 0

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    
    timestamp_ms = int((time.perf_counter() - t0) * 1000)
    if timestamp_ms <= ultimo_timestamp:
        timestamp_ms = ultimo_timestamp + 1
    ultimo_timestamp = timestamp_ms

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    res_cuerpo = detector_cuerpo.detect_for_video(mp_image, timestamp_ms)
    res_manos = detector_manos.detect_for_video(mp_image, timestamp_ms)

    n_frame += 1

    frame = dibujar_pose(frame, res_cuerpo)
    frame = dibujar_manos(frame, res_manos)

    cv2.imshow("Camara", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()