"""
Pasa MediaPipe Pose a un video y guarda los 33 puntos 2D de cada fotograma
en pixeles de la imagen COMPLETA (aunque detecte sobre un recorte).

Uso:
  python extraer_2d.py sesion_90.mp4 30
  python extraer_2d.py sesion_89.mp4 25 --modelo pose_landmarker_heavy.task
  python extraer_2d.py sesion_89.mp4 25 --recorte 0.2 0.9 0.2 1.0
  python extraer_2d.py sesion_usb.mp4 30 --tiempos_video

--tiempos_video: usa la marca de tiempo de cada fotograma guardada en el video
en vez de frame/fps. Necesario para la camara USB (app Camara de Windows), que
graba a 29,98 fps aproximados: con frame/fps se iria desfasando.

Salida: sesion_90_2d.csv  (frame, t_s, y para cada punto: u, v, vis)
"""
import argparse, csv, time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("fps", type=float)
ap.add_argument("--modelo", default="pose_landmarker_full.task")
ap.add_argument("--tiempos_video", action="store_true")
ap.add_argument("--recorte", nargs=4, type=float, default=[0.25, 0.85, 0.20, 1.00],
                metavar=("X0", "X1", "Y0", "Y1"), help="zona a analizar, en fracciones de la imagen")
a = ap.parse_args()

det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=a.modelo),
    running_mode=vision.RunningMode.VIDEO, num_poses=1))

cap = cv2.VideoCapture(a.video)
salida = a.video.rsplit(".", 1)[0] + "_2d.csv"
X0, X1, Y0, Y1 = a.recorte
t0 = time.time()
n = det_ok = 0
ms_ant = -1
with open(salida, "w", newline="") as f:
    wr = csv.writer(f)
    cab = ["frame", "t_s"]
    for k in range(33):
        cab += [f"u{k}", f"v{k}", f"vis{k}"]
    wr.writerow(cab)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        x0, x1, y0, y1 = int(X0*w), int(X1*w), int(Y0*h), int(Y1*h)
        rec = frame[y0:y1, x0:x1]
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(rec, cv2.COLOR_BGR2RGB))
        if a.tiempos_video:
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        else:
            t = n / a.fps
        ms = max(int(round(t * 1000)), ms_ant + 1)   # MediaPipe exige tiempos crecientes
        ms_ant = ms
        res = det.detect_for_video(img, ms)
        fila = [n, f"{t:.4f}"]
        if res.pose_landmarks:
            det_ok += 1
            for l in res.pose_landmarks[0]:
                fila += [f"{x0 + l.x * rec.shape[1]:.2f}", f"{y0 + l.y * rec.shape[0]:.2f}", f"{l.visibility:.3f}"]
        else:
            fila += [""] * 99
        wr.writerow(fila)
        n += 1
        if n % int(a.fps * 60) == 0:
            print(f"  {n / a.fps / 60:.0f} min | detectado {100 * det_ok / n:.1f} % | {time.time() - t0:.0f} s")
print(f"Detectado en {det_ok} de {n} fotogramas ({100 * det_ok / max(n, 1):.1f} %)")
print("Guardado:", salida)
