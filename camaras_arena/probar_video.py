"""
Prueba rápida de MediaPipe Pose sobre un vídeo de las cámaras del CAR Arena:
muestra el esqueleto, calcula el porcentaje de detección y guarda <video>_mediapipe.mp4.

Uso: python probar_video.py video.mp4 fps [--sin-ver]
"""
import sys, cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ruta = sys.argv[1]
fps = float(sys.argv[2])
mostrar = "--sin-ver" not in sys.argv

X0, X1, Y0, Y1 = 0.25, 0.85, 0.20, 1.00   # zona de las baldosas (fracciones de la imagen)
CONEX = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),
         (23,25),(25,27),(24,26),(26,28)]

det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="pose_landmarker_full.task"),
    running_mode=vision.RunningMode.VIDEO, num_poses=1))

cap = cv2.VideoCapture(ruta)
print("Vídeo:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "| fps usados:", fps)

nombre_salida = ruta.rsplit(".", 1)[0] + "_mediapipe.mp4"
salida = None
n = det_ok = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    rec = frame[int(Y0*h):int(Y1*h), int(X0*w):int(X1*w)]
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(rec, cv2.COLOR_BGR2RGB))
    res = det.detect_for_video(img, int(n * 1000 / fps))
    n += 1
    if res.pose_landmarks:
        det_ok += 1
        p = [(int(l.x*rec.shape[1]), int(l.y*rec.shape[0])) for l in res.pose_landmarks[0]]
        for a, b in CONEX:
            cv2.line(rec, p[a], p[b], (0, 255, 0), 3)

    esc = 650 / rec.shape[0]
    vista = cv2.resize(rec, None, fx=esc, fy=esc)
    cv2.putText(vista, f"t = {n/fps:.1f} s | detectado {100*det_ok/n:.0f} %", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    if salida is None:
        hv, wv = vista.shape[:2]
        salida = cv2.VideoWriter(nombre_salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (wv, hv))
    salida.write(vista)

    if mostrar:
        cv2.imshow("Video", vista)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    elif n % int(fps * 30) == 0:   # cada 30 s de vídeo
        print(f"  {n/fps/60:.1f} min procesados | detectado {100*det_ok/n:.1f} %")

if salida is not None:
    salida.release()
cap.release(); cv2.destroyAllWindows()
print(f"Detectado en {det_ok} de {n} fotogramas ({100*det_ok/max(n,1):.1f} %)")
print("Guardado:", nombre_salida)