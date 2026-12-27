"""
Figura de comparación de un instante de la sesión: el fotograma de cada cámara
con los marcadores de OptiTrack proyectados (naranja) y el esqueleto 2D de
MediaPipe (azul) encima.

Uso (en la carpeta de los vídeos):
  python figura_momento.py 100                 # t = 100 s de la toma de Motive
  python figura_momento.py 100 --completa      # imagen entera, sin recortar
  python figura_momento.py 100 --tiempos_usb tiempos_usb.txt

El tiempo es el de la toma de Motive (columna Time del CSV; fotograma = t x 120).
Los desfases de CAMARAS son los de la sesión única del 23/12/2026; para otra
sesión hay que cambiarlos. Las cámaras cuyos archivos no estén se saltan.

--tiempos_usb: salida de ffmpeg -vf showinfo del vídeo USB. Con ella el esqueleto
de MediaPipe se toma del fotograma exacto (el vídeo USB tiene fps variable).

Salida: momento_<t>.png
"""
import argparse
import csv
import os
import re
import subprocess

import cv2
import numpy as np

# nombre, vídeo, calibración, CSV 2D de MediaPipe, desfase (t_vídeo = t_Motive + desfase)
CAMARAS = [
    ("Camara .90", "sesion_90.mkv", "inicio_90_calib.npz", "sesion_90_2d.csv", 144.80),
    ("Camara .89", "sesion_89.mkv", "inicio_89_calib.npz", "sesion_89_2d.csv", 176.86),
    ("Camara USB", "sesion_usb.mp4", "inicio_usb_calib.npz", "sesion_usb_2d.csv", 125.57),
]
MOTIVE_CSV = "sesion_unica.csv"
Z_MAX_MARCADOR = 2200    # mm: por encima son reflejos de las propias cámaras AVer
VIS_MIN = 0.5
ALTO_PANEL = 640
NARANJA, AZUL = (0, 140, 255), (255, 150, 40)      # BGR
CONEX = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]


def marcadores_motive(ruta, t):
    """Marcadores sin etiquetar del fotograma más cercano a t (mm, coordenadas de Motive)."""
    with open(ruta, newline="") as f:
        lector = csv.reader(f)
        cab = [next(lector) for _ in range(8)]
        tipos = cab[2]
        n_rb = sum(1 for x in tipos if x == "Rigid Body")
        n_rbm = sum(1 for x in tipos if x == "Rigid Body Marker")
        # En los datos, cada marcador de sólido rígido ocupa 3 columnas aunque la cabecera ponga 4
        inicio = 2 + n_rb + 3 * (n_rbm // 4)
        objetivo = int(round(t * 120))
        for fila in lector:
            if fila and fila[0].isdigit() and int(fila[0]) == objetivo:
                break
        else:
            raise SystemExit(f"No encuentro el fotograma {objetivo} en {ruta}")
    t_real = float(fila[1])
    pts = []
    for k in range(inicio, len(fila) - 2, 4):
        try:
            p = [float(v) for v in fila[k:k + 3]]
        except ValueError:
            continue
        if p[2] < Z_MAX_MARCADOR:
            pts.append(p)
    return t_real, np.array(pts).reshape(-1, 3)


def fotograma(ffmpeg, video, t):
    r = subprocess.run([ffmpeg, "-loglevel", "error", "-ss", f"{t:.3f}", "-i", video,
                        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                       capture_output=True)
    if not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


def tiempos_showinfo(ruta):
    texto = open(ruta, errors="ignore").read()
    return np.array([float(x) for x in re.findall(r"n:\s*\d+.*?pts_time:([\d.]+)", texto)])


def esqueleto_2d(ruta, t_video, tiempos=None):
    """Puntos 2D (33x2) y visibilidad del fotograma más cercano a t_video."""
    filas = list(csv.DictReader(open(ruta)))
    if tiempos is not None and len(tiempos) >= len(filas):
        i = int(np.argmin(np.abs(tiempos[:len(filas)] - t_video)))
    else:
        ts = np.array([float(f["t_s"]) for f in filas])
        i = int(np.argmin(np.abs(ts - t_video)))
    f = filas[i]
    if f["u0"] == "":
        return None, None
    uv = np.array([(float(f[f"u{k}"]), float(f[f"v{k}"])) for k in range(33)])
    vis = np.array([float(f[f"vis{k}"]) for k in range(33)])
    return uv, vis


def proyectar(X, calib):
    X = X.copy()
    if bool(calib["espejo_y"]):
        X[:, 1] *= -1
    R = calib["R"]
    detras = (R @ X.T + calib["tvec"].reshape(3, 1))[2] <= 0
    p, _ = cv2.projectPoints(X.reshape(-1, 1, 3), calib["rvec"], calib["tvec"], calib["K"], calib["dist"])
    p = p.reshape(-1, 2)
    p[detras] = np.nan
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("t", type=float, help="tiempo de la toma de Motive (s)")
    ap.add_argument("--motive", default=MOTIVE_CSV)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--completa", action="store_true", help="no recortar alrededor de la persona")
    ap.add_argument("--tiempos_usb", default=None)
    a = ap.parse_args()

    t_mot, X = marcadores_motive(a.motive, a.t)
    print(f"Motive: fotograma {int(round(a.t * 120))}, t = {t_mot:.3f} s, {len(X)} marcadores")
    tiempos_usb = tiempos_showinfo(a.tiempos_usb) if a.tiempos_usb else None

    paneles = []
    for nombre, video, ruta_calib, ruta_2d, desfase in CAMARAS:
        t_v = a.t + desfase
        if not (os.path.exists(video) and os.path.exists(ruta_calib)):
            print(f"{nombre}: falta {video} o {ruta_calib}, se salta")
            continue
        img = fotograma(a.ffmpeg, video, t_v)
        if img is None:
            print(f"{nombre}: no se pudo sacar el fotograma de {t_v:.2f} s")
            continue
        calib = np.load(ruta_calib)
        uv = vis = None
        if os.path.exists(ruta_2d):
            uv, vis = esqueleto_2d(ruta_2d, t_v, tiempos_usb if "USB" in nombre else None)
        mp_ok = [k for k in range(11, 29) if uv is not None and vis[k] > VIS_MIN]
        ot = proyectar(X, calib) if len(X) else np.zeros((0, 2))
        h, w = img.shape[:2]
        ot = ot[np.isfinite(ot).all(1) & (ot[:, 0] >= 0) & (ot[:, 0] < w) & (ot[:, 1] >= 0) & (ot[:, 1] < h)]

        # Recorte alrededor de la persona (antes de dibujar, para que el trazo no dependa del zoom)
        xa, ya, xb, yb = 0, 0, w, h
        puntos = np.vstack([ot] + ([uv[mp_ok]] if mp_ok else []))
        if not a.completa and len(puntos):
            (x0, y0), (x1, y1) = puntos.min(0), puntos.max(0)
            lado = max(x1 - x0, y1 - y0) * 1.6 + 80
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            xa, xb = int(max(cx - lado / 2, 0)), int(min(cx + lado / 2, w))
            ya, yb = int(max(cy - lado / 2, 0)), int(min(cy + lado / 2, h))
        esc = ALTO_PANEL / (yb - ya)
        img = cv2.resize(img[ya:yb, xa:xb], None, fx=esc, fy=esc,
                         interpolation=cv2.INTER_AREA if esc < 1 else cv2.INTER_CUBIC)
        a_panel = lambda p: tuple(np.round((np.asarray(p) - (xa, ya)) * esc).astype(int))

        if uv is not None:
            for i, j in CONEX:
                if vis[i] > VIS_MIN and vis[j] > VIS_MIN:
                    cv2.line(img, a_panel(uv[i]), a_panel(uv[j]), AZUL, 3, cv2.LINE_AA)
            for k in mp_ok:
                cv2.circle(img, a_panel(uv[k]), 5, AZUL, -1, cv2.LINE_AA)
        for p in ot:
            cv2.circle(img, a_panel(p), 8, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, a_panel(p), 6, NARANJA, -1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, f"{nombre}  (video {t_v:.2f} s)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1, cv2.LINE_AA)
        paneles.append(img)
        print(f"{nombre}: vídeo {t_v:.2f} s" + ("" if uv is not None else "  (sin esqueleto de MediaPipe)"))

    if not paneles:
        raise SystemExit("No se ha podido generar ningún panel")
    sep = np.full((ALTO_PANEL, 8, 3), 255, np.uint8)
    fig = paneles[0]
    for p in paneles[1:]:
        fig = np.hstack([fig, sep, p])
    pie = np.full((40, fig.shape[1], 3), 255, np.uint8)
    cv2.circle(pie, (20, 20), 7, NARANJA, -1, cv2.LINE_AA)
    cv2.putText(pie, "OptiTrack (marcadores proyectados)", (35, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.line(pie, (390, 20), (420, 20), AZUL, 3, cv2.LINE_AA)
    cv2.putText(pie, "MediaPipe (2D de cada camara)", (430, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(pie, f"t Motive = {t_mot:.2f} s", (fig.shape[1] - 200, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    fig = np.vstack([fig, pie])
    salida = f"momento_{a.t:.1f}{'_completa' if a.completa else ''}.png"
    cv2.imwrite(salida, fig)
    print("Guardado:", salida)


if __name__ == "__main__":
    main()
