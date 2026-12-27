"""
Compara el CSV original de MediaPipe con el CSV normalizado (piernas).

Uso:
    python comparar_normalizacion.py original.csv normalizado.csv

Muestra:
  1. Resumen numérico: longitudes antes/después y error de dirección por segmento.
  2. Gráfica de longitudes a lo largo del tiempo.
  3. Visor con deslizador: esqueleto original (gris) y normalizado (color),
     en vista frontal y lateral, frame a frame.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

PUNTOS = ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "centro_cadera", "centro_hombros"]
SEGMENTOS = [("left_hip", "right_hip", "caderas"),
             ("left_hip", "left_knee", "muslo izq."),
             ("right_hip", "right_knee", "muslo der."),
             ("left_knee", "left_ankle", "espinilla izq."),
             ("right_knee", "right_ankle", "espinilla der."),
             ("left_shoulder", "left_elbow", "brazo_izquierdo"),
             ("right_shoulder", "right_elbow", "brazo_derecho"),
             ("left_shoulder", "right_shoulder", "hombros"),
             ("left_elbow", "left_wrist", "antebrazo_izquierdo"),
             ("right_elbow", "right_wrist", "antebrazo_derecho"),
             ("centro_cadera", "centro_hombros", "columna vertebral")]


def cargar(path):
    df = pd.read_csv(path)
    datos = {}
    for p in PUNTOS:
        cols = [f"{p}_wx", f"{p}_wy", f"{p}_wz"]
        if all(c in df.columns for c in cols):
            datos[p] = df[cols].to_numpy(float)
    # El CSV original no trae los centros: se calculan como puntos medios
    if "centro_cadera" not in datos:
        datos["centro_cadera"] = 0.5 * (datos["left_hip"] + datos["right_hip"])
    if "centro_hombros" not in datos:
        datos["centro_hombros"] = 0.5 * (datos["left_shoulder"] + datos["right_shoulder"])
    return datos, df

def main(path_orig, path_norm):
    orig, df_o = cargar(path_orig)
    norm, df_n = cargar(path_norm)

    # Alinear filas: si el normalizado tiene columna 'frame', se usa; si no, se asume
    # que tiene las mismas filas que el original (no se saltó ninguna).
    if "frame" in df_n.columns:
        idx = df_o.reset_index().set_index("frame").loc[df_n["frame"], "index"].to_numpy()
        orig = {p: v[idx] for p, v in orig.items()}
    elif len(df_n) != len(df_o):
        sys.exit(f"El original tiene {len(df_o)} filas y el normalizado {len(df_n)}. "
                 "Añade la columna 'frame' al CSV normalizado para poder emparejarlas.")
    n = len(df_n)

    # ---------- 1. Resumen numérico ----------
    print(f"\n{n} frames\n")
    print(f"{'segmento':<16}{'original (m)':>22}{'normalizado (m)':>22}{'error dirección (°)':>24}")
    largos = {}
    for a, b, nombre in SEGMENTOS:
        vo = orig[b] - orig[a]
        vn = norm[b] - norm[a]
        lo = np.linalg.norm(vo, axis=1)
        ln = np.linalg.norm(vn, axis=1)
        cos = np.sum(vo * vn, axis=1) / (lo * ln)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        largos[nombre] = (lo, ln)
        print(f"{nombre:<16}{lo.mean():>10.3f} ± {lo.std():.3f}{'':>4}"
              f"{ln.mean():>10.3f} ± {ln.std():.3f}{'':>4}"
              f"{'máx ' + format(ang.max(), '.4f'):>18}")
    print("\nError de dirección ≈ 0 => la normalización conserva la postura.\n")

    # ---------- 2. Longitudes en el tiempo ----------
    fig1, axes = plt.subplots(len(SEGMENTOS), 1, figsize=(9, 8), sharex=True)
    for ax, (nombre, (lo, ln)) in zip(axes, largos.items()):
        ax.plot(lo, color="0.6", label="original")
        ax.plot(ln, color="tab:blue", label="normalizado")
        ax.set_ylabel(f"{nombre}\n(m)", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("frame")
    fig1.suptitle("Longitud de cada segmento")
    fig1.tight_layout()

    # ---------- 3. Visor con deslizador ----------
    # Ejes de MediaPipe: x horizontal, y hacia ABAJO, z profundidad.
    # Vista frontal: (x, -y). Vista lateral: (z, -y).
    fig2, (axf, axl) = plt.subplots(1, 2, figsize=(10, 6))
    plt.subplots_adjust(bottom=0.15)
    todos = np.concatenate([np.concatenate([orig[p], norm[p]]) for p in PUNTOS])
    lim = np.abs(todos[:, [0, 2]]).max() * 1.1
    ymin, ymax = (-todos[:, 1]).min() - 0.05, (-todos[:, 1]).max() + 0.05

    def dibujar(i):
        for ax, (h, titulo) in ((axf, (0, "Frontal (x, -y)")), (axl, (2, "Lateral (z, -y)"))):
            ax.cla()
            for datos, color, lw in ((orig, "0.6", 4), (norm, "tab:blue", 2)):
                for a, b, _ in SEGMENTOS:
                    ax.plot([datos[a][i, h], datos[b][i, h]],
                            [-datos[a][i, 1], -datos[b][i, 1]], "-o", color=color, lw=lw, ms=4)
            ax.set_xlim(-lim, lim); ax.set_ylim(ymin, ymax)
            ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_title(titulo)
        axf.plot([], [], color="0.6", lw=4, label="original")
        axf.plot([], [], color="tab:blue", lw=2, label="normalizado")
        axf.legend(fontsize=8, loc="upper right")
        fig2.canvas.draw_idle()

    s = Slider(plt.axes([0.15, 0.04, 0.7, 0.03]), "frame", 0, n - 1, valinit=0, valstep=1)
    s.on_changed(lambda v: dibujar(int(v)))
    dibujar(0)
    fig2._slider = s   # mantener referencia
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Uso: python comparar_normalizacion.py original.csv normalizado.csv")
    main(sys.argv[1], sys.argv[2])
