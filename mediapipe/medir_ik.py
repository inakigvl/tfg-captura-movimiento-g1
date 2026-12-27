"""
Mide cuánto tarda, por frame, cada etapa posterior a MediaPipe:
normalización, objetivos de brazos, IK de brazos y ángulos de piernas/cintura.

Usa las MISMAS funciones que ik_normalizado.py (las importa de ahí), así que
mide exactamente lo que se ejecutaría en tiempo real.

Uso (entorno g1ik, desde la carpeta xr_teleoperate/teleop):
    python medir_ik.py pose_video_full.csv
"""
import csv
import sys
import time

import numpy as np

import ik_normalizado as ikn

FRAMES_CALENTAMIENTO = 10


def ms(t0):
    return (time.perf_counter() - t0) * 1000.0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Uso: python medir_ik.py pose_video.csv")

    ik = ikn.G1_29_ArmIK(Unit_Test=False, Visualization=False)
    etapas = {"normalizacion": [], "objetivos": [], "ik_brazos": [], "piernas_cintura": [], "total": []}
    reinicios = 0
    reiniciar = False
    n = 0

    with open(sys.argv[1], newline="") as f:
        for fila in csv.DictReader(f):
            if any(fila[c] == "" for c in ikn.COLUMNAS_ENTRADA):
                continue
            t_total = time.perf_counter()

            t0 = time.perf_counter()
            N = ikn.normalizacion(fila)
            t_norm = ms(t0)

            t0 = time.perf_counter()
            muneca_izq, muneca_der, codo_izq, codo_der = ikn.objetivos_brazos(N)
            t_obj = ms(t0)

            t0 = time.perf_counter()
            q_inicial = np.zeros(ik.reduced_robot.model.nq) if reiniciar else None
            angulos, _ = ik.solve_ik(muneca_izq, muneca_der, codo_izq, codo_der, q_inicial)
            if hasattr(ikn, "brazo_atascado"):
                reiniciar = ikn.brazo_atascado(ik, angulos, muneca_izq, muneca_der, codo_izq, codo_der)
                reinicios += reiniciar
            t_ik = ms(t0)

            t0 = time.perf_counter()
            cuerpo = ikn.calcular_piernas_cintura(fila)
            cuerpo = [float(np.clip(a, *ikn.LIMITES[nm])) for a, nm in zip(cuerpo, ikn.LEG_WAIST_NAMES)]
            t_pc = ms(t0)

            if n >= FRAMES_CALENTAMIENTO:
                for k, v in (("normalizacion", t_norm), ("objetivos", t_obj), ("ik_brazos", t_ik),
                             ("piernas_cintura", t_pc), ("total", ms(t_total))):
                    etapas[k].append(v)
            n += 1

    print(f"\n{n} frames ({FRAMES_CALENTAMIENTO} de calentamiento no contados). "
          f"Reinicios del IK por atasco: {reinicios}\n")
    print(f"{'etapa':<17}{'media':>9}{'mediana':>9}{'p95':>9}{'máx':>9}   (ms)")
    for k, v in etapas.items():
        v = np.array(v)
        print(f"{k:<17}{v.mean():9.2f}{np.median(v):9.2f}{np.percentile(v, 95):9.2f}{v.max():9.2f}")
    tot = np.median(etapas["total"])
    print(f"\nfps máximos de esta parte (mediana): {1000 / tot:.1f}")
