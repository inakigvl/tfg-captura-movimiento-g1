"""
Calibra una camara AVer en coordenadas de OptiTrack a partir de los puntos
marcados con marcar_puntos.py.

Uso:  python calibrar_camara.py inicio_90_puntos.csv 1920 1080 [--k2]

--k2: estima tambien el segundo coeficiente de distorsion radial. Usalo con
camaras de gran angular (la USB) y al menos 20 puntos.

Calcula: distancia focal, distorsion radial (k1), posicion y orientacion de la camara.
Guarda: <nombre>_calib.npz  (K, dist, rvec, tvec, R, posicion de la camara)

Coordenadas en mm. Por defecto invierte la Y de OptiTrack (ESPEJO_Y), porque la
exportacion Z-arriba de Motive parece ser un sistema de mano izquierda.
"""
import sys, csv
import numpy as np
import cv2

ESPEJO_Y = True

# Posiciones medias de los marcadores en la toma calibracion_globos (mm, Z arriba)
MARCADORES = {
    "1038": (-1410.2, -2338.5,  61.5),
    "1039": (-1722.6,  -120.8,  71.4),
    "1040": (  184.9,  -743.9,  -8.7),
    "1044": ( 1772.4,   837.0, -71.5),
    "1045_punta": (-411.0, 2100.1, 869.5),
}
# Posicion de cada globo en la cuadricula (columna, fila)
CUADRICULA = {"1038": (1, 2), "1039": (2, 0), "1040": (0, 0), "1044": (-1, -2)}

# Ajuste de la cuadricula: X = O + col*c + fila*r  (minimos cuadrados con los 4 globos)
A = np.array([[1, i, j] for (i, j) in CUADRICULA.values()], float)
B = np.array([MARCADORES[k] for k in CUADRICULA], float)
sol, *_ = np.linalg.lstsq(A, B, rcond=None)
O, c, r = sol
res = B - A @ sol
print(f"Cuadricula: baldosa {np.linalg.norm(c):.0f} x {np.linalg.norm(r):.0f} mm, "
      f"angulo {np.degrees(np.arccos(c@r/np.linalg.norm(c)/np.linalg.norm(r))):.1f} deg, "
      f"residuo max {np.abs(res).max():.1f} mm")

def punto_3d(nombre, col, fila):
    if nombre == "cruce":
        return O + float(col)*c + float(fila)*r
    return np.array(MARCADORES[nombre], float)

USAR_K2 = "--k2" in sys.argv
args = [a for a in sys.argv[1:] if a != "--k2"]
ruta, W, H = args[0], int(args[1]), int(args[2])
obj, img, nombres = [], [], []
with open(ruta) as f:
    for fila in csv.DictReader(f):
        P = punto_3d(fila["punto"], fila["col"], fila["fila"])
        obj.append(P)
        img.append((float(fila["u_px"]), float(fila["v_px"])))
        nombres.append(fila["punto"] if fila["punto"] != "cruce" else f"({fila['col']},{fila['fila']})")
obj = np.array(obj, np.float64)
img = np.array(img, np.float64)
if ESPEJO_Y:
    obj[:, 1] *= -1
n = len(obj)
print(f"{n} puntos")
for a in range(n):
    for b in range(a+1, n):
        if np.hypot(*(img[a]-img[b])) < 8 and np.linalg.norm(obj[a]-obj[b]) > 300:
            print(f"AVISO: {nombres[a]} y {nombres[b]} estan en el mismo pixel con posiciones "
                  f"distintas. Borra del CSV el que este mal.")
if n < 6:
    raise SystemExit("Hacen falta al menos 6 puntos (mejor 15 o mas).")

# Estimacion inicial: centro optico en el centro de la imagen, sin distorsion.
# Se prueban varias focales y se queda la de menor error.
mejor = None
for f0 in np.linspace(0.25, 2.0, 36) * W:
    K0 = np.array([[f0, 0, W/2], [0, f0, H/2], [0, 0, 1]])
    for metodo in (cv2.SOLVEPNP_ITERATIVE, cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):
        try:
            ok, rv, tv = cv2.solvePnP(obj, img, K0, None, flags=metodo)
        except cv2.error:
            continue
        if not ok:
            continue
        Rm, _ = cv2.Rodrigues(rv)
        # descartar soluciones imposibles: puntos detras de la camara o
        # camara por debajo del suelo (la ambiguedad del espejo con puntos planos)
        if ((Rm @ obj.T + tv).T[:, 2] <= 0).any() or (-Rm.T @ tv).ravel()[2] <= 0:
            continue
        proy, _ = cv2.projectPoints(obj, rv, tv, K0, None)
        e = np.sqrt(np.mean(np.sum((proy.reshape(-1, 2) - img)**2, 1)))
        if mejor is None or e < mejor[0]:
            mejor = (e, K0, rv, tv)
if mejor is None:
    raise SystemExit("No se encuentra una posicion de camara valida. Revisa los puntos.")

def ajuste_lm(obj, img, f0, cx, cy, rv, tv, usar_k1, usar_k2, iters=200):
    """Levenberg-Marquardt propio: focal (fx=fy), k1, k2, rvec, tvec.
    Centro optico fijo en (cx, cy), sin distorsion tangencial.
    Devuelve (error_medio_px, K, dist, rvec, tvec)."""
    p = np.concatenate([[f0, 0.0, 0.0], np.ravel(rv), np.ravel(tv)]).astype(np.float64)
    libres = [0] + ([1] if usar_k1 else []) + ([2] if usar_k2 else []) + list(range(3, 9))

    def residuos(p):
        K = np.array([[p[0], 0, cx], [0, p[0], cy], [0, 0, 1.0]])
        d = np.array([p[1], p[2], 0, 0, 0], np.float64)
        pr, J = cv2.projectPoints(obj, p[3:6], p[6:9], K, d)
        res = (pr.reshape(-1, 2) - img).ravel()
        # columnas de J: rvec(3) tvec(3) fx fy cx cy k1 k2 p1 p2 k3
        Jp = np.column_stack([J[:, 6] + J[:, 7], J[:, 10], J[:, 11], J[:, 0:3], J[:, 3:6]])
        return res, Jp

    lam = 1e-3
    res, J = residuos(p)
    coste = res @ res
    for _ in range(iters):
        Jl = J[:, libres]
        A = Jl.T @ Jl
        g = Jl.T @ res
        mejora = False
        for _ in range(20):
            try:
                paso = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            q = p.copy()
            q[libres] += paso
            r2, J2 = residuos(q)
            c2 = r2 @ r2
            if np.isfinite(c2) and c2 < coste:
                p, res, J, coste = q, r2, J2, c2
                lam = max(lam / 3, 1e-9)
                mejora = True
                break
            lam *= 10
        if not mejora or np.linalg.norm(paso) < 1e-10 * (np.linalg.norm(p) + 1e-9):
            break
    K = np.array([[p[0], 0, cx], [0, p[0], cy], [0, 0, 1.0]])
    d = np.array([p[1], p[2], 0, 0, 0], np.float64)
    e = np.linalg.norm(res.reshape(-1, 2), axis=1).mean()
    return e, K, d, p[3:6].reshape(3, 1), p[6:9].reshape(3, 1)


def valido(r):
    if r is None or not np.isfinite(r[0]):
        return False
    Rm, _ = cv2.Rodrigues(r[3])
    return 0.15*W < r[1][0, 0] < 4*W and (-Rm.T @ r[4]).ravel()[2] > 0

# Por etapas: sin distorsion -> k1 -> k1 y k2 (cada etapa parte de la anterior)
_, K0, rv0, tv0 = mejor
res = ajuste_lm(obj, img, K0[0, 0], W/2, H/2, rv0, tv0, False, False)
if not valido(res):
    raise SystemExit("La calibracion no converge. Revisa los puntos (algun cruce mal numerado?).")
if n >= 10:
    r1 = ajuste_lm(obj, img, res[1][0, 0], W/2, H/2, res[3], res[4], True, False)
    if valido(r1):
        res = r1
if USAR_K2:
    if n >= 20:
        r2 = ajuste_lm(obj, img, res[1][0, 0], W/2, H/2, res[3], res[4], True, True)
        if valido(r2):
            res = r2
        else:
            print("Aviso: con k2 no converge; se queda solo k1.")
    else:
        print("Aviso: --k2 necesita al menos 20 puntos; se estima solo k1.")
_, K, dist, rvec, tvec = res

proy, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
err = np.linalg.norm(proy.reshape(-1, 2) - img, axis=1)
R, _ = cv2.Rodrigues(rvec)
pos = (-R.T @ tvec).ravel()
if ESPEJO_Y:
    pos[1] *= -1     # volver a las coordenadas originales de Motive para mostrarla

print(f"\nError de reproyeccion: medio {err.mean():.1f} px, maximo {err.max():.1f} px")
for nm, e in sorted(zip(nombres, err), key=lambda t: -t[1])[:5]:
    print(f"   {nm:>12s}: {e:.1f} px")
print(f"Focal: {K[0,0]:.0f} px  (campo de vision horizontal {np.degrees(2*np.arctan(W/2/K[0,0])):.0f} deg)")
print(f"Distorsion k1: {dist.ravel()[0]:.3f}   k2: {dist.ravel()[1]:.3f}")
print(f"Posicion de la camara (mm, coordenadas de Motive): x={pos[0]:.0f}  y={pos[1]:.0f}  z={pos[2]:.0f}")

salida = ruta.replace("_puntos.csv", "") + "_calib.npz"
np.savez(salida, K=K, dist=dist, rvec=rvec, tvec=tvec, R=R, posicion=pos,
         espejo_y=ESPEJO_Y, W=W, H=H)
print("Guardado:", salida)
