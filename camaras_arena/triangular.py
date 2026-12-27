"""
Triangula en 3D los puntos de MediaPipe de dos camaras calibradas y los deja
en coordenadas de Motive (mm), con la base de tiempos de la camara A.

Uso:
  python triangular.py sesion_90_2d.csv inicio_90_calib.npz 30 ^
                       sesion_89_2d.csv inicio_89_calib.npz 25 ^
                       --desfase 32.0 --margen 3

  --desfase: segundos que hay que SUMAR al tiempo de A para obtener el de B
             (cam 90 = A, cam 89 = B: unos +32 s en la sesion del 23/12)
  --margen:  busca el mejor desfase en [desfase - margen, desfase + margen]

Salida: <A>_3d.csv con t_s y, para cada punto, X, Y, Z (mm) y error (px).
"""
import argparse, csv
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("csv_a"); ap.add_argument("calib_a"); ap.add_argument("fps_a", type=float)
ap.add_argument("csv_b"); ap.add_argument("calib_b"); ap.add_argument("fps_b", type=float)
ap.add_argument("--desfase", type=float, default=0.0)
ap.add_argument("--margen", type=float, default=3.0)
ap.add_argument("--vis_min", type=float, default=0.5)
a = ap.parse_args()

# Pares izquierda/derecha de MediaPipe (para corregir cambios de lado)
PARES = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
         (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
INV = np.arange(33)
for i, j in PARES:
    INV[i], INV[j] = j, i
CLAVE = [11, 12, 13, 14, 15, 16, 23, 24]      # hombros, codos, munecas, caderas

def cargar_2d(ruta):
    t, uv, vis = [], [], []
    with open(ruta) as f:
        for fila in csv.DictReader(f):
            t.append(float(fila["t_s"]))
            if fila["u0"] == "":
                uv.append(np.full((33, 2), np.nan)); vis.append(np.zeros(33))
            else:
                uv.append([(float(fila[f"u{k}"]), float(fila[f"v{k}"])) for k in range(33)])
                vis.append([float(fila[f"vis{k}"]) for k in range(33)])
    return np.array(t), np.array(uv, float), np.array(vis, float)

def cargar_calib(ruta):
    d = np.load(ruta)
    R = d["R"]; t = d["tvec"].reshape(3, 1)
    return d["K"], d["dist"], np.hstack([R, t]), bool(d["espejo_y"])

def normalizar(uv, K, dist):
    """pixeles -> coordenadas normalizadas sin distorsion (NaN se conserva)"""
    s = uv.shape
    p = uv.reshape(-1, 1, 2).astype(np.float64)
    ok = ~np.isnan(p[:, 0, 0])
    out = np.full_like(p, np.nan)
    if ok.any():
        out[ok] = cv2.undistortPoints(p[ok], K, dist)
    return out.reshape(s)

def interpolar(t_src, datos, t_q):
    """interpolacion lineal en el tiempo; NaN si falta alguno de los dos vecinos"""
    i = np.searchsorted(t_src, t_q) - 1
    valido = (i >= 0) & (i < len(t_src) - 1)
    i = np.clip(i, 0, len(t_src) - 2)
    w = ((t_q - t_src[i]) / (t_src[i+1] - t_src[i]))
    w = w.reshape((-1,) + (1,) * (datos.ndim - 1))
    out = datos[i] * (1 - w) + datos[i+1] * w
    out[~valido] = np.nan
    return out

def triangular(xa, xb, Pa, Pb):
    """DLT con dos vistas. xa, xb: (N,2) normalizadas. Devuelve (N,3)."""
    A = np.stack([xa[:, :1] * Pa[2] - Pa[0], xa[:, 1:] * Pa[2] - Pa[1],
                  xb[:, :1] * Pb[2] - Pb[0], xb[:, 1:] * Pb[2] - Pb[1]], axis=1)
    _, _, vt = np.linalg.svd(A)
    X = vt[:, -1, :]
    return X[:, :3] / X[:, 3:4]

def reproyectar(X, P, K, dist):
    R, t = P[:, :3], P[:, 3]
    rv, _ = cv2.Rodrigues(R)
    p, _ = cv2.projectPoints(X.reshape(-1, 1, 3), rv, t, K, dist)
    return p.reshape(-1, 2)

ta, uva, visa = cargar_2d(a.csv_a)
tb, uvb, visb = cargar_2d(a.csv_b)
Ka, da, Pa, espejo = cargar_calib(a.calib_a)
Kb, db, Pb, _ = cargar_calib(a.calib_b)
uva[visa < a.vis_min] = np.nan
uvb[visb < a.vis_min] = np.nan
na = normalizar(uva, Ka, da)                       # (Na,33,2)
nb = normalizar(uvb, Kb, db)
print(f"A: {len(ta)} fotogramas | B: {len(tb)} fotogramas")

def error_medio(desfase, idx, lado):
    """mediana del error de reproyeccion (px) en los puntos clave"""
    xb = interpolar(tb, nb, ta[idx] + desfase)
    if lado:
        xb = xb[:, INV]
    xa = na[idx][:, CLAVE].reshape(-1, 2)
    xb = xb[:, CLAVE].reshape(-1, 2)
    ok = ~(np.isnan(xa).any(1) | np.isnan(xb).any(1))
    if ok.sum() < 50:
        return np.inf
    X = triangular(xa[ok], xb[ok], Pa, Pb)
    ua = reproyectar(X, Pa, Ka, da)
    # error en pixeles de A
    uv_a = uva[idx][:, CLAVE].reshape(-1, 2)[ok]
    return np.median(np.linalg.norm(ua - uv_a, axis=1))

# 1) Buscar el desfase (con un fotograma de cada diez para ir rapido)
muestra = np.arange(0, len(ta), 10)
paso = 1.0 / (2 * max(a.fps_a, a.fps_b))
cands = np.arange(a.desfase - a.margen, a.desfase + a.margen + paso, paso)
errs = [min(error_medio(d, muestra, False), error_medio(d, muestra, True)) for d in cands]
mejor = cands[int(np.argmin(errs))]
fino = np.arange(mejor - paso, mejor + paso, paso / 10)
errs_f = [min(error_medio(d, muestra, False), error_medio(d, muestra, True)) for d in fino]
desfase = fino[int(np.argmin(errs_f))]
print(f"Desfase elegido: {desfase:+.3f} s  (error mediano {min(errs_f):.1f} px; "
      f"en los extremos del margen: {errs[0]:.1f} / {errs[-1]:.1f} px)")
if int(np.argmin(errs)) in (0, len(cands) - 1):
    print("AVISO: el minimo esta en el borde del margen; amplia --margen o revisa --desfase")

# 2) Triangular todos los fotogramas y puntos
todos = np.arange(len(ta))
xb_all = interpolar(tb, nb, ta + desfase)
X3 = np.full((len(ta), 33, 3), np.nan)
E = np.full((len(ta), 33), np.nan)
cambios = 0
for f in todos:
    xa = na[f]
    mejores = None
    for lado in (False, True):
        xb = xb_all[f][INV] if lado else xb_all[f]
        ok = ~(np.isnan(xa).any(1) | np.isnan(xb).any(1))
        if ok.sum() == 0:
            continue
        X = triangular(xa[ok], xb[ok], Pa, Pb)
        ea = np.linalg.norm(reproyectar(X, Pa, Ka, da) - uva[f][ok], axis=1)
        clave_ok = np.isin(np.where(ok)[0], CLAVE)
        m = np.median(ea[clave_ok]) if clave_ok.any() else np.median(ea)
        if mejores is None or m < mejores[0]:
            mejores = (m, lado, ok, X, ea)
    if mejores is None:
        continue
    _, lado, ok, X, ea = mejores
    cambios += lado
    X3[f, ok] = X
    E[f, ok] = ea

if espejo:
    X3[..., 1] *= -1          # volver a coordenadas de Motive

salida = a.csv_a.replace("_2d.csv", "") + "_3d.csv"
with open(salida, "w", newline="") as f:
    wr = csv.writer(f)
    cab = ["t_s"]
    for k in range(33):
        cab += [f"X{k}", f"Y{k}", f"Z{k}", f"err{k}"]
    wr.writerow(cab)
    for i in todos:
        fila = [f"{ta[i]:.4f}"]
        for k in range(33):
            if np.isnan(X3[i, k, 0]):
                fila += ["", "", "", ""]
            else:
                fila += [f"{X3[i,k,0]:.1f}", f"{X3[i,k,1]:.1f}", f"{X3[i,k,2]:.1f}", f"{E[i,k]:.1f}"]
        wr.writerow(fila)

validos = ~np.isnan(X3[:, CLAVE, 0]).any(1)
print(f"Fotogramas con todos los puntos clave: {validos.sum()} de {len(ta)} ({100*validos.mean():.1f} %)")
print(f"Error de reproyeccion mediano (puntos clave): {np.nanmedian(E[:, CLAVE]):.1f} px")
print(f"Fotogramas en que la camara B tenia izquierda/derecha cambiadas: {cambios}")
if validos.any():
    sh = np.nanmedian(np.linalg.norm(X3[validos, 11] - X3[validos, 12], axis=1))
    print(f"Comprobacion: anchura de hombros mediana {sh:.0f} mm")
print("Guardado:", salida)
