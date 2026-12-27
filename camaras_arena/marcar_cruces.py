"""
Marca los cruces de juntas SIN tener que escribir su posicion.

Antes: marca los globos y el tubo con marcar_puntos.py (puedes pulsar Esc
justo despues del tubo). Eso crea, por ejemplo, inicio_usb_puntos.csv.
Si ya hay cruces marcados en el CSV, tambien se usan.

Uso:  python marcar_cruces.py inicio_usb.png

El script calcula donde deberia estar cada cruce y te ensena una ampliacion
de esa zona, con un circulo verde en la posicion prevista. Tu solo haces clic
en el centro del cruce REAL.
  clic = guardar   s = saltar este cruce   Esc = terminar
Si el cruce real no sale en la ampliacion, haz clic cerca de el en la ventana
"general": la ampliacion se recentra ahi y ya puedes hacer clic en el cruce.

Despues de cada clic vuelve a ajustar la camara (incluida la distorsion de
gran angular), asi que las predicciones mejoran segun marcas. Empieza por los
zona marcada y se va abriendo hacia los bordes.
El CSV se guarda despues de cada clic.
"""
import sys, csv
import numpy as np
import cv2

MARCADORES = {
    "1038": (-1410.2, -2338.5,  61.5),
    "1039": (-1722.6,  -120.8,  71.4),
    "1040": (  184.9,  -743.9,  -8.7),
    "1044": ( 1772.4,   837.0, -71.5),
    "1045_punta": (-411.0, 2100.1, 869.5),
}
CUADRICULA = {"1038": (1, 2), "1039": (2, 0), "1040": (0, 0), "1044": (-1, -2)}
ZOOM, RADIO = 4, 80
V_MIN = 300          # ignora la parte alta de la imagen (paredes, cerchas)
MARGEN = 30          # px desde el borde de la imagen
ALCANCE = 220       # px: hasta donde fiarse de la prediccion
BRILLO_MIN = 90      # el suelo es claro; las cortinas, oscuras

ruta = sys.argv[1]
ruta_csv = ruta.rsplit(".", 1)[0] + "_puntos.csv"
img = cv2.imread(ruta)
if img is None:
    raise SystemExit(f"No se puede abrir {ruta}")
H, W = img.shape[:2]
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

filas = list(csv.DictReader(open(ruta_csv)))

# Cuadricula en coordenadas de OptiTrack; Y invertida (mano derecha)
A = np.array([[1, i, j] for (i, j) in CUADRICULA.values()], float)
B = np.array([MARCADORES[k] for k in CUADRICULA], float)
(O, c, r), *_ = np.linalg.lstsq(A, B, rcond=None)

def espejo(p):
    p = np.array(p, float).copy(); p[..., 1] *= -1; return p

def punto_3d(fl):
    if fl["punto"] == "cruce":
        return espejo(O + float(fl["col"])*c + float(fl["fila"])*r)
    return espejo(MARCADORES[fl["punto"]])

def guardar():
    with open(ruta_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["punto", "col", "fila", "u_px", "v_px"])
        for fl in filas:
            wr.writerow([fl["punto"], fl["col"], fl["fila"], fl["u_px"], fl["v_px"]])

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


def ajustar():
    """Camara a partir de todos los puntos marcados hasta ahora."""
    P = np.array([punto_3d(f) for f in filas])
    I = np.array([(float(f["u_px"]), float(f["v_px"])) for f in filas])
    mejor = None
    for f0 in np.linspace(0.25, 1.6, 55) * W:
        K = np.array([[f0, 0, W/2], [0, f0, H/2], [0, 0, 1]])
        for metodo in (cv2.SOLVEPNP_ITERATIVE, cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):
            try:
                ok, rv, tv = cv2.solvePnP(P, I, K, None, flags=metodo)
            except cv2.error:
                continue
            if not ok:
                continue
            R, _ = cv2.Rodrigues(rv)
            if ((R @ P.T + tv).T[:, 2] <= 0).any() or (-R.T @ tv).ravel()[2] <= 0:
                continue
            pr, _ = cv2.projectPoints(P, rv, tv, K, None)
            e = np.linalg.norm(pr.reshape(-1, 2) - I, axis=1).mean()
            if mejor is None or e < mejor[0]:
                mejor = (e, K, np.zeros(5), rv, tv)
    e, K, d, rv, tv = mejor
    n = len(P)
    if n >= 8:   # con suficientes puntos, estimar tambien la distorsion
        r = ajuste_lm(P, I, K[0, 0], W/2, H/2, rv, tv, True, n >= 15)
        Rr, _ = cv2.Rodrigues(r[3])
        if np.isfinite(r[0]) and r[0] < e and 0.15*W < r[1][0, 0] < 4*W \
                and (-Rr.T @ r[4]).ravel()[2] > 0:
            e, K, d, rv, tv = r
    return e, K, d, rv, tv

def candidatos(K, d, rv, tv):
    R, _ = cv2.Rodrigues(rv)
    hechos = {(float(f["col"]), float(f["fila"])) for f in filas if f["punto"] == "cruce"}
    hechos |= {(float(i), float(j)) for k, (i, j) in CUADRICULA.items()
               if any(f["punto"] == k for f in filas)}
    out = []
    for i in range(-8, 9):
        for j in range(-8, 9):
            if (float(i), float(j)) in hechos or (i, j) in saltados:
                continue
            X = espejo(O + i*c + j*r)
            if (R @ X + tv.ravel())[2] <= 0:
                continue
            p, _ = cv2.projectPoints(X.reshape(1, 3), rv, tv, K, d)
            u, v = p.ravel()
            if MARGEN < u < W-MARGEN and V_MIN < v < H-MARGEN:
                # descartar los que caen en zonas oscuras (cortinas): fuera del suelo
                zona = gris[int(v)-12:int(v)+13, int(u)-12:int(u)+13]
                if zona.size and zona.mean() > BRILLO_MIN:
                    out.append((i, j, u, v))
    return out

clic, clic_gen = None, None
def al_clic(ev, x, y, fl, pa):
    global clic
    if ev == cv2.EVENT_LBUTTONDOWN:
        clic = (x, y)
def al_clic_general(ev, x, y, fl, pa):
    global clic_gen
    if ev == cv2.EVENT_LBUTTONDOWN:
        clic_gen = (x / vista_esc, y / vista_esc)

def ampliacion(u, v):
    u, v = min(max(u, 0), W-1), min(max(v, 0), H-1)
    x0, y0 = int(max(u-RADIO, 0)), int(max(v-RADIO, 0))
    x1, y1 = int(min(u+RADIO, W)), int(min(v+RADIO, H))
    det = cv2.resize(img[y0:y1, x0:x1], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    return x0, y0, det

saltados = set()
vista_esc = 1280 / W
nuevos = 0
while True:
    e, K, d, rv, tv = ajustar()
    cand = candidatos(K, d, rv, tv)
    if not cand:
        print("No quedan cruces dentro de la imagen.")
        break
    # Abrirse hacia fuera: de los candidatos a menos de ALCANCE px de algun punto
    # marcado (prediccion fiable), el que mas lejos queda de todos ellos.
    I = np.array([(float(f["u_px"]), float(f["v_px"])) for f in filas])
    dist_min = np.array([np.min(np.hypot(I[:, 0]-u, I[:, 1]-v)) for (_, _, u, v) in cand])
    cerca = np.where(dist_min < ALCANCE)[0]
    k = cerca[np.argmax(dist_min[cerca])] if len(cerca) else int(np.argmin(dist_min))
    i, j, u, v = cand[k]

    vista = cv2.resize(img, None, fx=vista_esc, fy=vista_esc)
    for (uu, vv) in I:
        cv2.circle(vista, (int(uu*vista_esc), int(vv*vista_esc)), 5, (0, 0, 255), -1)
    cv2.circle(vista, (int(u*vista_esc), int(v*vista_esc)), 14, (0, 255, 0), 2)
    cv2.putText(vista, f"Cruce ({i},{j})  marcados: {len(filas)}  ajuste: {e:.1f} px  "
                f"k1={d.ravel()[0]:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("general", vista)
    cv2.setMouseCallback("general", al_clic_general)

    x0, y0, det = ampliacion(u, v)
    cv2.circle(det, (int((u-x0)*ZOOM), int((v-y0)*ZOOM)), 10, (0, 255, 0), 2)
    cv2.putText(det, "Clic en el centro del cruce real (s = saltar, Esc = fin)",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.imshow("detalle", det)
    cv2.setMouseCallback("detalle", al_clic)

    clic, clic_gen, accion = None, None, None
    while clic is None and accion is None:
        if clic_gen is not None:      # recentrar la ampliacion donde se pincho
            x0, y0, det = ampliacion(*clic_gen)
            cv2.putText(det, f"Cruce ({i},{j}): clic en el centro del cruce real",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.imshow("detalle", det)
            clic_gen = None
        k = cv2.waitKey(20) & 0xFF
        if k == ord("s"):
            accion = "saltar"
        elif k == 27:
            accion = "fin"
    if accion == "fin":
        break
    if accion == "saltar":
        saltados.add((i, j))
        continue
    pu, pv = x0 + clic[0]/ZOOM, y0 + clic[1]/ZOOM
    filas.append({"punto": "cruce", "col": i, "fila": j, "u_px": f"{pu:.1f}", "v_px": f"{pv:.1f}"})
    nuevos += 1
    guardar()
    print(f"  ({i},{j}): ({pu:.1f}, {pv:.1f})   [prevision a {np.hypot(pu-u, pv-v):.0f} px]")

cv2.destroyAllWindows()
guardar()
print(f"{nuevos} cruces nuevos. Guardado en {ruta_csv}")
