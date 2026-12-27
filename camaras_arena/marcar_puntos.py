"""
Marca en una imagen de una camara AVer los puntos de calibracion:
  1) los globos y el tubo (marcadores de OptiTrack del 23/12)
  2) todos los cruces de juntas que quieras, indicando su posicion en la cuadricula

Uso:  python marcar_puntos.py inicio_90.png

Cuadricula (baldosas de 1 m), con el globo 1040 como (0, 0):
  1038 = (+1, +2)   1039 = (+2, 0)   1040 = (0, 0)   1044 = (-1, -2)
  Primer numero (columna): hacia el 1039.  Segundo (fila): hacia el 1038.

Teclas: clic = marcar   s = saltar punto   Esc = terminar y guardar
"""
import sys, csv, cv2

ruta = sys.argv[1]
FIJOS = ["1038", "1039", "1040", "1044", "1045_punta"]
ANCHO_VISTA = 1280
ZOOM = 4
RADIO = 60

img = cv2.imread(ruta)
if img is None:
    raise SystemExit(f"No se puede abrir {ruta}")
h, w = img.shape[:2]
esc = ANCHO_VISTA / w
resultado = []          # (nombre, i, j, u, v)
clic = None

def al_clic(evento, x, y, flags, param):
    global clic
    if evento == cv2.EVENT_LBUTTONDOWN:
        clic = (x, y)

def esperar_clic():
    global clic
    clic = None
    while clic is None:
        k = cv2.waitKey(20) & 0xFF
        if k == ord("s"):
            return "saltar"
        if k == 27:
            return "fin"
    return clic

def dibujar_vista(texto):
    vista = cv2.resize(img, None, fx=esc, fy=esc)
    for nombre, i, j, u, v in resultado:
        p = (int(u*esc), int(v*esc))
        cv2.circle(vista, p, 6, (0, 0, 255), 2)
        etiqueta = nombre if nombre != "cruce" else f"({i:g},{j:g})"
        cv2.putText(vista, etiqueta, (p[0]+8, p[1]-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(vista, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("imagen", vista)
    cv2.setMouseCallback("imagen", al_clic)

def marcar(texto):
    """Devuelve (u, v) en pixeles de la imagen original, 'saltar' o 'fin'."""
    dibujar_vista(texto)
    c = esperar_clic()
    if isinstance(c, str):
        return c
    cx, cy = int(c[0]/esc), int(c[1]/esc)
    x0, y0 = max(cx-RADIO, 0), max(cy-RADIO, 0)
    x1, y1 = min(cx+RADIO, w), min(cy+RADIO, h)
    detalle = cv2.resize(img[y0:y1, x0:x1], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    cv2.putText(detalle, "Afina el punto", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("detalle", detalle)
    cv2.setMouseCallback("detalle", al_clic)
    c2 = esperar_clic()
    cv2.destroyWindow("detalle")
    if isinstance(c2, str):
        return c2
    return (x0 + c2[0]/ZOOM, y0 + c2[1]/ZOOM)

# 1) Globos y tubo
for nombre in FIJOS:
    r = marcar(f"Clic en {nombre}  (s = saltar, Esc = terminar)")
    if r == "fin":
        break
    if r == "saltar":
        print(nombre, "saltado"); continue
    resultado.append((nombre, "", "", r[0], r[1]))
    print(f"{nombre}: ({r[0]:.1f}, {r[1]:.1f})")

# 2) Cruces de juntas
print("\nAhora los cruces de juntas. Tras cada clic, escribe aqui su posicion 'columna,fila' (p. ej. 1,-1).")
print("Pulsa Esc en la imagen para terminar.")
while True:
    r = marcar("Clic en un cruce de juntas  (Esc = terminar)")
    if r == "fin":
        break
    if r == "saltar":
        continue
    texto = input("  Posicion en la cuadricula (columna,fila), vacio para descartar: ").strip()
    if not texto:
        continue
    try:
        i, j = [float(x) for x in texto.replace(" ", "").split(",")]
    except ValueError:
        print("  Formato no valido, descartado"); continue
    resultado.append(("cruce", i, j, r[0], r[1]))
    print(f"  cruce ({i:g},{j:g}): ({r[0]:.1f}, {r[1]:.1f})")

cv2.destroyAllWindows()
salida = ruta.rsplit(".", 1)[0] + "_puntos.csv"
with open(salida, "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["punto", "col", "fila", "u_px", "v_px"])
    for nombre, i, j, u, v in resultado:
        wr.writerow([nombre, i, j, f"{u:.1f}", f"{v:.1f}"])
print(f"\nGuardado: {salida}  ({len(resultado)} puntos)")
