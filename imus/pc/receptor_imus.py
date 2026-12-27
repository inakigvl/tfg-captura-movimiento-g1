"""
Receptor de las IMUs (protocolo v2) en el PC.

Lee de la central las lineas
    id,seq,t_rx_us,t_muestra_us,qw,qx,qy,qz,cal,bateria_mV,flags
y cada 2 s muestra por nodo:
    frecuencia, perdidas, irregularidad del muestreo, latencia nodo->central,
    bateria, calibracion, si esta sincronizado y si se ha caido.

Opcional: --guardar CSV, --udp ip:puerto para reenviar los cuaterniones en JSON.
--simular N genera N nodos falsos (uno de ellos se "cae" a los 6 s) para probar sin hardware.

Uso:
    python receptor_imus.py --puerto COM6
    python receptor_imus.py --simular 9
"""

import argparse
import csv
import json
import math
import socket
import time
from collections import defaultdict, deque

import numpy as np

FLAG_SINCRONIZADO = 0x01
FLAG_BATERIA = 0x02
BATERIA_BAJA_MV = 3500      # aviso orientativo para una LiPo de 1 celda; ajusta a tu bateria
TIEMPO_CAIDO_S = 0.5


# ------------------------------------------------------------------ fuentes
def fuente_serie(puerto, baudios):
    import serial
    ser = serial.Serial(puerto, baudios, timeout=0.2)
    print(f"[serie] Abierto {puerto} a {baudios} baudios")
    while True:
        linea = ser.readline().decode(errors="ignore").strip()
        if linea.startswith("#"):
            print(linea)
            continue
        yield linea  # puede ser "" si no llega nada (permite detectar nodos caidos)


def fuente_simulada(n_nodos, hz=100.0, perdida=0.01):
    rng = np.random.default_rng(0)
    seq = [0] * n_nodos
    t0 = time.perf_counter()
    siguiente = t0
    while True:
        siguiente += 1.0 / hz
        espera = siguiente - time.perf_counter()
        if espera > 0:
            time.sleep(espera)
        t = time.perf_counter() - t0
        for i in range(n_nodos):
            seq[i] = (seq[i] + 1) % 65536
            if i == n_nodos - 1 and n_nodos > 1 and 6.0 < t < 9.0:
                continue                                   # el ultimo nodo se cae 3 s
            if rng.random() < perdida:
                continue
            ang = 0.5 * math.sin(2 * math.pi * 0.2 * t + i)
            eje = np.array([math.cos(i), math.sin(i), 0.3]); eje /= np.linalg.norm(eje)
            w, (x, y, z) = math.cos(ang / 2), math.sin(ang / 2) * eje
            t_muestra = int(t * 1e6)
            t_rx = t_muestra + int(abs(rng.normal(2500, 800)))  # ~2,5 ms de latencia simulada
            bat = int(4100 - 40 * t - 150 * i)
            yield f"{i},{seq[i]},{t_rx},{t_muestra},{w:.4f},{x:.4f},{y:.4f},{z:.4f},255,{bat},3"


# ------------------------------------------------------------------ estado por nodo
class EstadoNodo:
    def __init__(self):
        self.ultimo_seq = None
        self.recibidos = 0
        self.perdidos = 0
        self.t_muestras = deque(maxlen=400)
        self.latencias_ms = deque(maxlen=400)
        self.ultima_llegada_pc = 0.0
        self.q = None
        self.cal = 0
        self.bateria = 0
        self.flags = 0

    def nuevo(self, seq, t_rx, t_mu, q, cal, bat, flags):
        if self.ultimo_seq is not None:
            salto = (seq - self.ultimo_seq) % 65536
            if 1 < salto < 1000:
                self.perdidos += salto - 1
        self.ultimo_seq = seq
        self.recibidos += 1
        self.t_muestras.append(t_mu)
        if flags & FLAG_SINCRONIZADO:
            self.latencias_ms.append(((t_rx - t_mu) & 0xFFFFFFFF) / 1000.0)  # resta con desbordamiento de 32 bits
        self.ultima_llegada_pc = time.time()
        self.q, self.cal, self.bateria, self.flags = q, cal, bat, flags


def texto_cal(cal):
    return f"S{(cal >> 6) & 3}G{(cal >> 4) & 3}A{(cal >> 2) & 3}M{cal & 3}"


def informe(nodos):
    ahora = time.time()
    print(f"\n--- {time.strftime('%H:%M:%S')} ---")
    print(" nodo | estado | Hz    | perdidos | muestreo (ms)  | latencia (ms) | bateria  | calib.  ")
    for i in sorted(nodos):
        n = nodos[i]
        caido = ahora - n.ultima_llegada_pc > TIEMPO_CAIDO_S
        t = np.array(n.t_muestras, dtype=np.int64)
        dt = np.diff(t) / 1000.0 if len(t) > 2 else np.array([])
        dt = dt[(dt > 0) & (dt < 1000)]
        hz = 1000.0 / dt.mean() if len(dt) else 0.0
        muestreo = f"{dt.mean():5.2f}±{dt.std():4.2f}" if len(dt) else "     -"
        lat = np.array(n.latencias_ms)
        lat = lat[lat < 1000]
        latencia = f"{lat.mean():5.2f}±{lat.std():4.2f}" if len(lat) else ("  sin sinc." if not n.flags & FLAG_SINCRONIZADO else "     -")
        total = n.recibidos + n.perdidos
        pct = 100.0 * n.perdidos / total if total else 0.0
        if n.flags & FLAG_BATERIA:
            bat = f"{n.bateria / 1000:4.2f} V" + (" BAJA" if n.bateria < BATERIA_BAJA_MV else "")
        else:
            bat = "   -"
        estado = "CAIDO " if caido else "  ok  "
        print(f"  {i:3d} | {estado} | {hz:5.1f} | {pct:6.2f} % | {muestreo:>14} | {latencia:>13} | {bat:<8} | {texto_cal(n.cal)}")

    activos = [n for n in nodos.values() if ahora - n.ultima_llegada_pc <= TIEMPO_CAIDO_S and n.t_muestras]
    if len(activos) > 1:
        ult = [n.t_muestras[-1] for n in activos]
        print(f" Desfase entre las ultimas muestras de los nodos activos: {(max(ult) - min(ult)) / 1000:.1f} ms")


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser(description="Receptor de IMUs por ESP-NOW (protocolo v2)")
    ap.add_argument("--puerto", default="COM6")
    ap.add_argument("--baudios", type=int, default=921600)
    ap.add_argument("--simular", type=int, default=0)
    ap.add_argument("--guardar", default=None)
    ap.add_argument("--udp", default=None, help="ip:puerto, p. ej. 127.0.0.1:5006")
    ap.add_argument("--intervalo", type=float, default=2.0)
    args = ap.parse_args()

    fuente = fuente_simulada(args.simular) if args.simular > 0 else fuente_serie(args.puerto, args.baudios)
    nodos = defaultdict(EstadoNodo)

    f_csv = writer = None
    if args.guardar:
        f_csv = open(args.guardar, "w", newline="", encoding="utf-8")
        writer = csv.writer(f_csv)
        writer.writerow(["t_pc", "id", "seq", "t_rx_us", "t_muestra_us", "qw", "qx", "qy", "qz", "cal", "bateria_mV", "flags"])

    sock = destino = None
    if args.udp:
        ip, puerto = args.udp.split(":")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        destino = (ip, int(puerto))

    t_informe = time.time()
    t_udp = 0.0
    try:
        for linea in fuente:
            partes = linea.split(",") if linea else []
            if len(partes) == 11:
                try:
                    i, seq, t_rx, t_mu = (int(v) for v in partes[:4])
                    q = [float(v) for v in partes[4:8]]
                    cal, bat, flags = (int(v) for v in partes[8:11])
                    nodos[i].nuevo(seq, t_rx, t_mu, q, cal, bat, flags)
                    if writer:
                        writer.writerow([f"{time.time():.4f}", *partes])
                except ValueError:
                    pass

            ahora = time.time()
            if sock and ahora - t_udp >= 0.01:
                vivos = {str(k): n.q for k, n in nodos.items()
                         if n.q and ahora - n.ultima_llegada_pc <= TIEMPO_CAIDO_S}
                sock.sendto(json.dumps({"t": ahora, "imus": vivos}).encode("utf-8"), destino)
                t_udp = ahora

            if ahora - t_informe >= args.intervalo:
                informe(nodos)
                t_informe = ahora
    except KeyboardInterrupt:
        pass
    finally:
        if f_csv:
            f_csv.close()
        print("\nFin.")


if __name__ == "__main__":
    main()
