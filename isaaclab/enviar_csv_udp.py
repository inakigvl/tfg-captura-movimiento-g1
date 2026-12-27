"""Emisor de prueba: envia un CSV de angulos (radianes) por UDP como si fuera la captura en vivo.

No necesita Isaac Lab: vale cualquier Python 3 (solo libreria estandar).

Uso:
    python enviar_csv_udp.py C:\\ruta\\angulos.csv
    python enviar_csv_udp.py C:\\ruta\\angulos.csv --loop --puerto 5005

Respeta las marcas de tiempo del CSV (stamp_sec, stamp_nanosec) para enviar en tiempo real.
Formato de cada paquete: {"joints": {"<nombre>_joint": <radianes>, ...}}
"""

import argparse
import csv
import json
import socket
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--puerto", type=int, default=5005)
    p.add_argument("--loop", action="store_true")
    p.add_argument("--espera", type=float, default=0.0, help="Segundos antes de empezar.")
    args = p.parse_args()

    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        lector = csv.reader(f)
        cab = next(lector)
        filas = [r for r in lector if r]

    i_s, i_n = cab.index("stamp_sec"), cab.index("stamp_nanosec")
    cols = [(i, c) for i, c in enumerate(cab) if c not in ("stamp_sec", "stamp_nanosec")]
    t = [float(r[i_s]) + float(r[i_n]) * 1e-9 for r in filas]
    t = [x - t[0] for x in t]

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    destino = ("127.0.0.1", args.puerto)
    print(f"Enviando {len(filas)} filas ({t[-1]:.1f} s) a {destino}. Ctrl+C para parar.")

    if args.espera > 0:
        time.sleep(args.espera)

    try:
        while True:
            t0 = time.perf_counter()
            for r, ti in zip(filas, t):
                pausa = ti - (time.perf_counter() - t0)
                if pausa > 0:
                    time.sleep(pausa)
                msg = {"joints": {c: float(r[i]) for i, c in cols}}
                sock.sendto(json.dumps(msg).encode("utf-8"), destino)
            if not args.loop:
                break
        print("Terminado.")
    except KeyboardInterrupt:
        print("Parado.")


if __name__ == "__main__":
    main()
