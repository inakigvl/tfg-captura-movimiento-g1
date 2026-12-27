#!/usr/bin/env python3
"""Pone nombre a los marcadores sueltos de una toma y los sigue frame a frame.

Parte de un frame en el que ya se sabe cuál es cada marcador (la "semilla") y
sigue cada uno hacia delante y hacia atrás: en cada frame elige el punto más
cercano a donde se espera que esté (posición + velocidad) y descarta los que
romperían la longitud de un segmento (brazo, antebrazo, muslo...). Así no se
confunde con los puntos de más (reflejos) ni cuando un marcador se pierde.

Entrada: <toma>/marcadores_todos.csv (lo genera ver_captura.py).
Salida:  <toma>/marcadores_etiquetados.csv, una fila por frame:
         frame, t, <marcador>_x, <marcador>_y, <marcador>_z, ...  (vacío = no visto)

Uso:
  python3 etiquetar_marcadores.py prueba_02
  python3 etiquetar_marcadores.py prueba_02 --invertir-lados   # si izquierda/derecha salen al revés

La semilla por defecto es la de prueba_02 (frame 361). Para otra toma, busca un
frame con los 10 marcadores visibles, identifícalos y cambia SEMILLA o pásalo con
--semilla-json (un JSON {"frame": N, "marcadores": {"nombre": [x, y, z], ...}}).
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

# Frame 361 de prueba_02 (t = 3,00 s). Lado A = izquierda, lado B = derecha,
# suponiendo que la persona miraba hacia -x (ver --invertir-lados).
SEMILLA = {
    'frame': 361,
    'marcadores': {
        'hombro_izq': (0.58696, -3.32199, 1.47154),
        'codo_izq': (0.48899, -3.57383, 1.34688),
        'mano_izq': (0.23937, -3.59895, 1.46446),
        'hombro_der': (0.72859, -2.93822, 1.38981),
        'codo_der': (0.88459, -2.87246, 1.15359),
        'mano_der': (0.81534, -2.74741, 0.91672),
        'cadera_izq': (0.59368, -3.30891, 0.97564),
        'rodilla_izq': (0.49495, -3.36424, 0.55472),
        'rodilla_der': (0.56217, -3.01967, 0.51326),
        'pie_der': (0.71645, -2.95705, 0.24452),
    },
}

# Segmentos de longitud fija (hueso) que se usan para descartar puntos falsos
SEGMENTOS = [
    ('hombro_izq', 'codo_izq'), ('codo_izq', 'mano_izq'),
    ('hombro_der', 'codo_der'), ('codo_der', 'mano_der'),
    ('hombro_izq', 'hombro_der'),
    ('hombro_izq', 'cadera_izq'), ('cadera_izq', 'rodilla_izq'),
    ('rodilla_der', 'pie_der'),
]

DUPLICADO = 0.005       # m: puntos más cercanos que esto en un frame se tratan como uno
PUERTA_BASE = 0.04      # m: distancia máxima a la posición prevista con el marcador recién visto
PUERTA_POR_FRAME = 0.01  # m que se suman por cada frame que lleva sin verse
PUERTA_MAX = 0.30       # m
TOLERANCIA_SEGMENTO = 0.12  # m que puede variar la longitud de un segmento (marcadores sobre la piel)
TOLERANCIA_ESPECIAL = {}  # p. ej. {('hombro_izq', 'hombro_der'): 0.20}
# Segmentos que no se usan para soltar marcadores ya asignados (validar): el marcador
# del hombro se desplaza al levantar el brazo y la distancia entre hombros varía
SIN_VALIDAR = {('hombro_izq', 'hombro_der')}
FRAMES_CON_VELOCIDAD = 12   # tras tantos frames sin verse, se deja de extrapolar
PUERTA_RECUPERAR = 1.00     # m: hasta dónde se busca un marcador perdido junto a sus vecinos
RADIO_EXCLUSION = 0.10      # m: un punto tan cerca de donde se espera otro marcador no se reasigna


def tol(seg):
    return TOLERANCIA_ESPECIAL.get(seg, TOLERANCIA_SEGMENTO)


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def leer_csv(ruta):
    frames = defaultdict(list)
    tiempos = {}
    with open(ruta) as f:
        for fila in csv.DictReader(f):
            i = int(fila['frame'])
            q = (float(fila['x']), float(fila['y']), float(fila['z']))
            # Motive a veces manda el mismo marcador dos veces: quitar duplicados
            if all(dist(q, o) > DUPLICADO for o in frames[i]):
                frames[i].append(q)
            tiempos[i] = float(fila['t'])
    if not frames:
        sys.exit(f'{ruta} está vacío')
    n = max(frames) + 1
    return [frames.get(i, []) for i in range(n)], [tiempos.get(i, math.nan) for i in range(n)]


def asignar(pts, previstos, puertas, longitudes, fijados):
    """Asignación voraz por distancia, con puerta y comprobación de segmentos.

    previstos: {nombre: (x,y,z)} donde se espera cada marcador.
    fijados: {nombre: (x,y,z)} ya asignados en este frame (para comprobar segmentos).
    Devuelve {nombre: índice de punto}.
    """
    candidatos = []
    for nombre, p in previstos.items():
        for j, q in enumerate(pts):
            d = dist(p, q)
            if d <= puertas[nombre]:
                candidatos.append((d, nombre, j))
    candidatos.sort()
    usados_n, usados_p, res = set(), set(), {}
    for d, nombre, j in candidatos:
        if nombre in usados_n or j in usados_p:
            continue
        q = pts[j]
        ok = True
        for (a, b), l0 in longitudes.items():
            otro = b if a == nombre else a if b == nombre else None
            if otro is None:
                continue
            po = fijados.get(otro)
            if po is None and otro in res:
                po = pts[res[otro]]
            if po is not None and abs(dist(q, po) - l0) > tol((a, b)):
                ok = False
                break
        if ok:
            res[nombre] = j
            usados_n.add(nombre)
            usados_p.add(j)
    return res


def validar(pts, res, previstos, longitudes):
    """Quita asignaciones que rompen algún segmento con TODOS los vecinos ya asignados.

    Mientras haya un segmento roto, se suelta el extremo que está más lejos de
    donde se le esperaba (el menos fiable). Evita que dos marcadores se queden
    intercambiados (por ejemplo, las dos rodillas).
    """
    while True:
        rotos = [(a, b) for (a, b), l0 in longitudes.items()
                 if (a, b) not in SIN_VALIDAR and a in res and b in res
                 and abs(dist(pts[res[a]], pts[res[b]]) - l0) > tol((a, b))]
        if not rotos:
            return
        a, b = rotos[0]
        da = dist(pts[res[a]], previstos[a])
        db = dist(pts[res[b]], previstos[b])
        del res[a if da > db else b]


def recuperar(pts, res, estado, previstos, longitudes):
    """Recupera marcadores perdidos usando a sus vecinos ya encontrados en este frame.

    Un marcador que reaparece lejos de donde se le esperaba se acepta si está a la
    longitud de su segmento de TODOS los vecinos encontrados (al menos uno).
    """
    for _ in range(2):  # dos vueltas: lo recuperado ayuda a recuperar a su vecino
        libres = [j for j in range(len(pts)) if j not in res.values()]
        for n, e in estado.items():
            if n in res or e['perdido'] == 0 or not libres:
                continue
            vecinos = []
            for (a, b), l0 in longitudes.items():
                otro = b if a == n else a if b == n else None
                if otro is not None and otro in res:
                    vecinos.append((pts[res[otro]], l0, tol((a, b))))
            if not vecinos:
                continue
            mejor = None
            for j in libres:
                q = pts[j]
                errores = [abs(dist(q, pv) - l0) for pv, l0, t in vecinos]
                # No robar un punto que probablemente es otro marcador perdido hace poco
                if any(o != n and o not in res and estado[o]['perdido'] < 120
                       and dist(q, previstos[o]) < RADIO_EXCLUSION for o in estado):
                    continue
                if all(e <= t for e, (_, _, t) in zip(errores, vecinos)):
                    d = dist(q, previstos[n])
                    if d > PUERTA_RECUPERAR:
                        continue
                    # Manda que encaje con el segmento; la cercanía a la última
                    # posición conocida solo desempata (puede llevar tiempo perdido)
                    nota = sum(errores) / len(errores) + 0.05 * d
                    if mejor is None or nota < mejor[0]:
                        mejor = (nota, j)
            if mejor:
                res[n] = mejor[1]
                libres.remove(mejor[1])


ORDEN_SOLVER = ['hombro_izq', 'codo_izq', 'mano_izq', 'cadera_izq', 'rodilla_izq',
                'hombro_der', 'codo_der', 'mano_der', 'rodilla_der', 'pie_der']
REVISAR_CADA = 6        # frames entre revisiones globales de la asignación
COSTE_AUSENTE = 0.25    # coste de dejar un marcador sin asignar
MARGEN_CAMBIO = 0.05    # la revisión solo cambia la asignación si mejora al menos esto


def coste(asig, pts, longitudes, previstos, estado):
    """Coste de una asignación {nombre: índice o None}: segmentos, continuidad y postura."""
    c = 0.0
    for (a, b), l0 in longitudes.items():
        ja, jb = asig.get(a), asig.get(b)
        if ja is not None and jb is not None:
            e = abs(dist(pts[ja], pts[jb]) - l0)
            if e > tol((a, b)):
                return math.inf
            c += e
    for n, j in asig.items():
        if j is None:
            c += COSTE_AUSENTE
        elif estado[n]['perdido'] < 60:
            c += 0.5 * min(dist(pts[j], previstos[n]), 0.4)
    # Postura: si alguien está de pie (algún punto por encima de 1,2 m)
    if pts and max(q[2] for q in pts) > 1.2:
        z = {n: pts[j][2] for n, j in asig.items() if j is not None}
        hombros = [z[n] for n in ('hombro_izq', 'hombro_der') if n in z]
        if 'cadera_izq' in z and hombros and z['cadera_izq'] > max(hombros):
            c += 1.0
        for r in ('rodilla_izq', 'rodilla_der'):
            if r in z and 'cadera_izq' in z and z[r] > z['cadera_izq']:
                c += 1.0
            if r in z and z[r] > 0.85:
                c += 0.5
        if 'pie_der' in z and 'rodilla_der' in z and z['pie_der'] > z['rodilla_der']:
            c += 1.0
        for h in hombros:
            if h < 1.0:
                c += 0.5
    return c


def resolver(pts, longitudes, previstos, estado):
    """Mejor asignación global del frame (búsqueda con poda por segmentos)."""
    max_ausentes = max(0, len(ORDEN_SOLVER) - len(pts)) + 1
    mejor = [math.inf, None]
    vecinos = {n: [] for n in ORDEN_SOLVER}
    for (a, b), l0 in longitudes.items():
        vecinos[a].append((b, l0, tol((a, b))))
        vecinos[b].append((a, l0, tol((a, b))))

    def parcial(asig):
        c = 0.0
        for n, j in asig.items():
            if j is None:
                c += COSTE_AUSENTE
            elif estado[n]['perdido'] < 60:
                c += 0.5 * min(dist(pts[j], previstos[n]), 0.4)
        return c

    def paso(k, asig, usados, ausentes):
        if parcial(asig) >= mejor[0]:
            return
        if k == len(ORDEN_SOLVER):
            c = coste(asig, pts, longitudes, previstos, estado)
            if c < mejor[0]:
                mejor[0], mejor[1] = c, dict(asig)
            return
        n = ORDEN_SOLVER[k]
        opciones = []
        for j, q in enumerate(pts):
            if j in usados:
                continue
            ok = True
            for o, l0, t in vecinos[n]:
                jo = asig.get(o)
                if jo is not None and abs(dist(q, pts[jo]) - l0) > t:
                    ok = False
                    break
            if ok:
                opciones.append((dist(q, previstos[n]), j))
        opciones.sort()
        for _, j in opciones:
            asig[n] = j
            usados.add(j)
            paso(k + 1, asig, usados, ausentes)
            usados.discard(j)
        if ausentes < max_ausentes:
            asig[n] = None
            paso(k + 1, asig, usados, ausentes + 1)
        asig.pop(n, None)

    paso(0, {}, set(), 0)
    return mejor[0], mejor[1]


def seguir(frames, inicio, sentido, estado0, longitudes):
    """Sigue los marcadores desde `inicio` (excluido) en `sentido` (+1 o -1)."""
    estado = {n: {'p': p, 'v': (0.0, 0.0, 0.0), 'perdido': 0} for n, p in estado0.items()}
    salida = {}
    i = inicio + sentido
    while 0 <= i < len(frames):
        pts = frames[i]
        previstos, puertas = {}, {}
        for n, e in estado.items():
            k = e['perdido'] + 1
            if e['perdido'] < FRAMES_CON_VELOCIDAD:
                previstos[n] = tuple(p + v * k for p, v in zip(e['p'], e['v']))
            else:
                previstos[n] = e['p']
            puertas[n] = min(PUERTA_MAX, PUERTA_BASE + PUERTA_POR_FRAME * e['perdido'])
        res = asignar(pts, previstos, puertas, longitudes, {})
        validar(pts, res, previstos, longitudes)
        recuperar(pts, res, estado, previstos, longitudes)
        validar(pts, res, previstos, longitudes)
        if abs(i - inicio) % REVISAR_CADA == 0 and len(pts) >= 7 \
                and set(ORDEN_SOLVER) == set(estado):
            actual = {n: res.get(n) for n in estado}
            c_actual = coste(actual, pts, longitudes, previstos, estado)
            c_mejor, asig = resolver(pts, longitudes, previstos, estado)
            if asig is not None and c_mejor < c_actual - MARGEN_CAMBIO:
                res = {n: j for n, j in asig.items() if j is not None}
        fila = {}
        for n, e in estado.items():
            if n in res:
                q = pts[res[n]]
                k = e['perdido'] + 1
                v_nueva = tuple((a - b) / k for a, b in zip(q, e['p']))
                e['v'] = tuple(0.5 * a + 0.5 * b for a, b in zip(e['v'], v_nueva))
                e['p'] = q
                e['perdido'] = 0
                fila[n] = q
            else:
                e['perdido'] += 1
        salida[i] = fila
        i += sentido
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('toma', help='carpeta de la toma (con marcadores_todos.csv)')
    ap.add_argument('--semilla-json', help='archivo JSON con otra semilla')
    ap.add_argument('--invertir-lados', action='store_true',
                    help='intercambia izquierda y derecha en los nombres')
    args = ap.parse_args()
    toma = os.path.expanduser(args.toma)

    semilla = SEMILLA
    if args.semilla_json:
        with open(args.semilla_json) as f:
            semilla = json.load(f)
    nombres = list(semilla['marcadores'])

    frames, tiempos = leer_csv(os.path.join(toma, 'marcadores_todos.csv'))
    s = semilla['frame']
    if s >= len(frames):
        sys.exit(f'La semilla es el frame {s}, pero la toma tiene {len(frames)} frames')

    # Asignar la semilla a los puntos reales de su frame
    res = asignar(frames[s], semilla['marcadores'], {n: 0.05 for n in nombres}, {}, {})
    if len(res) < len(nombres):
        faltan = sorted(set(nombres) - set(res))
        sys.exit(f'En el frame {s} no encuentro: {", ".join(faltan)}. '
                 'Revisa las coordenadas de la semilla.')
    inicial = {n: frames[s][j] for n, j in res.items()}
    longitudes = {(a, b): dist(inicial[a], inicial[b])
                  for a, b in SEGMENTOS if a in inicial and b in inicial}
    print('Longitudes de los segmentos en la semilla:')
    for (a, b), l0 in longitudes.items():
        print(f'  {a:12s} - {b:12s} {l0 * 100:5.1f} cm')

    etiquetas = {s: inicial}
    etiquetas.update(seguir(frames, s, +1, inicial, longitudes))
    etiquetas.update(seguir(frames, s, -1, inicial, longitudes))

    if args.invertir_lados:
        def cambiar(n):
            return n.replace('_izq', '_TMP').replace('_der', '_izq').replace('_TMP', '_der')
        nombres = [cambiar(n) for n in nombres]
        etiquetas = {i: {cambiar(n): p for n, p in fila.items()} for i, fila in etiquetas.items()}

    salida = os.path.join(toma, 'marcadores_etiquetados.csv')
    with open(salida, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 't'] + [f'{n}_{e}' for n in nombres for e in 'xyz'])
        for i in range(len(frames)):
            fila = etiquetas.get(i, {})
            t = tiempos[i]
            celdas = [i, '' if math.isnan(t) else f'{t:.4f}']
            for n in nombres:
                p = fila.get(n)
                celdas += [f'{v:.5f}' for v in p] if p else ['', '', '']
            w.writerow(celdas)

    n = len(frames)
    print(f'\nVisto en cada frame ({n} frames) y saltos sospechosos '
          '(más de 15 cm entre frames seguidos; suelen ser confusiones):')
    for nm in nombres:
        vistos = sum(1 for i in range(n) if nm in etiquetas.get(i, {}))
        saltos = []
        for i in range(1, n):
            a, b = etiquetas.get(i - 1, {}).get(nm), etiquetas.get(i, {}).get(nm)
            if a and b and dist(a, b) > 0.15:
                saltos.append(tiempos[i] if not math.isnan(tiempos[i]) else i / 120)
        txt = ', '.join(f'{t:.1f} s' for t in saltos[:5]) + (' ...' if len(saltos) > 5 else '')
        print(f'  {nm:12s} {100 * vistos / n:5.1f} %   saltos: {len(saltos)}  {txt}')
    print(f'\nGuardado {salida}')


if __name__ == '__main__':
    main()
