#!/usr/bin/env python3
"""Ver y exportar una grabación de MOCAP4ROS2 (rosbag2), marcadores sin etiquetar incluidos.

Uso (con el workspace cargado):
  source ~/mocap4r2_ws/install/setup.bash
  python3 ver_captura.py ~/capturas/prueba_01            # resumen + CSV + animación 3D
  python3 ver_captura.py ~/capturas/prueba_01 --sin-ver  # solo resumen + CSV
  python3 ver_captura.py ~/capturas/prueba_01 --video prueba_01.mp4  # vídeo (necesita ffmpeg)

Escribe <bag>/marcadores_todos.csv en formato largo (una fila por marcador y frame):
  frame, t, id, nombre, x, y, z
y <bag>/rigid_<nombre>.csv por cada rigid body:
  frame, t, x, y, z, qx, qy, qz, qw

El exportador de mocap4r2 solo guarda marcadores CON nombre; los marcadores sueltos
(sin etiquetar) salen sin nombre y se pierden. Este script los guarda todos.
"""
import argparse
import bisect
import csv
import os
import sys

MARKERS = 'mocap4r2_interfaces/msg/Markers'
BODIES = 'mocap4r2_interfaces/msg/RigidBodies'


def leer_bag(ruta):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=ruta), rosbag2_py.ConverterOptions('', ''))
    tipos = {t.name: t.type for t in reader.get_all_topics_and_types()}
    clases = {n: get_message(t) for n, t in tipos.items() if t in (MARKERS, BODIES)}
    if not clases:
        sys.exit('El bag no tiene topics de mocap (Markers / RigidBodies). Topics: '
                 + ', '.join(tipos))

    marcadores = []  # [(t, [(id, nombre, x, y, z)])]
    cuerpos = {}     # {nombre: [(t, x, y, z, qx, qy, qz, qw)]}
    while reader.has_next():
        topic, data, t_bag = reader.read_next()
        if topic not in clases:
            continue
        msg = deserialize_message(data, clases[topic])
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t == 0:
            t = t_bag * 1e-9
        if tipos[topic] == MARKERS:
            pts = [(m.id, m.name, m.position.x, m.position.y, m.position.z)
                   for m in msg.markers if not m.occluded]
            marcadores.append((t, pts))
        else:
            for rb in msg.rigid_bodies:
                if rb.tracking_valid:
                    p, q = rb.pose.position, rb.pose.orientation
                    cuerpos.setdefault(rb.name, []).append(
                        (t, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
    return marcadores, cuerpos


def resumen(marcadores, cuerpos):
    if not marcadores:
        print('No hay mensajes de marcadores.')
    else:
        t0, t1 = marcadores[0][0], marcadores[-1][0]
        dur = t1 - t0
        n = len(marcadores)
        cuenta = [len(p) for _, p in marcadores]
        print(f'Marcadores: {n} frames en {dur:.1f} s '
              f'(~{(n - 1) / dur if dur > 0 else 0:.0f} Hz)')
        print(f'  marcadores por frame: min {min(cuenta)}, max {max(cuenta)}, '
              f'media {sum(cuenta) / n:.1f}')
        hist = {}
        for c in cuenta:
            hist[c] = hist.get(c, 0) + 1
        for c in sorted(hist):
            print(f'    {c:3d} marcadores visibles: {100 * hist[c] / n:5.1f} % de los frames')
        nombres = {nm for _, p in marcadores for _, nm, *_ in p if nm}
        print(f'  con nombre: {", ".join(sorted(nombres)) if nombres else "ninguno"}')
    for nombre, filas in cuerpos.items():
        print(f'Rigid body "{nombre}": {len(filas)} muestras válidas')


def guardar_csv(ruta, marcadores, cuerpos):
    t0 = marcadores[0][0] if marcadores else 0.0
    salida = os.path.join(ruta, 'marcadores_todos.csv')
    with open(salida, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 't', 'id', 'nombre', 'x', 'y', 'z'])
        for i, (t, pts) in enumerate(marcadores):
            for mid, nm, x, y, z in pts:
                w.writerow([i, f'{t - t0:.4f}', mid, nm, f'{x:.5f}', f'{y:.5f}', f'{z:.5f}'])
    print(f'Guardado {salida}')
    for nombre, filas in cuerpos.items():
        seguro = ''.join(c if c.isalnum() or c in '-_' else '_' for c in nombre)
        salida = os.path.join(ruta, f'rigid_{seguro}.csv')
        with open(salida, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['frame', 't', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
            for i, (t, *resto) in enumerate(filas):
                w.writerow([i, f'{t - t0:.4f}'] + [f'{v:.6f}' for v in resto])
        print(f'Guardado {salida}')


def crear_figura(marcadores, cuerpos, con_barra):
    import matplotlib.pyplot as plt

    todos = [(x, y, z) for _, p in marcadores for _, _, x, y, z in p]
    xs, ys, zs = zip(*todos)
    centro = [(max(v) + min(v)) / 2 for v in (xs, ys, zs)]
    radio = max(max(v) - min(v) for v in (xs, ys, zs)) / 2 or 1.0

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    if con_barra:
        fig.subplots_adjust(bottom=0.12)
    for c, set_lim in zip(centro, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        set_lim(c - radio, c + radio)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')
    puntos = ax.scatter([], [], [], s=40, c='tab:red')
    titulo = ax.set_title('')

    cuerpo_t = {n: [f[0] for f in filas] for n, filas in cuerpos.items()}
    cuerpo_p = {}
    for n in cuerpos:
        (cuerpo_p[n],) = ax.plot([], [], [], 's', ms=10, label=f'rigid body: {n}')
    if cuerpos:
        ax.legend(loc='upper left')
    t0 = marcadores[0][0]

    def dibujar(i):
        t, pts = marcadores[i]
        if pts:
            puntos._offsets3d = tuple(zip(*[(x, y, z) for _, _, x, y, z in pts]))
        else:
            puntos._offsets3d = ([], [], [])
        for n, linea in cuerpo_p.items():
            ts = cuerpo_t[n]
            j = bisect.bisect_left(ts, t)
            j = min((k for k in (j - 1, j) if 0 <= k < len(ts)),
                    key=lambda k: abs(ts[k] - t), default=None)
            if j is not None and abs(ts[j] - t) < 0.05:
                _, x, y, z, *_ = cuerpos[n][j]
                linea.set_data_3d([x], [y], [z])
            else:
                linea.set_data_3d([], [], [])
        titulo.set_text(f't = {t - t0:6.2f} s   frame {i}   marcadores visibles: {len(pts)}')
        return [puntos, titulo, *cuerpo_p.values()]

    return fig, dibujar


def animar(marcadores, cuerpos, paso):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Slider

    fig, dibujar = crear_figura(marcadores, cuerpos, con_barra=True)
    estado = {'i': 0, 'pausa': False}
    barra_ax = fig.add_axes([0.15, 0.04, 0.7, 0.03])
    barra = Slider(barra_ax, 'frame', 0, len(marcadores) - 1, valinit=0, valstep=1)

    def avanzar(_):
        if not estado['pausa']:
            estado['i'] = (estado['i'] + paso) % len(marcadores)
            barra.eventson = False
            barra.set_val(estado['i'])
            barra.eventson = True
        return dibujar(estado['i'])

    def al_mover(val):
        estado['i'] = int(val)
        dibujar(estado['i'])
        fig.canvas.draw_idle()

    def tecla(ev):
        if ev.key == ' ':
            estado['pausa'] = not estado['pausa']

    barra.on_changed(al_mover)
    fig.canvas.mpl_connect('key_press_event', tecla)
    print('Animación: barra espaciadora = pausa; la barra de abajo mueve el frame; '
          'arrastra con el ratón para girar la vista.')
    anim = FuncAnimation(fig, avanzar, interval=33, cache_frame_data=False)  # noqa: F841
    plt.show()


def grabar_video(marcadores, cuerpos, salida, fps):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.animation import FFMpegWriter, PillowWriter

    n = len(marcadores)
    dur = marcadores[-1][0] - marcadores[0][0]
    tasa = (n - 1) / dur if dur > 0 else fps
    paso = max(1, round(tasa / fps))
    indices = range(0, n, paso)
    fps_real = tasa / paso
    fig, dibujar = crear_figura(marcadores, cuerpos, con_barra=False)

    if salida.lower().endswith('.gif') or not FFMpegWriter.isAvailable():
        if not salida.lower().endswith('.gif'):
            salida = os.path.splitext(salida)[0] + '.gif'
            print('No encuentro ffmpeg (sudo apt install ffmpeg); guardo un GIF en su lugar.')
        writer = PillowWriter(fps=fps_real)
    else:
        writer = FFMpegWriter(fps=fps_real, codec='libx264',
                              extra_args=['-pix_fmt', 'yuv420p', '-preset', 'veryfast'])
    print(f'Generando {salida}: {len(indices)} fotogramas a {fps_real:.0f} fps '
          f'(1 de cada {paso} frames de la captura)...')
    with writer.saving(fig, salida, dpi=100):
        for k, i in enumerate(indices):
            dibujar(i)
            writer.grab_frame()
            if k % 100 == 0:
                print(f'  {k}/{len(indices)}', flush=True)
    print(f'Vídeo guardado: {salida}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag', help='carpeta de la grabación (p. ej. ~/capturas/prueba_01)')
    ap.add_argument('--sin-ver', action='store_true', help='no abrir la animación')
    ap.add_argument('--video', metavar='SALIDA.mp4',
                    help='en vez de abrir la animación, guardarla como vídeo (.mp4 o .gif)')
    ap.add_argument('--fps', type=float, default=30, help='fotogramas por segundo del vídeo')
    ap.add_argument('--paso', type=int, default=4,
                    help='frames que avanza la animación cada vez (4 ≈ tiempo real a 120 Hz)')
    args = ap.parse_args()
    ruta = os.path.expanduser(args.bag)

    marcadores, cuerpos = leer_bag(ruta)
    resumen(marcadores, cuerpos)
    guardar_csv(ruta, marcadores, cuerpos)
    if not any(p for _, p in marcadores):
        return
    if args.video:
        grabar_video(marcadores, cuerpos, os.path.expanduser(args.video), args.fps)
    elif not args.sin_ver:
        animar(marcadores, cuerpos, max(1, args.paso))


if __name__ == '__main__':
    main()
