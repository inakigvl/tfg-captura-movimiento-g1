#!/usr/bin/env python3
"""Reproduce en RViz el esqueleto de una toma ya etiquetada (marcadores_etiquetados.csv).

Publica visualization_msgs/MarkerArray en /esqueleto, en el frame "mocap":
  - esferas en cada marcador (azul = izquierda, rojo = derecha),
  - líneas entre marcadores del mismo segmento,
  - en gris, la cadera derecha estimada (no lleva marcador) y sus líneas.

Uso (con el workspace de MOCAP4ROS2 cargado):
  python3 reproducir_esqueleto.py prueba_02                # tiempo real, en bucle
  python3 reproducir_esqueleto.py prueba_02 --velocidad 0.25 --nombres
  python3 reproducir_esqueleto.py prueba_02 --video prueba_02_esqueleto.mp4   # vídeo, sin RViz
y en otra terminal:
  rviz2 -d esqueleto.rviz
"""
import argparse
import csv
import os
import time

SEGMENTOS = [
    ('hombro_izq', 'codo_izq'), ('codo_izq', 'mano_izq'),
    ('hombro_der', 'codo_der'), ('codo_der', 'mano_der'),
    ('hombro_izq', 'hombro_der'),
    ('hombro_izq', 'cadera_izq'), ('cadera_izq', 'rodilla_izq'),
    ('rodilla_der', 'pie_der'),
]
# Segmentos que pasan por la cadera derecha, que no lleva marcador
SEGMENTOS_ESTIMADOS = [
    ('hombro_der', 'cadera_der*'), ('cadera_izq', 'cadera_der*'), ('cadera_der*', 'rodilla_der'),
]


def leer(ruta):
    with open(ruta) as f:
        r = csv.reader(f)
        cab = next(r)
        nombres = [c[:-2] for c in cab[2::3]]
        filas = []
        for fila in r:
            t = float(fila[1]) if fila[1] else None
            pts = {}
            for k, n in enumerate(nombres):
                x, y, z = fila[2 + 3 * k: 5 + 3 * k]
                if x:
                    pts[n] = (float(x), float(y), float(z))
            filas.append((t, pts))
    # Rellenar tiempos que falten suponiendo 120 Hz
    for i, (t, pts) in enumerate(filas):
        if t is None:
            filas[i] = (filas[i - 1][0] + 1 / 120 if i else 0.0, pts)
    return nombres, filas


def geometria(pts):
    """Devuelve (puntos, líneas, líneas estimadas, punto estimado o None)."""
    p = dict(pts)
    estimada = None
    if all(n in p for n in ('cadera_izq', 'hombro_izq', 'hombro_der')):
        # Cadera derecha: la izquierda desplazada lo mismo que de hombro a hombro (un 80 %)
        estimada = tuple(c + 0.8 * (d - e) for c, d, e in
                         zip(p['cadera_izq'], p['hombro_der'], p['hombro_izq']))
        p['cadera_der*'] = estimada
    lineas = [(p[a], p[b]) for a, b in SEGMENTOS if a in p and b in p]
    lineas_est = [(p[a], p[b]) for a, b in SEGMENTOS_ESTIMADOS if a in p and b in p]
    return pts, lineas, lineas_est, estimada


def grabar_video(filas, salida, fps, sigue, nombres_visibles):
    """MP4 (o GIF sin ffmpeg) del esqueleto, sin ROS."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, PillowWriter

    n = len(filas)
    dur = filas[-1][0] - filas[0][0]
    tasa = (n - 1) / dur if dur > 0 else fps
    paso = max(1, round(tasa / fps))
    indices = list(range(0, n, paso))
    fps_real = tasa / paso

    # Centro del cuerpo por frame, rellenado y suavizado (1 s) para que la cámara no tiemble
    centros = []
    for _, pts in filas:
        centros.append(tuple(sum(q[k] for q in pts.values()) / len(pts) for k in range(3))
                       if pts else None)
    ultimo = next((c for c in centros if c), (0.0, 0.0, 1.0))
    for i, c in enumerate(centros):
        centros[i] = c or ultimo
        ultimo = centros[i]
    ventana = max(1, int(tasa))
    acum = [[0.0, 0.0] for _ in range(n + 1)]
    for i, c in enumerate(centros):
        acum[i + 1] = [acum[i][0] + c[0], acum[i][1] + c[1]]

    def centro(i):
        a, b = max(0, i - ventana // 2), min(n, i + ventana // 2 + 1)
        return ((acum[b][0] - acum[a][0]) / (b - a), (acum[b][1] - acum[a][1]) / (b - a))

    todos = [q for _, pts in filas for q in pts.values()]
    lim_x = (min(q[0] for q in todos) - 0.3, max(q[0] for q in todos) + 0.3)
    lim_y = (min(q[1] for q in todos) - 0.3, max(q[1] for q in todos) + 0.3)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    t0 = filas[0][0]

    def dibujar(i):
        ax.cla()
        t, pts = filas[i]
        if sigue:
            cx, cy = centro(i)
            ax.set_xlim(cx - 1, cx + 1)
            ax.set_ylim(cy - 1, cy + 1)
        else:
            ax.set_xlim(*lim_x)
            ax.set_ylim(*lim_y)
        ax.set_zlim(0, 2 if sigue else max(lim_x[1] - lim_x[0], lim_y[1] - lim_y[0]))
        ax.set_box_aspect((1, 1, 1) if sigue else
                          (lim_x[1] - lim_x[0], lim_y[1] - lim_y[0],
                           max(lim_x[1] - lim_x[0], lim_y[1] - lim_y[0])))
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_zlabel('z [m]')
        pts, lineas, lineas_est, estimada = geometria(pts)
        for a, b in lineas:
            ax.plot(*zip(a, b), c='0.15', lw=2.5)
        for a, b in lineas_est:
            ax.plot(*zip(a, b), c='0.6', lw=1.5, ls='--')
        for nm, q in pts.items():
            col = 'tab:blue' if nm.endswith('_izq') else 'tab:red'
            ax.scatter(*q, c=col, s=45, depthshade=False)
            if nombres_visibles:
                ax.text(q[0], q[1], q[2] + 0.05, nm, fontsize=7)
        if estimada:
            ax.scatter(*estimada, c='0.6', s=30, depthshade=False)
        ax.set_title(f't = {t - t0:5.2f} s    azul = izquierda, rojo = derecha, '
                     f'gris = cadera derecha estimada', fontsize=9)

    if salida.lower().endswith('.gif') or not FFMpegWriter.isAvailable():
        if not salida.lower().endswith('.gif'):
            salida = os.path.splitext(salida)[0] + '.gif'
            print('No encuentro ffmpeg (sudo apt install ffmpeg); guardo un GIF en su lugar.')
        writer = PillowWriter(fps=fps_real)
    else:
        writer = FFMpegWriter(fps=fps_real, codec='libx264',
                              extra_args=['-pix_fmt', 'yuv420p', '-preset', 'veryfast'])
    print(f'Generando {salida}: {len(indices)} fotogramas a {fps_real:.0f} fps...')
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
    ap.add_argument('toma', help='carpeta de la toma (con marcadores_etiquetados.csv)')
    ap.add_argument('--velocidad', type=float, default=1.0, help='1 = tiempo real')
    ap.add_argument('--frame-id', default='mocap')
    ap.add_argument('--nombres', action='store_true', help='mostrar el nombre de cada marcador')
    ap.add_argument('--una-vez', action='store_true', help='no repetir en bucle')
    ap.add_argument('--video', metavar='SALIDA.mp4',
                    help='en vez de publicar en RViz, generar un vídeo (no necesita ROS)')
    ap.add_argument('--fps', type=float, default=30, help='fotogramas por segundo del vídeo')
    ap.add_argument('--vista-fija', action='store_true',
                    help='vídeo con toda la sala a la vista, en vez de seguir a la persona')
    args = ap.parse_args()

    if args.video:
        _, filas = leer(os.path.join(os.path.expanduser(args.toma), 'marcadores_etiquetados.csv'))
        grabar_video(filas, os.path.expanduser(args.video), args.fps,
                     not args.vista_fija, args.nombres)
        return

    import rclpy
    from geometry_msgs.msg import Point
    from std_msgs.msg import ColorRGBA
    from visualization_msgs.msg import Marker, MarkerArray

    nombres, filas = leer(os.path.join(os.path.expanduser(args.toma),
                                       'marcadores_etiquetados.csv'))
    rclpy.init()
    nodo = rclpy.create_node('reproducir_esqueleto')
    pub = nodo.create_publisher(MarkerArray, 'esqueleto', 10)

    def color(r, g, b, a=1.0):
        return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))

    def color_de(nombre):
        if nombre.endswith('_izq'):
            return color(0.2, 0.5, 1.0)
        if nombre.endswith('_der'):
            return color(1.0, 0.3, 0.2)
        return color(0.7, 0.7, 0.7)

    def marcador(mid, tipo, escala, stamp):
        m = Marker()
        m.header.frame_id = args.frame_id
        m.header.stamp = stamp
        m.ns = 'esqueleto'
        m.id = mid
        m.type = tipo
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = escala
        return m

    def mensaje(pts):
        stamp = nodo.get_clock().now().to_msg()
        pts, lineas, lineas_est, estimada = geometria(pts)
        arr = MarkerArray()
        borrar = Marker()
        borrar.action = Marker.DELETEALL
        arr.markers.append(borrar)

        esf = marcador(0, Marker.SPHERE_LIST, 0.05, stamp)
        for n, q in pts.items():
            esf.points.append(Point(x=q[0], y=q[1], z=q[2]))
            esf.colors.append(color_de(n))
        esf.color = color(1, 1, 1)
        arr.markers.append(esf)

        lin = marcador(1, Marker.LINE_LIST, 0.02, stamp)
        lin.color = color(0.95, 0.95, 0.95)
        for a, b in lineas:
            lin.points += [Point(x=a[0], y=a[1], z=a[2]), Point(x=b[0], y=b[1], z=b[2])]
        if lin.points:
            arr.markers.append(lin)

        est = marcador(2, Marker.LINE_LIST, 0.012, stamp)
        est.color = color(0.6, 0.6, 0.6, 0.6)
        for a, b in lineas_est:
            est.points += [Point(x=a[0], y=a[1], z=a[2]), Point(x=b[0], y=b[1], z=b[2])]
        if est.points:
            arr.markers.append(est)
        if estimada:
            ce = marcador(3, Marker.SPHERE, 0.04, stamp)
            ce.pose.position = Point(x=estimada[0], y=estimada[1], z=estimada[2])
            ce.color = color(0.6, 0.6, 0.6, 0.6)
            arr.markers.append(ce)

        if args.nombres:
            for k, (n, q) in enumerate(pts.items()):
                tx = marcador(10 + k, Marker.TEXT_VIEW_FACING, 0.05, stamp)
                tx.pose.position = Point(x=q[0], y=q[1], z=q[2] + 0.06)
                tx.color = color(1, 1, 1)
                tx.text = n
                arr.markers.append(tx)
        return arr

    t0 = filas[0][0]
    dur = filas[-1][0] - t0
    print(f'{len(filas)} frames, {dur:.1f} s, marcadores: {", ".join(nombres)}')
    print('Publicando en /esqueleto (Ctrl+C para parar). En RViz: rviz2 -d esqueleto.rviz')
    try:
        while rclpy.ok():
            inicio = time.monotonic()
            for t, pts in filas:
                objetivo = inicio + (t - t0) / args.velocidad
                espera = objetivo - time.monotonic()
                if espera < -0.05:
                    continue  # vamos tarde: saltar frames en vez de ralentizar
                if espera > 0:
                    time.sleep(espera)
                pub.publish(mensaje(pts))
            if args.una_vez:
                break
    except KeyboardInterrupt:
        pass
    nodo.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
