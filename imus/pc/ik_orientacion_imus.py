"""
IK por ORIENTACIONES para el metodo de IMUs (G1 de 29 articulaciones).

Busca los angulos q del robot con los que cada eslabon queda orientado como el
segmento humano medido por su IMU:

    min_q  sum_i w_i * || log( R_i(q)^T R_obj,i ) ||^2  +  mu * ||q - q_neutra||^2
    con    q_min <= q <= q_max

Se resuelve por Gauss-Newton amortiguado (minimos cuadrados amortiguados) con los
jacobianos de pinocchio, partiendo de la solucion del frame anterior.

Las orientaciones se expresan respecto a la IMU de la PELVIS, asi que inclinarse
o girar todo el cuerpo no cambia los angulos articulares.

Este archivo incluye una SIMULACION completa (sin ESP32): genera un movimiento
conocido del G1, fabrica las lecturas que darian las IMUs (con montaje torcido,
ruido y deriva opcional), calibra, ejecuta el IK y compara con la verdad.

Uso:
    python ik_orientacion_imus.py --urdf RUTA\\g1_29dof_rev_1_0.urdf
    python ik_orientacion_imus.py --urdf ... --deriva 3 --sin-pecho --guardar estimado.csv
Necesita: pinocchio (pip install pin) y numpy.
"""

import argparse
import csv
import time

import numpy as np
import pinocchio as pin

# IMU -> eslabon del robot que "lleva" esa IMU (numeracion de NODO_ID del firmware)
SEGMENTOS = {
    0: "pelvis",                    # referencia
    1: "left_shoulder_yaw_link",    # brazo izquierdo
    2: "left_wrist_roll_link",      # antebrazo izquierdo (incluye la pronacion)
    3: "right_shoulder_yaw_link",   # brazo derecho
    4: "right_wrist_roll_link",     # antebrazo derecho
    5: "left_hip_yaw_link",         # muslo izquierdo
    6: "left_knee_link",            # espinilla izquierda
    7: "right_hip_yaw_link",        # muslo derecho
    8: "right_knee_link",           # espinilla derecha
    9: "torso_link",                # pecho (opcional)
}


# ====================================================================== IK
class IKOrientacion:
    def __init__(self, urdf, segmentos, pesos=None, mu=1e-3, amortiguamiento=1e-2,
                 iter_max=15, tolerancia=1e-4):
        self.model = pin.buildModelFromUrdf(urdf)          # base fija en la pelvis
        self.data = self.model.createData()
        self.segmentos = {i: self.model.getFrameId(n) for i, n in segmentos.items() if n != "pelvis"}
        self.pesos = pesos or {i: 1.0 for i in self.segmentos}
        self.mu = mu
        self.amort = amortiguamiento
        self.iter_max = iter_max
        self.tol = tolerancia
        self.q_min = self.model.lowerPositionLimit.copy()
        self.q_max = self.model.upperPositionLimit.copy()
        self.q_neutra = np.zeros(self.model.nq)
        self.q = self.q_neutra.copy()
        self.C = {}                                       # correccion IMU -> eslabon (calibracion)

    def orientaciones(self, q):
        pin.framesForwardKinematics(self.model, self.data, q)
        return {i: self.data.oMf[f].rotation.copy() for i, f in self.segmentos.items()}

    def calibrar(self, R_imu, q_pose=None):
        """R_imu: {id: R_mundo_sensor} en una postura conocida (por defecto la neutra).
        Guarda C_i tal que  R_eslabon = (R_pelvis^T R_sensor_i) @ C_i."""
        q_pose = self.q_neutra if q_pose is None else q_pose
        B0 = self.orientaciones(q_pose)
        Rp = R_imu[0]
        self.C = {i: (Rp.T @ R_imu[i]).T @ B0[i] for i in self.segmentos if i in R_imu}

    def objetivos(self, R_imu):
        Rp = R_imu[0]
        return {i: (Rp.T @ R_imu[i]) @ self.C[i] for i in self.C if i in R_imu}

    def resolver(self, R_imu):
        objetivo = self.objetivos(R_imu)
        q = self.q.copy()
        n = self.model.nq
        for it in range(self.iter_max):
            pin.computeJointJacobians(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            H = (self.amort + self.mu) * np.eye(n)
            g = self.mu * (self.q_neutra - q)
            for i, R_t in objetivo.items():
                f = self.segmentos[i]
                R_c = self.data.oMf[f].rotation
                e = pin.log3(R_c.T @ R_t)                                  # error en el marco del eslabon
                J = pin.getFrameJacobian(self.model, self.data, f, pin.LOCAL)[3:, :]
                w = self.pesos.get(i, 1.0)
                H += w * J.T @ J
                g += w * J.T @ e
            dq = np.linalg.solve(H, g)
            q = np.clip(q + dq, self.q_min, self.q_max)
            if np.linalg.norm(dq) < self.tol:
                break
        self.q = q
        return q, it + 1


# ====================================================================== simulacion
def rot(eje, ang):
    eje = np.asarray(eje, float)
    return pin.exp3(eje / np.linalg.norm(eje) * ang)


def movimiento_verdad(model, t):
    """Movimiento de prueba (radianes) dentro de los limites: brazos, codos, cintura y piernas."""
    q = np.zeros(model.nq)
    nom = {model.names[j]: model.joints[j].idx_q for j in range(1, model.njoints)}
    s = np.sin
    q[nom["left_shoulder_pitch_joint"]] = -0.8 * (1 - np.cos(1.1 * t)) / 2 - 0.2 * s(0.7 * t)
    q[nom["left_shoulder_roll_joint"]] = 0.5 * (1 - np.cos(0.9 * t)) / 2
    q[nom["left_shoulder_yaw_joint"]] = 0.4 * s(0.6 * t)
    q[nom["left_elbow_joint"]] = 0.3 + 0.6 * (1 - np.cos(1.3 * t)) / 2
    q[nom["left_wrist_roll_joint"]] = 0.6 * s(0.8 * t)
    q[nom["right_shoulder_pitch_joint"]] = -0.6 * (1 - np.cos(0.8 * t)) / 2
    q[nom["right_shoulder_roll_joint"]] = -0.4 * (1 - np.cos(1.2 * t)) / 2
    q[nom["right_elbow_joint"]] = 0.2 + 0.8 * (1 - np.cos(0.7 * t)) / 2
    q[nom["waist_yaw_joint"]] = 0.3 * s(0.5 * t)
    q[nom["waist_pitch_joint"]] = 0.25 * (1 - np.cos(0.6 * t)) / 2
    q[nom["left_hip_pitch_joint"]] = -0.6 * (1 - np.cos(0.9 * t)) / 2
    q[nom["left_knee_joint"]] = 1.0 * (1 - np.cos(0.9 * t)) / 2
    q[nom["right_hip_roll_joint"]] = -0.2 * (1 - np.cos(0.7 * t)) / 2
    q[nom["right_knee_joint"]] = 0.5 * (1 - np.cos(1.4 * t)) / 2
    return np.clip(q, model.lowerPositionLimit, model.upperPositionLimit)


def pelvis_mundo(t):
    """Movimiento global del cuerpo: inclinarse hacia delante hasta 30 grados y girar."""
    inclinacion = np.radians(30) * (1 - np.cos(0.4 * t)) / 2
    giro = np.radians(60) * np.sin(0.2 * t)
    return rot([0, 0, 1], giro) @ rot([0, 1, 0], inclinacion)


def lecturas_imu(ik, q, R_wp, montaje, rng, ruido_grados, deriva):
    """Lo que mediria cada IMU: orientacion mundo-sensor (con montaje torcido, ruido y deriva de rumbo)."""
    B = ik.orientaciones(q)
    lect = {0: R_wp @ montaje[0]}
    for i in ik.segmentos:
        lect[i] = R_wp @ B[i] @ montaje[i]
    for i in lect:
        r = rng.normal(0, np.radians(ruido_grados), 3)
        lect[i] = rot([0, 0, 1], deriva.get(i, 0.0)) @ lect[i] @ pin.exp3(r)
    return lect


def main():
    ap = argparse.ArgumentParser(description="IK por orientaciones con IMUs simuladas")
    ap.add_argument("--urdf", required=True, help="Ruta a g1_29dof_rev_1_0.urdf (u otro G1 de 29)")
    ap.add_argument("--segundos", type=float, default=20.0)
    ap.add_argument("--hz", type=float, default=100.0)
    ap.add_argument("--ruido", type=float, default=0.5, help="Ruido de cada IMU (grados)")
    ap.add_argument("--deriva", type=float, default=0.0, help="Deriva de rumbo (grados/minuto, distinta en cada IMU)")
    ap.add_argument("--montaje", type=float, default=40.0, help="Torcedura maxima de cada IMU sobre su segmento (grados)")
    ap.add_argument("--sin-pecho", action="store_true", help="Sin la IMU del pecho (9 IMUs como RoSHI)")
    ap.add_argument("--guardar", default=None, help="CSV con los angulos estimados (grados, nombres de articulacion)")
    args = ap.parse_args()

    segmentos = dict(SEGMENTOS)
    if args.sin_pecho:
        segmentos.pop(9)
    ik = IKOrientacion(args.urdf, segmentos)
    model = ik.model
    rng = np.random.default_rng(1)

    # Montaje torcido de cada IMU sobre su segmento (la pelvis se supone alineada)
    montaje = {0: np.eye(3)}
    for i in ik.segmentos:
        montaje[i] = pin.exp3(rng.uniform(-1, 1, 3) * np.radians(args.montaje) / np.sqrt(3))
    tasa_deriva = {i: np.radians(args.deriva) / 60.0 * rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
                   for i in list(ik.segmentos) + [0]}

    # Calibracion en postura neutra, con el cuerpo como este en t = 0
    lect0 = lecturas_imu(ik, ik.q_neutra, pelvis_mundo(0.0), montaje, rng, args.ruido, {})
    ik.calibrar(lect0)

    n_pasos = int(args.segundos * args.hz)
    errores, tiempos, iters = [], [], []
    f_csv = writer = None
    if args.guardar:
        f_csv = open(args.guardar, "w", newline="", encoding="utf-8")
        writer = csv.writer(f_csv)
        writer.writerow(["frame"] + [model.names[j] for j in range(1, model.njoints)])

    for k in range(n_pasos):
        t = k / args.hz
        q_v = movimiento_verdad(model, t)
        deriva = {i: tasa_deriva[i] * t for i in tasa_deriva}
        lect = lecturas_imu(ik, q_v, pelvis_mundo(t), montaje, rng, args.ruido, deriva)
        t0 = time.perf_counter()
        q_e, n_it = ik.resolver(lect)
        tiempos.append((time.perf_counter() - t0) * 1000)
        iters.append(n_it)
        errores.append(q_e - q_v)
        if writer:
            writer.writerow([k] + [f"{v:.3f}" for v in np.degrees(q_e)])
    if f_csv:
        f_csv.close()

    E = np.degrees(np.array(errores))
    rmse = np.sqrt((E ** 2).mean(axis=0))
    print(f"\nSimulacion: {args.segundos:.0f} s a {args.hz:.0f} Hz | ruido {args.ruido} grados | "
          f"deriva {args.deriva} grados/min | montaje hasta {args.montaje} grados | "
          f"{'SIN' if args.sin_pecho else 'con'} IMU de pecho")
    print(f"Tiempo por frame: mediana {np.median(tiempos):.2f} ms, p95 {np.percentile(tiempos, 95):.2f} ms, "
          f"iteraciones medias {np.mean(iters):.1f}")
    print("\nError RMS por articulacion (grados):")
    for j in range(1, model.njoints):
        idx = model.joints[j].idx_q
        print(f"  {model.names[j]:<28} {rmse[idx]:6.2f}")
    obs = [model.joints[j].idx_q for j in range(1, model.njoints)
           if not any(p in model.names[j] for p in ("ankle", "wrist_pitch", "wrist_yaw"))]
    print(f"\nRMS medio en articulaciones observables: {rmse[obs].mean():.2f} grados "
          f"(sin tobillos ni muneca pitch/yaw, que ninguna IMU observa)")


if __name__ == "__main__":
    main()
