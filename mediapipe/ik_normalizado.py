"""
MediaPipe (CSV) -> normalización a proporciones del G1 -> ángulos articulares.

- Brazos: IK de xr_teleoperate (G1_29_ArmIK.solve_ik), con los objetivos
  sacados del esqueleto normalizado.
- Piernas y cintura: geometría directa (la normalización conserva las
  direcciones, así que no cambia estos ángulos).

Uso (desde xr_teleoperate/teleop, porque el IK carga el URDF con ruta relativa):
    python ik_normalizado.py pose.csv [angulos_robot.csv]
"""
import csv
import os
import sys
import numpy as np
import pinocchio as pin

XR_TELEOP = os.environ.get("XR_TELEOP", os.path.abspath(os.path.join(os.getcwd(), "..")))  # por defecto, la carpeta padre de teleop
CSV_ENTRADA = sys.argv[1] if len(sys.argv) > 1 else None
CSV_SALIDA = sys.argv[2] if len(sys.argv) > 2 else "angulos_robot.csv"

Y_MIN_MANO = 0.21    # distancia lateral mínima de la mano bajo la cintura (0,165 + grosor de la mano)
Z_TOPE_CADERA = -0.03  # por debajo de esta altura (marco pelvis) empieza la cadera
X_DELANTE = 0.15     # si la mano está más adelantada que esto, ya pasa por delante del muslo

sys.path.append(XR_TELEOP)
sys.path.append(XR_TELEOP + "/teleop")
from robot_control.robot_arm_ik import G1_29_ArmIK

ANCHO_CADERA_ROBOT = 0.233
r = ANCHO_CADERA_ROBOT / 2
MUSLO = 0.306
ESPINILLA = 0.3
ANCHO_HOMBROS = 0.281
s = ANCHO_HOMBROS / 2
BRAZO = 0.185
ANTEBRAZO = 0.138
TORSO = 0.422
HOMBROS_SOBRE_PELVIS = 0.289
MANO = 0.096

PUNTOS = ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
          "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_index", "right_index", "left_pinky", "right_pinky"]
COLUMNAS_ENTRADA = [f"{p}_{e}" for p in PUNTOS for e in ("wx", "wy", "wz")]


def punto(fila, nombre):
    x, y, z = float(fila[f"{nombre}_wx"]), float(fila[f"{nombre}_wy"]), float(fila[f"{nombre}_wz"])
    return np.array([-z, x, -y])

def brazo_atascado(ik, q, muneca_izq, muneca_der, codo_izq, codo_der,
                   tolerancia=0.05, margen_limite_grados=1.0):
    """True si el IK no llega a los objetivos (más de 'tolerancia' m de error)
    o si alguna articulación del brazo está pegada a su límite."""
    m, d = ik.reduced_robot.model, ik.reduced_robot.data
    pin.framesForwardKinematics(m, d, q)
    errores = [
        np.linalg.norm(d.oMf[ik.L_hand_id].translation - muneca_izq[:3, 3]),
        np.linalg.norm(d.oMf[ik.R_hand_id].translation - muneca_der[:3, 3]),
        np.linalg.norm(d.oMf[ik.L_elbow_id].translation - codo_izq),
        np.linalg.norm(d.oMf[ik.R_elbow_id].translation - codo_der),
    ]
    margen = np.radians(margen_limite_grados)
    en_limite = np.any((q <= m.lowerPositionLimit + margen) | (q >= m.upperPositionLimit - margen))
    return max(errores) > tolerancia and en_limite 

def normalizar(origen_nuevo, a, b, longitud):
    return origen_nuevo + longitud * (b - a) / np.linalg.norm(b - a)


def unitario(v):
    return v / np.linalg.norm(v)


def normalizacion(fila):
    """Escala cada segmento a la longitud del G1 manteniendo su dirección (ejes del robot)."""
    P = {n: punto(fila, n) for n in PUNTOS}
    LH, RH, LS, RS = P["left_hip"], P["right_hip"], P["left_shoulder"], P["right_shoulder"]

    p = 0.5 * (LH + RH)                       # centro de cadera
    u = unitario(RH - LH)
    LH_new, RH_new = p - r * u, p + r * u

    q = 0.5 * (LS + RS)                       # centro de hombros
    q_new = normalizar(p, p, q, TORSO)
    v = unitario(RS - LS)
    LS_new, RS_new = q_new - s * v, q_new + s * v

    N = {"centro_cadera": p, "centro_hombros": q_new,
         "left_hip": LH_new, "right_hip": RH_new,
         "left_shoulder": LS_new, "right_shoulder": RS_new}
    N["left_knee"] = normalizar(LH_new, LH, P["left_knee"], MUSLO)
    N["right_knee"] = normalizar(RH_new, RH, P["right_knee"], MUSLO)
    N["left_ankle"] = normalizar(N["left_knee"], P["left_knee"], P["left_ankle"], ESPINILLA)
    N["right_ankle"] = normalizar(N["right_knee"], P["right_knee"], P["right_ankle"], ESPINILLA)
    N["left_elbow"] = normalizar(LS_new, LS, P["left_elbow"], BRAZO)
    N["right_elbow"] = normalizar(RS_new, RS, P["right_elbow"], BRAZO)
    N["left_wrist"] = normalizar(N["left_elbow"], P["left_elbow"], P["left_wrist"], ANTEBRAZO)
    N["right_wrist"] = normalizar(N["right_elbow"], P["right_elbow"], P["right_wrist"], ANTEBRAZO)

    # Dirección de la mano: muñeca -> punto medio entre índice y meñique (solo dirección)
    for lado in ("left", "right"):
        nudillos = 0.5 * (P[f"{lado}_index"] + P[f"{lado}_pinky"])
        N[f"{lado}_hand_dir"] = unitario(nudillos - P[f"{lado}_wrist"])
    return N


def marco_torso(N):
    """Marco del torso humano normalizado: z = columna (arriba), y = hacia la izquierda, x = delante."""
    z = unitario(N["centro_hombros"] - N["centro_cadera"])
    y = N["left_shoulder"] - N["right_shoulder"]
    y = unitario(y - np.dot(y, z) * z)        # quitar la componente a lo largo de la columna
    x = np.cross(y, z)
    return np.column_stack([x, y, z])         # columnas = ejes del torso, en coordenadas del mundo


def rotacion_minima(d):
    ex = np.array([1.0, 0.0, 0.0])
    c = np.clip(np.dot(ex, d), -1.0, 1.0)
    eje = np.cross(ex, d)
    n = np.linalg.norm(eje)
    if n < 1e-8:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])   # 180° alrededor de z
    k = eje / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    ang = np.arccos(c)
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K

def apartar_de_la_cadera(p, signo):
    """Si el punto cae dentro de la zona de la cadera/muslo, lo desplaza hacia fuera."""
    p = p.copy()
    if p[2] < Z_TOPE_CADERA and p[0] < X_DELANTE and signo * p[1] < Y_MIN_MANO:
        p[1] = signo * Y_MIN_MANO
    return p
    
    
def objetivos_brazos(N):
    """Objetivos en el marco de la pelvis del robot:
    matrices 4x4 para L_ee / R_ee y puntos 3D para los codos."""
    R_t = marco_torso(N)
    muñecas, codos = {}, {}
    for lado, signo in (("left", 1.0), ("right", -1.0)):
        hombro_robot = np.array([0.0, signo * s, HOMBROS_SOBRE_PELVIS])

        # Codo: a BRAZO (0,185 m) del hombro del robot, con la dirección de tu brazo
        codos[lado] = hombro_robot + R_t.T @ (N[f"{lado}_elbow"] - N[f"{lado}_shoulder"])

        # Mano (punto L_ee / R_ee)
        ee_mundo = N[f"{lado}_wrist"] + MANO * N[f"{lado}_hand_dir"]
        T = np.eye(4)
        T[:3, :3] = rotacion_minima(R_t.T @ N[f"{lado}_hand_dir"])
        T[:3, 3] = apartar_de_la_cadera(hombro_robot + R_t.T @ (ee_mundo - N[f"{lado}_shoulder"]), signo)
        muñecas[lado] = T
    return muñecas["left"], muñecas["right"], codos["left"], codos["right"]

LEG_WAIST_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    
LIMITES = { 
    "left_hip_pitch_joint": (-145, 165), "left_hip_roll_joint": (-30, 170), "left_hip_yaw_joint": (-158, 158),
    "left_knee_joint": (-5, 165), "left_ankle_pitch_joint": (-50, 30), "left_ankle_roll_joint": (-15, 15),
    "right_hip_pitch_joint": (-145, 165), "right_hip_roll_joint": (-170, 30), "right_hip_yaw_joint": (-158, 158),
    "right_knee_joint": (-5, 165), "right_ankle_pitch_joint": (-50, 30), "right_ankle_roll_joint": (-15, 15),
    "waist_yaw_joint": (-150, 150), "waist_roll_joint": (-29.8, 29.8), "waist_pitch_joint": (-29.8, 29.8),
}


def hacer_punto(x, y, z):
    return np.array([x, z, -y])


def angulo_flexion_grados(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_ang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return 180.0 - np.degrees(np.arccos(cos_ang))


def inclinacion_grados(v, eje_horizontal, referencia_vertical):
    return np.degrees(np.arctan2(eje_horizontal, referencia_vertical * v[2]))


def calcular_piernas_cintura(fila):
    def pt(nombre):
        return hacer_punto(float(fila[f"{nombre}_wx"]), float(fila[f"{nombre}_wy"]), float(fila[f"{nombre}_wz"]))

    l_hip, r_hip = pt("left_hip"), pt("right_hip")
    l_knee, r_knee = pt("left_knee"), pt("right_knee")
    l_ankle, r_ankle = pt("left_ankle"), pt("right_ankle")
    l_shoulder, r_shoulder = pt("left_shoulder"), pt("right_shoulder")

    left_knee_deg = angulo_flexion_grados(l_hip - l_knee, l_ankle - l_knee)
    right_knee_deg = angulo_flexion_grados(r_hip - r_knee, r_ankle - r_knee)

    muslo_izq, muslo_der = l_knee - l_hip, r_knee - r_hip
    left_hip_pitch_deg = inclinacion_grados(muslo_izq, muslo_izq[1], -1.0)    
    right_hip_pitch_deg = inclinacion_grados(muslo_der, muslo_der[1], -1.0)
    
    
    def roll_grados(v):
        return np.degrees(np.arcsin(np.clip(v[0] / np.linalg.norm(v), -1.0, 1.0)))

    left_hip_roll_deg = roll_grados(muslo_izq)
    right_hip_roll_deg = roll_grados(muslo_der)
    torso = (l_shoulder + r_shoulder) / 2.0 - (l_hip + r_hip) / 2.0
    waist_pitch_deg = inclinacion_grados(torso, torso[1], 1.0)
    waist_roll_deg = inclinacion_grados(torso, torso[0], 1.0)
    lh = np.array([r_shoulder[0] - l_shoulder[0], r_shoulder[1] - l_shoulder[1]])
    lc = np.array([r_hip[0] - l_hip[0], r_hip[1] - l_hip[1]])
    waist_yaw_deg = np.degrees(np.arctan2(lh[1], lh[0])) - np.degrees(np.arctan2(lc[1], lc[0]))
    waist_yaw_deg = (waist_yaw_deg + 180.0) % 360.0 - 180.0
    
    return [left_hip_pitch_deg, left_hip_roll_deg, 0.0, left_knee_deg, 0.0, 0.0,
            right_hip_pitch_deg, right_hip_roll_deg, 0.0, right_knee_deg, 0.0, 0.0,
            waist_yaw_deg, waist_roll_deg, waist_pitch_deg]


if __name__ == "__main__":
    ik = G1_29_ArmIK(Unit_Test=False, Visualization=False)

    i = 0
    with open(CSV_ENTRADA, newline="") as f, open(CSV_SALIDA, "w", newline="", encoding="utf-8") as g:
        lector = csv.DictReader(f)
        writer = csv.writer(g)
        cabecera = ["n", "frame"] + list(ik.reduced_robot.model.names[1:]) + LEG_WAIST_NAMES
        writer.writerow(cabecera)
        reiniciar = False
        frames_malos = 0
        
        for fila in lector:
            if any(fila[c] == "" for c in COLUMNAS_ENTRADA):
                continue

            # --- Brazos: normalización + IK real ---
            N = normalizacion(fila)
            muneca_izq, muneca_der, codo_izq, codo_der = objetivos_brazos(N)
            q_inicial = np.zeros(ik.reduced_robot.model.nq) if reiniciar else None
            angulos_brazos, _ = ik.solve_ik(muneca_izq, muneca_der, codo_izq, codo_der, q_inicial)
            malo = brazo_atascado(ik, angulos_brazos, muneca_izq, muneca_der, codo_izq, codo_der)
            frames_malos = frames_malos + 1 if malo else 0
            reiniciar = frames_malos >= 5          # ~0,17 s seguidos atascado
            if reiniciar:
                frames_malos = 0            
            angulos_brazos_grados = list(np.degrees(angulos_brazos))
            # --- Piernas y cintura: geometría directa ---
            angulos_cuerpo_grados = calcular_piernas_cintura(fila)
            angulos_cuerpo_grados = [float(np.clip(a, *LIMITES[n])) for a, n in zip(angulos_cuerpo_grados, LEG_WAIST_NAMES)]
            writer.writerow([i, fila["frame"]] + angulos_brazos_grados + angulos_cuerpo_grados)
            i += 1

    print(f"{i} filas guardadas en {CSV_SALIDA}")
