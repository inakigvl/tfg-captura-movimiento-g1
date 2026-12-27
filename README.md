# Captura de movimiento para la teleoperación del Unitree G1

Código del Trabajo de Fin de Grado *Evaluación e implementación de sistemas de captura de movimiento para la teleoperación de robots humanoides* (Grado en Ingeniería en Tecnologías Industriales, ETSII, Universidad Politécnica de Madrid).

- Autor: Iñaki
- Tutor: Antonio Barrientos Cruz · Cotutor: Christyan Cruz Ulloa
- Realizado en el Centro de Automática y Robótica (CAR), en colaboración con Repsol.

El trabajo compara tres formas de capturar el movimiento de una persona para que lo repita un robot humanoide Unitree G1 (29 grados de libertad): visión con MediaPipe, captura óptica con OptiTrack (que sirve también de referencia) y un traje de IMUs propio.

## Estructura

| Carpeta | Contenido |
| --- | --- |
| `mediapipe/` | Vídeo o cámara → MediaPipe Pose → normalización a las proporciones del G1 → ángulos articulares (IK de brazos con `xr_teleoperate`). Versión en tiempo real con envío por UDP. Medida de tiempos por etapa. |
| `unity/` | Scripts de Unity: reproducción de un CSV de ángulos en el modelo del G1 y teleoperación en realidad virtual (los brazos del robot siguen a los mandos, en modo espejo, mediante IK por jacobiano). |
| `imus/firmware/` | Firmware de los nodos (ESP32-S3 + BNO055) y de la central, comunicados por ESP-NOW a ~100 Hz. Pruebas iniciales del BNO055 por serie. |
| `imus/pc/` | Recepción de los datos de la central, IK por orientaciones y envío a Isaac Lab. |
| `isaaclab/` | G1 en Isaac Lab: reproducción de un CSV de ángulos, control en tiempo real por UDP y emisor de prueba. |
| `optitrack/` | Herramientas para tomas de MOCAP4ROS2: exportar los marcadores (también los sin etiquetar), etiquetarlos y reproducir el esqueleto en RViz o en vídeo. |
| `camaras_arena/` | Calibración de las cámaras del CAR Arena en coordenadas de OptiTrack, extracción 2D con MediaPipe y triangulación entre cámaras. |
| `pcb/` | Proyecto de KiCad de la placa de los nodos (esquema y PCB) y librería propia de símbolos y huellas. |

## Requisitos

- Python 3.11 o posterior con `numpy`, `opencv-python`, `pandas` y `matplotlib`.
- MediaPipe ≥ 0.10.30 (API Tasks). Los modelos `pose_landmarker_*.task` y `hand_landmarker.task` se descargan de la web de MediaPipe y no se incluyen en el repositorio.
- Para el IK de brazos: [`xr_teleoperate`](https://github.com/unitreerobotics/xr_teleoperate) y `pinocchio` con CasADi. La ruta de `xr_teleoperate` se indica con la variable de entorno `XR_TELEOP`. Hace falta sustituir su `robot_arm_ik.py` por la versión modificada de `third_party/xr_teleoperate/`, que añade los codos.
- Para OptiTrack: ROS 2 Humble y MOCAP4ROS2 (Motive 2.3.6.1, NatNet 3.1).
- Firmware: Arduino IDE con el núcleo de ESP32 y las librerías *Adafruit BNO055* y *Adafruit Unified Sensor*.

## Uso rápido

MediaPipe sobre un vídeo y paso a ángulos del robot:

```
python mediapipe/video_pose_csv.py video.mp4 pose.csv
cd <xr_teleoperate>/teleop
python <repo>/mediapipe/ik_normalizado.py pose.csv angulos_robot.csv
```

El CSV de ángulos se carga en Unity con `CsvMotionPlayer`.

Tiempo real (webcam → G1 en Isaac Lab), en dos terminales:

```
isaaclab.bat -p isaaclab\g1_tiempo_real.py
cd <xr_teleoperate>/teleop
python <repo>/mediapipe/captura_en_vivo_udp.py --modelo pose_landmarker_full.task
```

Calibración de una cámara del CAR Arena y triangulación:

```
python camaras_arena/marcar_puntos.py inicio_90.png
python camaras_arena/marcar_cruces.py inicio_90.png
python camaras_arena/calibrar_camara.py inicio_90_puntos.csv 1920 1080
python camaras_arena/extraer_2d.py sesion_90.mp4 30
python camaras_arena/triangular.py sesion_90_2d.csv inicio_90_calib.npz 30 sesion_89_2d.csv inicio_89_calib.npz 25 --desfase 32 --margen 3
```

Cada script explica sus opciones en la cabecera.

## Datos

Los vídeos y las tomas completas de OptiTrack no se incluyen por su tamaño y porque aparecen personas.

## Licencia

Apache 2.0 (ver `LICENSE`). Los scripts de `isaaclab/` parten de los tutoriales de Isaac Lab (BSD-3-Clause, ver `isaaclab/LICENSE-IsaacLab`). `third_party/xr_teleoperate/robot_arm_ik.py` es un archivo de xr_teleoperate (© Unitree Robotics, Apache 2.0) modificado; ver `NOTICE`.
