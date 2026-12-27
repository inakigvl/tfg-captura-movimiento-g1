using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using UnityEngine;

public class CsvMotionPlayer : MonoBehaviour
{
    [Header("Archivo CSV (arrastrar aqui)")]
    public TextAsset csvFile;

    [Header("Raiz del robot (para buscar las ArticulationBody por nombre)")]
    public GameObject robotRoot;

    [Header("Fotogramas por segundo a los que se grabo el CSV")]
    public float frameRate = 30f;

    [Header("Unidades del CSV (marcar si los angulos estan en radianes)")]
    public bool csvEnRadianes = false;

    [Header("Depuracion")]
    [Tooltip("Articulacion (nombre de columna del CSV) cuyo objetivo y posicion real se registran durante la reproduccion")]
    public string articulacionDebug = "left_elbow_joint";
    [Tooltip("Cada cuantos frames se escribe el log de progreso")]
    public int logCadaNFrames = 30;

    private readonly Dictionary<string, string> csvToUnityName = new Dictionary<string, string>
    {
        { "left_shoulder_pitch_joint",  "left_shoulder_pitch_link" },
        { "left_shoulder_roll_joint",   "left_shoulder_roll_link" },
        { "left_shoulder_yaw_joint",    "left_shoulder_yaw_link" },
        { "left_elbow_joint",           "left_elbow_link" },
        { "left_wrist_roll_joint",      "left_wrist_roll_link" },
        { "left_wrist_pitch_joint",     "left_wrist_pitch_link" },
        { "left_wrist_yaw_joint",       "left_wrist_yaw_link" },
        { "right_shoulder_pitch_joint", "right_shoulder_pitch_link" },
        { "right_shoulder_roll_joint",  "right_shoulder_roll_link" },
        { "right_shoulder_yaw_joint",   "right_shoulder_yaw_link" },
        { "right_elbow_joint",          "right_elbow_link" },
        { "right_wrist_roll_joint",     "right_wrist_roll_link" },
        { "right_wrist_pitch_joint",    "right_wrist_pitch_link" },
        { "right_wrist_yaw_joint",      "right_wrist_yaw_link" },
        { "left_hip_pitch_joint",       "left_hip_pitch_link" },
        { "left_hip_roll_joint",        "left_hip_roll_link" },
        { "left_hip_yaw_joint",         "left_hip_yaw_link" },
        { "left_knee_joint",            "left_knee_link" },
        { "left_ankle_pitch_joint",     "left_ankle_pitch_link" },
        { "left_ankle_roll_joint",      "left_ankle_roll_link" },
        { "right_hip_pitch_joint",      "right_hip_pitch_link" },
        { "right_hip_roll_joint",       "right_hip_roll_link" },
        { "right_hip_yaw_joint",        "right_hip_yaw_link" },
        { "right_knee_joint",           "right_knee_link" },
        { "right_ankle_pitch_joint",    "right_ankle_pitch_link" },
        { "right_ankle_roll_joint",     "right_ankle_roll_link" },
        { "waist_yaw_joint",            "waist_yaw_link" },
        { "waist_roll_joint",           "waist_roll_link" },
        { "waist_pitch_joint",          "waist_pitch_link" },
    };

    private List<ArticulationBody> joints = new List<ArticulationBody>();
    private List<string> jointCsvNames = new List<string>();
    private List<float[]> frames = new List<float[]>();
    private int indiceDebug = -1;

    private const string TAG = "[CsvMotionPlayer]";

    void Start()
    {
        Debug.Log($"{TAG} Start en '{gameObject.name}'");

        // 1) Referencias del Inspector
        if (csvFile == null)
        {
            Debug.LogError($"{TAG} csvFile NO asignado en el Inspector. Se detiene.");
            return;
        }
        if (robotRoot == null)
        {
            Debug.LogError($"{TAG} robotRoot NO asignado en el Inspector. Se detiene.");
            return;
        }
        Debug.Log($"{TAG} CSV: '{csvFile.name}' ({csvFile.text.Length} caracteres). robotRoot: '{robotRoot.name}'. frameRate: {frameRate}. csvEnRadianes: {csvEnRadianes}");

        // 2) Componentes que pueden interferir
        if (robotRoot.GetComponent("Controller") != null)
            Debug.LogWarning($"{TAG} El robot todavia tiene el componente 'Controller' del URDF Importer: puede pisar los drives (rigidez/fuerza).");

        DiagnosticarRaiz();

        ParseCsv();

        if (joints.Count == 0 || frames.Count == 0)
        {
            Debug.LogError($"{TAG} Nada que reproducir (articulaciones: {joints.Count}, frames: {frames.Count}).");
            return;
        }

        StartCoroutine(PlayOnce());
    }

    private void DiagnosticarRaiz()
    {
        ArticulationBody raiz = robotRoot.GetComponentInChildren<ArticulationBody>();
        if (raiz == null)
        {
            Debug.LogError($"{TAG} No hay ninguna ArticulationBody bajo robotRoot.");
            return;
        }
        Debug.Log($"{TAG} Primera ArticulationBody: '{raiz.name}', isRoot={raiz.isRoot}, immovable={raiz.immovable}, useGravity={raiz.useGravity}");
        if (raiz.isRoot && !raiz.immovable)
            Debug.LogWarning($"{TAG} La raiz NO es immovable: el robot puede caerse por la gravedad.");
    }

    private void ParseCsv()
    {
        string[] lines = csvFile.text.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
        Debug.Log($"{TAG} Lineas no vacias en el CSV: {lines.Length} (1 cabecera + {lines.Length - 1} frames)");

        if (lines.Length < 2)
        {
            Debug.LogError($"{TAG} El CSV no tiene filas de datos.");
            return;
        }

        string[] headers = lines[0].Split(',');
        Debug.Log($"{TAG} Cabecera ({headers.Length} columnas): {lines[0]}");

        List<int> validColumnIndices = new List<int>();
        List<string> ignoradas = new List<string>();

        for (int col = 0; col < headers.Length; col++)
        {
            string csvName = headers[col].Trim();

            // Columnas que no son articulaciones (tiempo, frame...): se ignoran
            if (!csvToUnityName.TryGetValue(csvName, out string unityName))
            {
                ignoradas.Add(csvName);
                continue;
            }

            Transform jointTransform = FindDeepChild(robotRoot.transform, unityName);
            if (jointTransform == null)
            {
                Debug.LogWarning($"{TAG} No se encontró el link '{unityName}' para la columna '{csvName}'");
                continue;
            }

            ArticulationBody body = jointTransform.GetComponent<ArticulationBody>();
            if (body == null)
            {
                Debug.LogWarning($"{TAG} '{unityName}' no tiene ArticulationBody");
                continue;
            }

            // Estado del drive: si stiffness o forceLimit son 0, el target no tiene efecto
            ArticulationDrive d = body.xDrive;
            string aviso = (d.stiffness <= 0f || d.forceLimit <= 0f) ? "  <-- stiffness o forceLimit a 0: NO se movera" : "";
            Debug.Log($"{TAG} OK '{csvName}' -> '{unityName}' | tipo={body.jointType}, dof={body.dofCount}, " +
                      $"stiffness={d.stiffness}, damping={d.damping}, forceLimit={d.forceLimit}, " +
                      $"limites=[{d.lowerLimit}, {d.upperLimit}] grados{aviso}");

            if (csvName == articulacionDebug) indiceDebug = joints.Count;

            joints.Add(body);
            jointCsvNames.Add(csvName);
            validColumnIndices.Add(col);
        }

        if (ignoradas.Count > 0)
            Debug.Log($"{TAG} Columnas ignoradas (no son articulaciones): {string.Join(", ", ignoradas)}");

        Debug.Log($"{TAG} Articulaciones mapeadas: {joints.Count} de {csvToUnityName.Count} esperadas");
        if (indiceDebug < 0)
            Debug.LogWarning($"{TAG} La articulacion de depuracion '{articulacionDebug}' no esta entre las mapeadas.");

        // Lectura de frames, con minimos y maximos por columna para comprobar unidades
        int n = validColumnIndices.Count;
        float[] min = new float[n];
        float[] max = new float[n];
        for (int i = 0; i < n; i++) { min[i] = float.MaxValue; max[i] = float.MinValue; }
        int fallosParseo = 0;
        int filasCortas = 0;

        frames = new List<float[]>(lines.Length - 1);
        for (int row = 1; row < lines.Length; row++)
        {
            string[] values = lines[row].Split(',');
            float[] frameAngles = new float[n];

            for (int i = 0; i < n; i++)
            {
                int col = validColumnIndices[i];

                if (col >= values.Length)
                {
                    filasCortas++;
                    continue;
                }

                if (float.TryParse(values[col], NumberStyles.Float, CultureInfo.InvariantCulture, out float angle))
                {
                    frameAngles[i] = angle;
                    if (angle < min[i]) min[i] = angle;
                    if (angle > max[i]) max[i] = angle;
                }
                else
                {
                    fallosParseo++;
                    if (fallosParseo <= 5)
                        Debug.LogWarning($"{TAG} No se pudo leer '{values[col]}' (fila {row}, columna '{jointCsvNames[i]}')");
                }
            }

            frames.Add(frameAngles);
        }

        Debug.Log($"{TAG} Frames leidos: {frames.Count}. Duracion esperada: {frames.Count / frameRate:F2} s. " +
                  $"Valores no leidos: {fallosParseo}. Celdas que faltan en filas cortas: {filasCortas}");

        // Rango de cada articulacion: si casi todo esta entre -3.2 y 3.2, probablemente son radianes
        StringBuilder sb = new StringBuilder($"{TAG} Rango de valores por articulacion (unidades del CSV):\n");
        float maxAbsGlobal = 0f;
        for (int i = 0; i < n; i++)
        {
            sb.AppendLine($"   {jointCsvNames[i]}: min={min[i]:F3}, max={max[i]:F3}, recorrido={max[i] - min[i]:F3}");
            maxAbsGlobal = Mathf.Max(maxAbsGlobal, Mathf.Abs(min[i]), Mathf.Abs(max[i]));
        }
        Debug.Log(sb.ToString());

        if (maxAbsGlobal <= 3.2f && !csvEnRadianes)
            Debug.LogWarning($"{TAG} El valor absoluto maximo del CSV es {maxAbsGlobal:F3}: parece estar en RADIANES, pero csvEnRadianes=false. Se aplicarian como grados (movimiento casi imperceptible).");
    }

    private IEnumerator PlayOnce()
    {
        float frameDuration = 1f / frameRate;
        float t0 = Time.time;
        Debug.Log($"{TAG} Empieza la reproduccion ({frames.Count} frames)");

        for (int f = 0; f < frames.Count; f++)
        {
            float[] frameAngles = frames[f];
            for (int i = 0; i < joints.Count; i++)
            {
                SetJointTarget(joints[i], frameAngles[i]);
            }

            if (indiceDebug >= 0 && logCadaNFrames > 0 && f % logCadaNFrames == 0)
            {
                ArticulationBody j = joints[indiceDebug];
                // jointPosition se da en radianes para articulaciones de rotacion
                float realGrados = j.dofCount > 0 ? j.jointPosition[0] * Mathf.Rad2Deg : float.NaN;
                Debug.Log($"{TAG} Frame {f}/{frames.Count} (t={Time.time - t0:F2} s) | {articulacionDebug}: " +
                          $"objetivo={j.xDrive.target:F2} grados, real={realGrados:F2} grados");
            }

            yield return new WaitForSeconds(frameDuration);
        }

        Debug.Log($"{TAG} Fin de la reproduccion. Tiempo real: {Time.time - t0:F2} s (esperado {frames.Count * frameDuration:F2} s)");
    }

    private void SetJointTarget(ArticulationBody joint, float angle)
    {
        ArticulationDrive drive = joint.xDrive;
        drive.target = csvEnRadianes ? angle * Mathf.Rad2Deg : angle;
        joint.xDrive = drive;
    }

    private Transform FindDeepChild(Transform parent, string name)
    {
        foreach (Transform child in parent)
        {
            if (child.name == name) return child;
            Transform result = FindDeepChild(child, name);
            if (result != null) return result;
        }
        return null;
    }
}