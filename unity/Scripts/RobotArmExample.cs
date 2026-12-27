using UnityEngine;

public class RobotArmExample : MonoBehaviour
{
    // Array de articulaciones que queremos controlar, en orden
    public ArticulationBody[] joints;

    // Ángulos objetivo para cada articulación (en grados), mismo orden que 'joints'
    public float[] targetAngles;

    void Start()
    {
    }

    void Update()
    {
        // Ejemplo 2: en cada frame, mandamos todas las articulaciones
        // hacia los ángulos guardados en targetAngles (útil si luego
        // rellenas targetAngles desde datos de captura de movimiento)
        for (int i = 0; i < joints.Length; i++)
        {
            if (i < targetAngles.Length)
            {
                SetJointTarget(joints[i], targetAngles[i]);
            }
        }
    }

    // Función auxiliar: fija el ángulo objetivo de una articulación
    void SetJointTarget(ArticulationBody joint, float angleDegrees)
    {
        ArticulationDrive drive = joint.xDrive;
        drive.target = angleDegrees;
        joint.xDrive = drive;
    }
/*
    // Ejemplo 3: mover suavemente de un ángulo a otro a lo largo del tiempo
    // (interpolación), en vez de saltar directamente
    public System.Collections.IEnumerator MoveJointSmoothly(ArticulationBody joint, float from, float to, float duration)
    {
        float elapsed = 0f;
        while (elapsed < duration)
        {
            float t = elapsed / duration;
            float currentAngle = Mathf.Lerp(from, to, t);
            SetJointTarget(joint, currentAngle);
            elapsed += Time.deltaTime;
            yield return null;
        }
        SetJointTarget(joint, to); // aseguramos que llega exactamente al valor final
    }*/
}