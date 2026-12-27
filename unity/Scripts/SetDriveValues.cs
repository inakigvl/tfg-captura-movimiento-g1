using UnityEngine;

public class SetDriveValues : MonoBehaviour
{
    public float stiffness = 100f;
    public float damping = 800f;

    [ContextMenu("Aplicar a todas las articulaciones")]
    public void ApplyToAllJoints()
    {
        // Busca todos los ArticulationBody en este objeto y sus hijos
        ArticulationBody[] allJoints = GetComponentsInChildren<ArticulationBody>();

        foreach (ArticulationBody joint in allJoints)
        {
            ArticulationDrive drive = joint.xDrive;
            drive.stiffness = stiffness;
            drive.damping = damping;
            joint.xDrive = drive;
        }

        Debug.Log("Aplicado Stiffness=" + stiffness + " y Damping=" + damping + " a " + allJoints.Length + " articulaciones.");
    }
}