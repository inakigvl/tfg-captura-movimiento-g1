using UnityEngine;

// Da rigidez a TODAS las articulaciones del robot y las lleva a 0 grados
// (postura neutra). BrazoIK sobrescribe despues los objetivos de los brazos,
// asi que las piernas, la cintura y los dedos se quedan quietos y los brazos
// siguen a las esferas.
public class MantenerPostura : MonoBehaviour
{
    public Transform robotRoot;
    public float rigidez = 10000f;
    public float amortiguamiento = 100f;

    void Start()
    {
        if (robotRoot == null)
        {
            Debug.LogError("[MantenerPostura] Falta asignar robotRoot.");
            return;
        }

        int n = 0;
        foreach (ArticulationBody b in robotRoot.GetComponentsInChildren<ArticulationBody>())
        {
            if (b.isRoot || b.jointType == ArticulationJointType.FixedJoint) continue;

            ArticulationDrive d = b.xDrive;
            d.stiffness = rigidez;
            d.damping = amortiguamiento;
            d.forceLimit = float.MaxValue;
            d.target = 0f;
            b.xDrive = d;
            n++;
        }
        Debug.Log($"[MantenerPostura] {n} articulaciones fijadas en postura neutra.");
    }
}
