using UnityEngine;

// IK de un brazo del G1 por jacobiano (minimos cuadrados amortiguados, DLS).
// Cada FixedUpdate mueve las articulaciones un poco para acercar la mano
// al objeto "objetivo" (la esfera que agarras con el mando).
// Pon un componente por brazo (lado = "left" y lado = "right").
public class BrazoIK : MonoBehaviour
{
    [Header("Referencias")]
    public Transform robotRoot;
    [Tooltip("\"left\" o \"right\"")]
    public string lado = "left";
    [Tooltip("Objeto que agarras con el mando (esfera con XR Grab Interactable)")]
    public Transform objetivo;
    [Tooltip("Punto de la mano respecto al ultimo link de la muneca, en sus ejes locales")]
    public Vector3 offsetEfector = Vector3.zero;
    [Tooltip("Al arrancar, coloca el objetivo sobre la mano del robot")]
    public bool colocarObjetivoEnMano = true;

    [Header("Articulaciones usadas")]
    [Tooltip("Desmarcado: solo hombro (3) + codo (1) para la posicion; las munecas quedan quietas")]
    public bool usarMunecas = false;

    [Header("Ajuste del IK")]
    [Tooltip("Amortiguamiento DLS (m). Mas alto = mas estable cerca de singularidades, pero sigue peor")]
    public float lambda = 0.05f;
    [Tooltip("Fraccion del paso calculado que se aplica cada FixedUpdate (0-1)")]
    public float ganancia = 0.5f;
    [Tooltip("Cambio maximo por articulacion y FixedUpdate (grados)")]
    public float pasoMaxGrados = 3f;
    [Tooltip("Por debajo de este error (m) no se corrige")]
    public float toleranciaMetros = 0.003f;

    [Header("Drives")]
    public float rigidez = 10000f;
    public float amortiguamiento = 100f;
    [Tooltip("Desactiva la gravedad de todo el robot para que los brazos no se caigan")]
    public bool desactivarGravedad = true;

    private static readonly string[] Sufijos =
    {
        "shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link",
        "elbow_link",
        "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link",
    };

    private ArticulationBody[] arts;
    private float[] objetivoGrados;   // ultimo target enviado a cada drive
    private int nUsadas;
    private Transform efector;

    void Start()
    {
        if (robotRoot == null || objetivo == null)
        {
            Debug.LogError($"[BrazoIK {lado}] Falta asignar robotRoot u objetivo.");
            enabled = false;
            return;
        }

        if (desactivarGravedad)
            foreach (ArticulationBody b in robotRoot.GetComponentsInChildren<ArticulationBody>())
                b.useGravity = false;

        arts = new ArticulationBody[Sufijos.Length];
        objetivoGrados = new float[Sufijos.Length];

        for (int i = 0; i < Sufijos.Length; i++)
        {
            string nombre = $"{lado}_{Sufijos[i]}";
            Transform t = BuscarHijo(robotRoot, nombre);
            arts[i] = t != null ? t.GetComponent<ArticulationBody>() : null;
            if (arts[i] == null)
            {
                Debug.LogError($"[BrazoIK {lado}] No se encontro ArticulationBody en '{nombre}'.");
                enabled = false;
                return;
            }

            ArticulationDrive d = arts[i].xDrive;
            d.stiffness = rigidez;
            d.damping = amortiguamiento;
            d.forceLimit = float.MaxValue;
            // Se parte de la postura actual
            objetivoGrados[i] = arts[i].jointPosition[0] * Mathf.Rad2Deg;
            d.target = objetivoGrados[i];
            arts[i].xDrive = d;
        }

        nUsadas = usarMunecas ? 7 : 4;
        efector = arts[6].transform;

        if (colocarObjetivoEnMano)
            objetivo.position = PuntoEfector();

        Debug.Log($"[BrazoIK {lado}] Listo. Articulaciones usadas: {nUsadas}.");
    }

    private Vector3 PuntoEfector() => efector.TransformPoint(offsetEfector);

    void FixedUpdate()
    {
        Vector3 p = PuntoEfector();
        Vector3 e = objetivo.position - p;
        if (e.magnitude < toleranciaMetros) return;

        // Jacobiano geometrico de posicion: columna i = eje_i x (p - origen_i)
        // El eje de giro de un ArticulationBody de rotacion es el X de su anchor.
        Vector3[] J = new Vector3[nUsadas];
        for (int i = 0; i < nUsadas; i++)
        {
            ArticulationBody a = arts[i];
            Vector3 eje = a.transform.rotation * a.anchorRotation * Vector3.right;
            Vector3 origen = a.transform.TransformPoint(a.anchorPosition);
            J[i] = Vector3.Cross(eje, p - origen);
        }

        // DLS: dq = J^T (J J^T + lambda^2 I)^-1 e
        Matrix4x4 A = Matrix4x4.identity;
        for (int r = 0; r < 3; r++)
        {
            for (int c = 0; c < 3; c++)
            {
                float s = 0f;
                for (int i = 0; i < nUsadas; i++) s += J[i][r] * J[i][c];
                A[r, c] = s + (r == c ? lambda * lambda : 0f);
            }
        }
        Vector3 y = A.inverse.MultiplyVector(e);

        for (int i = 0; i < nUsadas; i++)
        {
            float dqGrados = ganancia * Vector3.Dot(J[i], y) * Mathf.Rad2Deg;
            dqGrados = Mathf.Clamp(dqGrados, -pasoMaxGrados, pasoMaxGrados);

            ArticulationDrive d = arts[i].xDrive;
            float nuevo = objetivoGrados[i] + dqGrados;
            if (arts[i].twistLock == ArticulationDofLock.LimitedMotion)
                nuevo = Mathf.Clamp(nuevo, d.lowerLimit, d.upperLimit);

            objetivoGrados[i] = nuevo;
            d.target = nuevo;
            arts[i].xDrive = d;
        }
    }

    private static Transform BuscarHijo(Transform padre, string nombre)
    {
        foreach (Transform hijo in padre)
        {
            if (hijo.name == nombre) return hijo;
            Transform r = BuscarHijo(hijo, nombre);
            if (r != null) return r;
        }
        return null;
    }

    // Dibuja en la vista Scene la mano y el objetivo para depurar
    void OnDrawGizmos()
    {
        if (efector == null || objetivo == null) return;
        Gizmos.color = Color.yellow;
        Gizmos.DrawWireSphere(PuntoEfector(), 0.02f);
        Gizmos.DrawLine(PuntoEfector(), objetivo.position);
    }
}
