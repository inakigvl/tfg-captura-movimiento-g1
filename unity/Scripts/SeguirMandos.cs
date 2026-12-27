using UnityEngine;
using UnityEngine.InputSystem;

// Mueve las esferas objetivo de los brazos para que las manos del robot
// imiten las tuyas en modo ESPEJO, con el robot mirandote de frente.
//
// En cada frame, para cada mano:
//   1. Estima tu hombro a partir de las gafas.
//   2. Calcula el vector hombro -> mando.
//   3. Lo refleja respecto al plano entre tu y el robot (espejo).
//   4. Lo escala por (alcance del robot / tu alcance).
//   5. Lo suma al hombro del robot que tienes enfrente y coloca ahi la esfera.
// BrazoIK se encarga despues de llevar la mano del robot a la esfera.
public class SeguirMandos : MonoBehaviour
{
    [Header("Referencias")]
    [Tooltip("Main Camera dentro del XR Origin")]
    public Transform cabeza;
    [Tooltip("Objeto Left Controller del XR Origin")]
    public Transform mandoIzq;
    [Tooltip("Objeto Right Controller del XR Origin")]
    public Transform mandoDer;
    [Tooltip("Raiz del robot (g1_29dof_with_hand_rev_1_0)")]
    public Transform robotRoot;
    [Tooltip("Esfera objetivo del brazo IZQUIERDO del robot")]
    public Transform objetivoRobotIzq;
    [Tooltip("Esfera objetivo del brazo DERECHO del robot")]
    public Transform objetivoRobotDer;

    [Header("Tu cuerpo (valores orientativos, ajustalos)")]
    [Tooltip("Distancia vertical de los ojos a los hombros (m)")]
    public float bajadaHombros = 0.25f;
    [Tooltip("Mitad de la distancia entre tus hombros (m)")]
    public float mitadAnchoHombros = 0.18f;
    [Tooltip("Tu alcance hombro-mando con el brazo estirado (m). Se sobrescribe al calibrar")]
    public float alcanceUsuario = 0.6f;

    [Header("Robot")]
    [Tooltip("Si es > 0 se usa este valor; si es 0 se mide del modelo al arrancar")]
    public float alcanceRobotManual = 0f;

    [Header("Comportamiento")]
    public bool seguirAlInicio = false;
    [Tooltip("0 = sin suavizado; cerca de 1 = muy suave pero con retraso")]
    [Range(0f, 0.95f)] public float suavizado = 0f;
    [Tooltip("Desactiva el agarre de las esferas mientras se siguen los mandos")]
    public bool bloquearAgarreAlSeguir = true;

    [Header("Botones (Input System)")]
    public string bindingActivarMando = "<XRController>{LeftHand}/{MenuButton}";
    public string bindingActivarTeclado = "<Keyboard>/space";
    public string bindingCalibrarMando = "<XRController>{LeftHand}/{GripButton}";
    public string bindingCalibrarTeclado = "<Keyboard>/c";

    private Transform hombroRobotIzq, hombroRobotDer, pelvis;
    private float alcanceRobot;
    private bool siguiendo;
    private InputAction accionActivar, accionCalibrar;
    private const string TAG = "[SeguirMandos]";

    void Awake()
    {
        accionActivar = new InputAction("ActivarSeguimiento", InputActionType.Button, bindingActivarMando);
        accionActivar.AddBinding(bindingActivarTeclado);
        accionCalibrar = new InputAction("Calibrar", InputActionType.Button, bindingCalibrarMando);
        accionCalibrar.AddBinding(bindingCalibrarTeclado);
    }

    void OnEnable() { accionActivar?.Enable(); accionCalibrar?.Enable(); }
    void OnDisable() { accionActivar?.Disable(); accionCalibrar?.Disable(); }

    void Start()
    {
        if (cabeza == null || mandoIzq == null || mandoDer == null || robotRoot == null ||
            objetivoRobotIzq == null || objetivoRobotDer == null)
        {
            Debug.LogError($"{TAG} Faltan referencias en el Inspector.");
            enabled = false;
            return;
        }

        hombroRobotIzq = BuscarHijo(robotRoot, "left_shoulder_pitch_link");
        hombroRobotDer = BuscarHijo(robotRoot, "right_shoulder_pitch_link");
        Transform codoIzq = BuscarHijo(robotRoot, "left_elbow_link");
        Transform munecaIzq = BuscarHijo(robotRoot, "left_wrist_yaw_link");
        pelvis = BuscarHijo(robotRoot, "pelvis");

        if (hombroRobotIzq == null || hombroRobotDer == null || codoIzq == null || munecaIzq == null || pelvis == null)
        {
            Debug.LogError($"{TAG} No se encontraron los links del robot (hombros, codo, muneca o pelvis).");
            enabled = false;
            return;
        }

        // Alcance del robot: hombro -> codo -> muneca (aproximado, por distancias entre links)
        float medido = Vector3.Distance(hombroRobotIzq.position, codoIzq.position) +
                       Vector3.Distance(codoIzq.position, munecaIzq.position);
        alcanceRobot = alcanceRobotManual > 0f ? alcanceRobotManual : medido;
        Debug.Log($"{TAG} Alcance del robot medido: {medido:F3} m. Usado: {alcanceRobot:F3} m. " +
                  $"Tu alcance: {alcanceUsuario:F3} m. Escala: {alcanceRobot / alcanceUsuario:F3}");

        siguiendo = seguirAlInicio;
        AplicarBloqueoAgarre();
        Debug.Log($"{TAG} Listo. Espacio / boton de menu izquierdo = activar o pausar. " +
                  "C / grip izquierdo = calibrar (brazos estirados al frente).");
    }

    void Update()
    {
        if (accionCalibrar.WasPressedThisFrame()) Calibrar();

        if (accionActivar.WasPressedThisFrame())
        {
            siguiendo = !siguiendo;
            AplicarBloqueoAgarre();
            Debug.Log($"{TAG} Seguimiento {(siguiendo ? "ACTIVADO" : "PAUSADO")}.");
        }

        if (!siguiendo) return;

        CalcularMarco(out Vector3 adelanteUsuario, out Vector3 derechaUsuario);

        // Hombro del robot que queda a TU derecha (espejo: tu mano derecha lo mueve)
        bool izqRobotATuDerecha =
            Vector3.Dot(hombroRobotIzq.position - hombroRobotDer.position, derechaUsuario) > 0f;
        Transform hombroATuDerecha = izqRobotATuDerecha ? hombroRobotIzq : hombroRobotDer;
        Transform hombroATuIzquierda = izqRobotATuDerecha ? hombroRobotDer : hombroRobotIzq;
        Transform objetivoATuDerecha = izqRobotATuDerecha ? objetivoRobotIzq : objetivoRobotDer;
        Transform objetivoATuIzquierda = izqRobotATuDerecha ? objetivoRobotDer : objetivoRobotIzq;

        float escala = alcanceRobot / Mathf.Max(alcanceUsuario, 0.1f);

        Colocar(mandoDer, +1f, hombroATuDerecha, objetivoATuDerecha, adelanteUsuario, derechaUsuario, escala);
        Colocar(mandoIzq, -1f, hombroATuIzquierda, objetivoATuIzquierda, adelanteUsuario, derechaUsuario, escala);
    }

    // Marco horizontal: "adelante" = de tu cabeza hacia la pelvis del robot
    private void CalcularMarco(out Vector3 adelante, out Vector3 derecha)
    {
        adelante = Vector3.ProjectOnPlane(pelvis.position - cabeza.position, Vector3.up);
        if (adelante.sqrMagnitude < 1e-4f)
            adelante = Vector3.ProjectOnPlane(cabeza.forward, Vector3.up);
        adelante.Normalize();
        derecha = Vector3.Cross(Vector3.up, adelante);
    }

    private Vector3 HombroUsuario(float lado, Vector3 derecha)
    {
        return cabeza.position + Vector3.down * bajadaHombros + derecha * (lado * mitadAnchoHombros);
    }

    private void Colocar(Transform mando, float lado, Transform hombroRobot, Transform objetivo,
                         Vector3 adelante, Vector3 derecha, float escala)
    {
        Vector3 brazo = mando.position - HombroUsuario(lado, derecha);

        // Espejo: se invierte la componente "hacia el robot"
        Vector3 reflejado = brazo - 2f * Vector3.Dot(brazo, adelante) * adelante;

        Vector3 destino = hombroRobot.position + reflejado * escala;
        objetivo.position = suavizado > 0f
            ? Vector3.Lerp(destino, objetivo.position, suavizado)
            : destino;
    }

    private void Calibrar()
    {
        CalcularMarco(out _, out Vector3 derecha);
        float dDer = Vector3.Distance(mandoDer.position, HombroUsuario(+1f, derecha));
        float dIzq = Vector3.Distance(mandoIzq.position, HombroUsuario(-1f, derecha));
        alcanceUsuario = 0.5f * (dDer + dIzq);
        Debug.Log($"{TAG} Calibrado: derecho {dDer:F3} m, izquierdo {dIzq:F3} m, alcance {alcanceUsuario:F3} m. " +
                  $"Escala: {alcanceRobot / alcanceUsuario:F3}");
    }

    private void AplicarBloqueoAgarre()
    {
        if (!bloquearAgarreAlSeguir) return;
        foreach (Transform t in new[] { objetivoRobotIzq, objetivoRobotDer })
        {
            // Por nombre, para no depender del namespace de la version del XR Interaction Toolkit
            if (t.GetComponent("XRGrabInteractable") is Behaviour agarre)
                agarre.enabled = !siguiendo;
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
}
