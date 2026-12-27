using System.Collections;
using UnityEngine;
using UnityEngine.InputSystem;

// Coloca el robot delante de ti, mirandote, al pulsar un boton
// (grip del mando derecho o tecla R por defecto) y, opcionalmente, al arrancar.
// Mueve la ArticulationBody raiz con TeleportRoot (cambiar el Transform no
// funciona con articulaciones en Play) y desplaza las esferas objetivo con el
// robot para que los brazos no se estiren hacia su posicion antigua.
public class RecolocarRobot : MonoBehaviour
{
    [Header("Referencias")]
    [Tooltip("Main Camera dentro del XR Origin (tu cabeza)")]
    public Transform cabeza;
    [Tooltip("Objeto raiz del robot (g1_29dof_with_hand_rev_1_0)")]
    public Transform robotRoot;
    [Tooltip("Esferas objetivo de los brazos, para moverlas junto con el robot")]
    public Transform[] objetivos;

    [Header("Colocacion")]
    [Tooltip("Distancia horizontal entre tu cabeza y el robot (m)")]
    public float distancia = 0.8f;
    [Tooltip("Giro extra (grados) si el robot no queda mirandote: prueba 0, 90, 180 o -90")]
    public float ajusteYaw = 0f;

    [Header("Cuando recolocar")]
    public bool colocarAlInicio = true;
    [Tooltip("Espera al arrancar para que las gafas ya den la posicion de la cabeza (s)")]
    public float esperaInicio = 1f;
    [Tooltip("Ruta del boton del mando (Input System)")]
    public string bindingMando = "<XRController>{RightHand}/{GripButton}";
    [Tooltip("Tecla para probar sin gafas")]
    public string bindingTeclado = "<Keyboard>/r";

    private ArticulationBody raiz;
    private Quaternion rotacionInicialRaiz;
    private InputAction accion;

    void Awake()
    {
        accion = new InputAction("Recolocar", InputActionType.Button, bindingMando);
        accion.AddBinding(bindingTeclado);
    }

    void OnEnable() => accion?.Enable();
    void OnDisable() => accion?.Disable();

    IEnumerator Start()
    {
        if (cabeza == null || robotRoot == null)
        {
            Debug.LogError("[RecolocarRobot] Falta asignar cabeza o robotRoot.");
            enabled = false;
            yield break;
        }

        foreach (ArticulationBody b in robotRoot.GetComponentsInChildren<ArticulationBody>())
        {
            if (b.isRoot) { raiz = b; break; }
        }
        if (raiz == null)
        {
            Debug.LogError("[RecolocarRobot] No se encontro la ArticulationBody raiz.");
            enabled = false;
            yield break;
        }

        // Orientacion de referencia: la de la pelvis al arrancar (se supone erguida)
        rotacionInicialRaiz = raiz.transform.rotation;
        Debug.Log($"[RecolocarRobot] Raiz: '{raiz.name}'. Pulsa el boton del mando o R para recolocar.");

        if (colocarAlInicio)
        {
            yield return new WaitForSeconds(esperaInicio);
            Recolocar();
        }
    }

    void Update()
    {
        if (raiz != null && accion.WasPressedThisFrame())
            Recolocar();
    }

    public void Recolocar()
    {
        // Direccion de la mirada en horizontal
        Vector3 adelante = Vector3.ProjectOnPlane(cabeza.forward, Vector3.up);
        if (adelante.sqrMagnitude < 1e-4f)
        {
            Debug.LogWarning("[RecolocarRobot] Estas mirando casi en vertical; mira al frente y vuelve a pulsar.");
            return;
        }
        adelante.Normalize();

        Vector3 posAntigua = raiz.transform.position;
        Quaternion rotAntigua = raiz.transform.rotation;

        // Nueva posicion: delante de tu cabeza, a la misma altura que tenia la pelvis
        Vector3 posNueva = cabeza.position + adelante * distancia;
        posNueva.y = posAntigua.y;

        // Nueva orientacion: girado en vertical para mirar hacia ti
        float yaw = Quaternion.LookRotation(-adelante, Vector3.up).eulerAngles.y + ajusteYaw;
        Quaternion rotNueva = Quaternion.Euler(0f, yaw, 0f) * rotacionInicialRaiz;

        raiz.TeleportRoot(posNueva, rotNueva);

        // Mover las esferas con el mismo desplazamiento rigido que el robot
        Quaternion giro = rotNueva * Quaternion.Inverse(rotAntigua);
        if (objetivos != null)
        {
            foreach (Transform t in objetivos)
            {
                if (t == null) continue;
                t.position = posNueva + giro * (t.position - posAntigua);
                t.rotation = giro * t.rotation;
            }
        }

        Debug.Log($"[RecolocarRobot] Robot recolocado en {posNueva:F2}, yaw {yaw:F0} grados.");
    }
}
