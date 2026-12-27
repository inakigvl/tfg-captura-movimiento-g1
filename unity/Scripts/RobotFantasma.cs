using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;

// Robot "fantasma" al estilo MoveIt.
//
// Idea: los scripts de mando (BrazoIK, MantenerPostura, SeguirMandos...) mueven
// el FANTASMA (copia translucida). Este script decide cuando y como el robot
// REAL (solido) copia lo que hace el fantasma:
//   - Directo:    el real copia al fantasma en cada paso (solo sirve para validar).
//   - Retraso:    el real repite lo que hizo el fantasma hace N segundos,
//                 asi el fantasma "va por delante" y ves lo que viene.
//   - Confirmar:  el real se queda quieto; al pulsar el boton se mueve suavemente
//                 hasta la postura actual del fantasma (como "Execute" en MoveIt).
// Ademas colorea cada eslabon del fantasma segun lo "adecuado" del movimiento:
//   verde = bien, amarillo = cerca de un limite articular, rojo = velocidad excesiva
//   o en el limite.
public class RobotFantasma : MonoBehaviour
{
    public enum Modo { Directo, Retraso, Confirmar }

    [Header("Robots")]
    [Tooltip("Copia del robot que mueven los scripts de mando (BrazoIK, MantenerPostura...)")]
    public Transform robotFantasma;
    [Tooltip("Robot que se ve solido y ejecuta el movimiento")]
    public Transform robotReal;
    [Tooltip("Material URP Lit con Surface Type = Transparent y alfa bajo")]
    public Material materialFantasma;

    [Header("Modo")]
    public Modo modo = Modo.Retraso;
    [Tooltip("Modo Retraso: segundos que el real va por detras del fantasma")]
    public float retrasoSegundos = 1.0f;
    [Tooltip("Modo Confirmar: tiempo que tarda el real en llegar a la postura del fantasma (s)")]
    public float duracionEjecucion = 1.5f;
    public string bindingConfirmarMando = "<XRController>{RightHand}/{MenuButton}";
    public string bindingConfirmarTeclado = "<Keyboard>/enter";

    [Header("Validacion (valores orientativos)")]
    [Tooltip("Amarillo si la articulacion esta a menos de estos grados de su limite")]
    public float margenLimiteGrados = 10f;
    [Tooltip("Rojo si la articulacion esta a menos de estos grados de su limite")]
    public float margenCriticoGrados = 2f;
    [Tooltip("Rojo si el objetivo cambia mas rapido que esto (grados/s)")]
    public float velocidadMaxGradosS = 180f;
    public Color colorBien = new Color(0.2f, 0.9f, 0.3f, 0.35f);
    public Color colorAviso = new Color(1f, 0.85f, 0.1f, 0.45f);
    public Color colorMal = new Color(1f, 0.15f, 0.1f, 0.55f);

    [Header("Drives del robot real")]
    public float rigidez = 10000f;
    public float amortiguamiento = 100f;

    // ------------------------------------------------------------------ interno
    private class Par
    {
        public string nombre;
        public ArticulationBody fantasma, real;
        public Renderer[] renderers;
        public float objetivoAnterior;
    }

    private readonly List<Par> pares = new List<Par>();
    private ArticulationBody raizFantasma, raizReal;
    private readonly Queue<(float t, float[] q)> historial = new Queue<(float, float[])>();
    private float[] inicioEjecucion, finEjecucion;
    private float tInicioEjecucion = -1f;
    private InputAction accionConfirmar;
    private MaterialPropertyBlock mpb;
    private static readonly int IdColorBase = Shader.PropertyToID("_BaseColor");   // URP Lit
    private const string TAG = "[RobotFantasma]";

    void Awake()
    {
        accionConfirmar = new InputAction("Confirmar", InputActionType.Button, bindingConfirmarMando);
        accionConfirmar.AddBinding(bindingConfirmarTeclado);
        mpb = new MaterialPropertyBlock();
    }

    void OnEnable() => accionConfirmar?.Enable();
    void OnDisable() => accionConfirmar?.Disable();

    void Start()
    {
        if (robotFantasma == null || robotReal == null)
        {
            Debug.LogError($"{TAG} Asigna robotFantasma y robotReal.");
            enabled = false;
            return;
        }

        var reales = new Dictionary<string, ArticulationBody>();
        foreach (var ab in robotReal.GetComponentsInChildren<ArticulationBody>())
        {
            if (ab.isRoot) { raizReal = ab; continue; }
            if (ab.jointType == ArticulationJointType.FixedJoint) continue;
            reales[ab.name] = ab;

            ArticulationDrive d = ab.xDrive;
            d.stiffness = rigidez;
            d.damping = amortiguamiento;
            d.forceLimit = float.MaxValue;
            ab.xDrive = d;
        }
        foreach (var ab in robotReal.GetComponentsInChildren<ArticulationBody>()) ab.useGravity = false;

        foreach (var ab in robotFantasma.GetComponentsInChildren<ArticulationBody>())
        {
            ab.useGravity = false;
            if (ab.isRoot) { raizFantasma = ab; continue; }
            if (ab.jointType == ArticulationJointType.FixedJoint) continue;
            if (!reales.TryGetValue(ab.name, out ArticulationBody real)) continue;

            // Renderers que pertenecen a ESTE eslabon (no a los hijos)
            var propios = new List<Renderer>();
            foreach (var r in ab.GetComponentsInChildren<Renderer>())
                if (r.GetComponentInParent<ArticulationBody>() == ab) propios.Add(r);

            pares.Add(new Par { nombre = ab.name, fantasma = ab, real = real,
                                renderers = propios.ToArray(), objetivoAnterior = ab.xDrive.target });
        }

        // Aspecto translucido para todo el fantasma
        if (materialFantasma != null)
        {
            foreach (var r in robotFantasma.GetComponentsInChildren<Renderer>())
            {
                var mats = new Material[r.sharedMaterials.Length];
                for (int i = 0; i < mats.Length; i++) mats[i] = materialFantasma;
                r.sharedMaterials = mats;
                r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            }
        }
        else Debug.LogWarning($"{TAG} Sin materialFantasma: el fantasma se vera igual que el robot real.");

        Debug.Log($"{TAG} {pares.Count} articulaciones emparejadas. Modo: {modo}. " +
                  (modo == Modo.Confirmar ? "Pulsa Enter o el boton de menu derecho para ejecutar." : ""));
    }

    void FixedUpdate()
    {
        if (pares.Count == 0) return;
        float dt = Time.fixedDeltaTime;

        // 1. El fantasma ocupa siempre el mismo sitio que el real (por si se recoloca)
        if (raizFantasma != null && raizReal != null &&
            (raizFantasma.transform.position - raizReal.transform.position).sqrMagnitude > 1e-6f)
            raizFantasma.TeleportRoot(raizReal.transform.position, raizReal.transform.rotation);

        // 2. Leer la postura pedida al fantasma y validarla
        float[] q = new float[pares.Count];
        for (int i = 0; i < pares.Count; i++)
        {
            Par p = pares[i];
            float obj = p.fantasma.xDrive.target;
            q[i] = obj;
            Colorear(p, Estado(p, obj, dt));
            p.objetivoAnterior = obj;
        }

        // 3. Decidir que hace el robot real
        switch (modo)
        {
            case Modo.Directo:
                Aplicar(q);
                break;

            case Modo.Retraso:
                historial.Enqueue((Time.time, q));
                float[] retrasado = null;
                while (historial.Count > 0 && historial.Peek().t <= Time.time - retrasoSegundos)
                    retrasado = historial.Dequeue().q;
                if (retrasado != null) Aplicar(retrasado);
                break;

            case Modo.Confirmar:
                if (tInicioEjecucion >= 0f)
                {
                    float s = Mathf.Clamp01((Time.time - tInicioEjecucion) / Mathf.Max(duracionEjecucion, 0.01f));
                    s = s * s * (3f - 2f * s);                       // arranque y frenada suaves
                    float[] mezcla = new float[q.Length];
                    for (int i = 0; i < q.Length; i++)
                        mezcla[i] = Mathf.Lerp(inicioEjecucion[i], finEjecucion[i], s);
                    Aplicar(mezcla);
                    if (s >= 1f) tInicioEjecucion = -1f;
                }
                break;
        }
    }

    void Update()
    {
        if (modo == Modo.Confirmar && accionConfirmar.WasPressedThisFrame() && pares.Count > 0)
        {
            inicioEjecucion = new float[pares.Count];
            finEjecucion = new float[pares.Count];
            for (int i = 0; i < pares.Count; i++)
            {
                inicioEjecucion[i] = pares[i].real.xDrive.target;
                finEjecucion[i] = pares[i].fantasma.xDrive.target;
            }
            tInicioEjecucion = Time.time;
            Debug.Log($"{TAG} Ejecutando la postura del fantasma.");
        }
    }

    // 0 = bien, 1 = aviso, 2 = mal
    private int Estado(Par p, float objetivo, float dt)
    {
        int estado = 0;

        if (p.fantasma.twistLock == ArticulationDofLock.LimitedMotion)
        {
            ArticulationDrive d = p.fantasma.xDrive;
            float distancia = Mathf.Min(objetivo - d.lowerLimit, d.upperLimit - objetivo);
            if (distancia < margenCriticoGrados) estado = 2;
            else if (distancia < margenLimiteGrados) estado = 1;
        }

        float velocidad = Mathf.Abs(objetivo - p.objetivoAnterior) / Mathf.Max(dt, 1e-4f);
        if (velocidad > velocidadMaxGradosS) estado = 2;

        return estado;
    }

    private void Colorear(Par p, int estado)
    {
        Color c = estado == 2 ? colorMal : estado == 1 ? colorAviso : colorBien;
        foreach (var r in p.renderers)
        {
            r.GetPropertyBlock(mpb);
            mpb.SetColor(IdColorBase, c);
            r.SetPropertyBlock(mpb);
        }
    }

    private void Aplicar(float[] q)
    {
        for (int i = 0; i < pares.Count; i++)
        {
            ArticulationDrive d = pares[i].real.xDrive;
            d.target = q[i];
            pares[i].real.xDrive = d;
        }
    }
}
