using System.Collections;
using System.IO;
using System.Text;
using UnityEngine;

public class ExportarArticulaciones : MonoBehaviour
{
    public Camera camara;
    public Transform robot;
    public float retraso = 1f;   // segundos antes de capturar

    IEnumerator Start()
    {
        yield return new WaitForSeconds(retraso);
        yield return new WaitForEndOfFrame();

        string carpeta = Path.Combine(Application.dataPath, "..");
        ScreenCapture.CaptureScreenshot(Path.Combine(carpeta, "g1_frontal.png"));

        var sb = new StringBuilder();
        sb.AppendLine($"ancho;{camara.pixelWidth};alto;{camara.pixelHeight}");
        sb.AppendLine("nombre;x;y");
        foreach (Transform t in robot.GetComponentsInChildren<Transform>())
        {
            if (!t.name.EndsWith("_link")) continue;
            Vector3 p = camara.WorldToScreenPoint(t.position);
            sb.AppendLine($"{t.name};{p.x:F1};{p.y:F1}");
        }
        File.WriteAllText(Path.Combine(carpeta, "articulaciones.csv"), sb.ToString());
        Debug.Log("Captura y articulaciones guardadas en: " + carpeta);
    }
}