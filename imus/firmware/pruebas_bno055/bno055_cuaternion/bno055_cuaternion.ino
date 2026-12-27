// ESP32 + BNO055 -> puerto serie, orientacion completa como cuaternion
// Envia una linea por lectura:  qw,qx,qy,qz,calSis,calGir,calAcel,calMag
// (cuaternion de la fusion interna del BNO055 + calibracion 0..3 de cada parte)
//
// Librerias: "Adafruit BNO055" y "Adafruit Unified Sensor".

#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>

const uint32_t BAUDIOS = 115200;
const uint16_t PERIODO_MS = 10;          // ~100 Hz
const uint8_t DIRECCION_I2C = 0x28;      // 0x29 si tu placa lo requiere

Adafruit_BNO055 bno = Adafruit_BNO055(55, DIRECCION_I2C, &Wire);

void setup() {
  Serial.begin(BAUDIOS);
  Wire.begin();
  Wire.setClock(100000);                 // por el clock stretching del BNO055 con el ESP32

  if (!bno.begin()) {
    while (true) {
      Serial.println("# ERROR: no se detecta el BNO055. Revisa cableado y direccion I2C.");
      delay(1000);
    }
  }
  delay(1000);
  bno.setExtCrystalUse(true);
  Serial.println("# BNO055 listo. Formato: qw,qx,qy,qz,calSis,calGir,calAcel,calMag");
}

void loop() {
  static uint32_t ultimo = 0;
  if (millis() - ultimo < PERIODO_MS) return;
  ultimo = millis();

  imu::Quaternion q = bno.getQuat();
  uint8_t cSis, cGir, cAcel, cMag;
  bno.getCalibration(&cSis, &cGir, &cAcel, &cMag);

  Serial.print(q.w(), 4); Serial.print(',');
  Serial.print(q.x(), 4); Serial.print(',');
  Serial.print(q.y(), 4); Serial.print(',');
  Serial.print(q.z(), 4); Serial.print(',');
  Serial.print(cSis); Serial.print(',');
  Serial.print(cGir); Serial.print(',');
  Serial.print(cAcel); Serial.print(',');
  Serial.println(cMag);
}
