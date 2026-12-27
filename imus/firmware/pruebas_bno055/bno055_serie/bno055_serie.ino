// ESP32 + BNO055 -> puerto serie
// Envia una linea por lectura:  e1,e2,e3,calSis,calGir,calAcel,calMag
//   e1,e2,e3 = angulos de Euler del BNO055 en grados (salida de su fusion interna)
//   cal*     = estado de calibracion de cada parte (0 = nada ... 3 = calibrado)
//
// Librerias (Gestor de librerias de Arduino): "Adafruit BNO055" y "Adafruit Unified Sensor".
// Cableado tipico ESP32: SDA -> GPIO 21, SCL -> GPIO 22, alimentacion y GND segun tu placa.

#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>

const uint32_t BAUDIOS = 115200;
const uint16_t PERIODO_MS = 10;          // ~100 Hz (la fusion del BNO055 da hasta 100 Hz)
const uint8_t DIRECCION_I2C = 0x28;      // 0x29 si tu placa tiene el pin de direccion a nivel alto

Adafruit_BNO055 bno = Adafruit_BNO055(55, DIRECCION_I2C, &Wire);

void setup() {
  Serial.begin(BAUDIOS);
  Wire.begin();
  // El BNO055 usa clock stretching en I2C; con el ESP32 a veces ayuda bajar la velocidad
  Wire.setClock(100000);

  if (!bno.begin()) {
    while (true) {
      Serial.println("# ERROR: no se detecta el BNO055. Revisa cableado y direccion I2C.");
      delay(1000);
    }
  }
  delay(1000);
  bno.setExtCrystalUse(true);
  Serial.println("# BNO055 listo. Formato: e1,e2,e3,calSis,calGir,calAcel,calMag");
}

void loop() {
  static uint32_t ultimo = 0;
  if (millis() - ultimo < PERIODO_MS) return;
  ultimo = millis();

  imu::Vector<3> euler = bno.getVector(Adafruit_BNO055::VECTOR_EULER);
  uint8_t cSis, cGir, cAcel, cMag;
  bno.getCalibration(&cSis, &cGir, &cAcel, &cMag);

  Serial.print(euler.x(), 2); Serial.print(',');
  Serial.print(euler.y(), 2); Serial.print(',');
  Serial.print(euler.z(), 2); Serial.print(',');
  Serial.print(cSis); Serial.print(',');
  Serial.print(cGir); Serial.print(',');
  Serial.print(cAcel); Serial.print(',');
  Serial.println(cMag);
}
