// Nodo IMU: ESP32-S3 + BNO055 -> ESP-NOW (difusion) -> central
//
// - Envia el cuaternion de la fusion del BNO055 y su estado de calibracion a ~100 Hz.
// - Escucha la baliza de la central y marca cada lectura con el reloj de la central.
// - Canal de radio y grupo fijos (protocolo_imu.h).
// - Opcional: mide la bateria y la envia en mV.
//
// Antes de subir: cambia NODO_ID y, si mides bateria, PIN_BATERIA y DIVISOR.
// Librerias: "Adafruit BNO055" y "Adafruit Unified Sensor".

#include <WiFi.h>
#include <esp_wifi.h>
#include <esp_now.h>
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>
#include "protocolo_imu.h"

#define NODO_ID       0       // <-- distinto en cada nodo
#define IMU_SIMULADA  0       // 1 = sin BNO055: envia un giro suave inventado (para probar la radio)
#define PIN_BATERIA   -1      // pin ADC1 con el divisor de la bateria; -1 = no medir
#define DIVISOR       2.0f    // relacion del divisor resistivo (2.0 para dos resistencias iguales)

#define PERIODO_MS    10      // 10 = ~100 Hz, 5 = ~200 Hz
const uint8_t  DIRECCION_I2C = 0x28;

Adafruit_BNO055 bno = Adafruit_BNO055(55, DIRECCION_I2C, &Wire);
uint8_t difusion[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
uint16_t seq = 0;

// Sincronizacion: reloj_central ~= micros() + desfase
volatile int64_t desfase_us = 0;
volatile bool    sincronizado = false;

static void alRecibirBaliza(const uint8_t *datos, int len) {
  if (len != sizeof(Baliza)) return;
  const Baliza *b = (const Baliza *)datos;
  if (b->magic != MAGIC_BALIZA || b->version != PROTO_VERSION || b->grupo != GRUPO) return;
  // Se ignora el tiempo de vuelo de la baliza (del orden de cientos de microsegundos o menos)
  desfase_us = (int64_t)b->t_central_us - (int64_t)micros();
  sincronizado = true;
}

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
void alRecibir(const esp_now_recv_info_t *info, const uint8_t *datos, int len) { alRecibirBaliza(datos, len); }
#else
void alRecibir(const uint8_t *mac, const uint8_t *datos, int len) { alRecibirBaliza(datos, len); }
#endif

static void fijarCanal(uint8_t canal) {
  // Forma habitual de fijar el canal sin conectarse a ninguna red
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(canal, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);
}

static uint16_t leerBateria_mV() {
#if PIN_BATERIA >= 0
  // usar un pin del ADC1 (en el ESP32-S3, GPIO 1-10): el ADC2 no funciona con el WiFi activo
  return (uint16_t)(analogReadMilliVolts(PIN_BATERIA) * DIVISOR);
#else
  return 0;
#endif
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(100000);

#if !IMU_SIMULADA
  if (!bno.begin()) {
    while (true) { Serial.println("# ERROR: no se detecta el BNO055"); delay(1000); }
  }
  delay(500);
  bno.setExtCrystalUse(true);
#endif

  WiFi.mode(WIFI_STA);
  fijarCanal(CANAL_RADIO);
  if (esp_now_init() != ESP_OK) {
    while (true) { Serial.println("# ERROR: esp_now_init"); delay(1000); }
  }
  esp_now_register_recv_cb(alRecibir);

  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, difusion, 6);
  peer.channel = CANAL_RADIO;
  peer.encrypt = false;
  esp_now_add_peer(&peer);

  Serial.printf("# Nodo %d listo%s. Grupo %d, canal %d, %d Hz. MAC %s\n",
                NODO_ID, IMU_SIMULADA ? " (IMU SIMULADA)" : "", GRUPO, CANAL_RADIO,
                1000 / PERIODO_MS, WiFi.macAddress().c_str());
}

void loop() {
  static uint32_t ultimo = 0;
  static uint32_t ultimaBateria = 0;
  static uint16_t bateria = 0;

  if (millis() - ultimo < PERIODO_MS) return;
  ultimo = millis();

  uint32_t t_local = micros();                    // instante de la lectura
#if IMU_SIMULADA
  // Giro suave alrededor de un eje distinto en cada nodo
  float ang = 0.5f * sinf(2.0f * PI * 0.2f * t_local / 1e6f + NODO_ID);
  float ex = cosf(NODO_ID), ey = sinf(NODO_ID), ez = 0.3f;
  float n = sqrtf(ex * ex + ey * ey + ez * ez);
  imu::Quaternion q(cosf(ang / 2), sinf(ang / 2) * ex / n, sinf(ang / 2) * ey / n, sinf(ang / 2) * ez / n);
  uint8_t s = 3, g = 3, a = 3, m = 3;
#else
  imu::Quaternion q = bno.getQuat();
  uint8_t s, g, a, m;
  bno.getCalibration(&s, &g, &a, &m);
#endif

  if (millis() - ultimaBateria > 1000) {          // la bateria cambia despacio: 1 vez por segundo
    bateria = leerBateria_mV();
    ultimaBateria = millis();
  }

  PaqueteIMU p;
  p.magic = MAGIC_DATOS;
  p.version = PROTO_VERSION;
  p.grupo = GRUPO;
  p.id = NODO_ID;
  p.seq = seq++;
  p.t_muestra_us = sincronizado ? (uint32_t)((int64_t)t_local + desfase_us) : t_local;
  p.q[0] = (int16_t)(q.w() * 16384.0f);
  p.q[1] = (int16_t)(q.x() * 16384.0f);
  p.q[2] = (int16_t)(q.y() * 16384.0f);
  p.q[3] = (int16_t)(q.z() * 16384.0f);
  p.cal = (s << 6) | (g << 4) | (a << 2) | m;
  p.flags = (sincronizado ? FLAG_SINCRONIZADO : 0) | (PIN_BATERIA >= 0 ? FLAG_BATERIA : 0);
  p.bateria_mV = bateria;

  esp_now_send(difusion, (uint8_t *)&p, sizeof(p));
}
