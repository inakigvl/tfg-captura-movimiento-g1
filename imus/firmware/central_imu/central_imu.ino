// Central de la red de IMUs (ESP-NOW -> USB serie)
// - Reenvia por serie cada paquete de los nodos y difunde una baliza de sincronizacion.
// - La radio va en modo punto de acceso oculto (WIFI_AP): en modo estacion el ahorro de
//   energia dejaba la radio dormida (>90 % de perdidas) y desactivarlo provocaba un aborto.
// - Al arrancar imprime el canal real de la radio (debe coincidir con CANAL_RADIO).
// - Cada 5 s imprime una linea de ESTADO con los paquetes recibidos y perdidos de cada nodo.

#include <WiFi.h>
#include <esp_wifi.h>
#include <esp_now.h>
#if __has_include("esp_bt.h")
#include "esp_bt.h"
#define HAY_ESP_BT 1
#endif
#include "protocolo_imu.h"

#define SSID_PROPIO_STR "imu_central"

const uint32_t BAUDIOS = 921600;
const uint32_t PERIODO_BALIZA_MS = 500;
const uint8_t MAX_NODOS = 16;
#define IMPRIMIR_DATOS 1   // 0 = no imprimir cada paquete, solo la linea de ESTADO

uint8_t difusion[6] = { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };

typedef struct {
  PaqueteIMU p;
  uint32_t t_rx_us;
} Recibido;
QueueHandle_t cola;
volatile uint32_t descartados = 0;
volatile uint32_t colaLlena = 0;        // paquetes que llegaron por radio pero no cupieron en la cola
volatile uint32_t rxRadio[16] = { 0 };  // paquetes válidos que llegaron por radio, por nodo

// Estadísticas por nodo (solo se tocan en loop)
uint32_t recibidos[MAX_NODOS] = { 0 };
uint32_t perdidos[MAX_NODOS] = { 0 };
int32_t ultimaSeq[MAX_NODOS];

static void guardar(const uint8_t *datos, int len) {
  if (len != sizeof(PaqueteIMU)) return;
  Recibido r;
  r.t_rx_us = micros();
  memcpy(&r.p, datos, sizeof(PaqueteIMU));
  if (r.p.magic != MAGIC_DATOS || r.p.version != PROTO_VERSION || r.p.grupo != GRUPO) {
    descartados++;
    return;
  }
  if (r.p.id < 16) rxRadio[r.p.id]++;
  if (xQueueSend(cola, &r, 0) != pdTRUE) colaLlena++;
}

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
void alRecibir(const esp_now_recv_info_t *info, const uint8_t *datos, int len) {
  guardar(datos, len);
}
#else
void alRecibir(const uint8_t *mac, const uint8_t *datos, int len) {
  guardar(datos, len);
}
#endif

static void fijarCanal(uint8_t canal) {
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(canal, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);
}

void setup() {
  Serial.begin(BAUDIOS);
  cola = xQueueCreate(256, sizeof(Recibido));
  for (uint8_t i = 0; i < MAX_NODOS; i++) ultimaSeq[i] = -1;

#ifdef HAY_ESP_BT
  // No usamos Bluetooth: liberar su memoria para que el WiFi pueda ir sin ahorro de energía
  esp_bt_controller_mem_release(ESP_BT_MODE_BTDM);
#endif

  // Modo punto de acceso (oculto) en el canal de la red: en este modo la radio no entra en
  // ahorro de energía, así que no hace falta WiFi.setSleep(false), que provocaba el aborto.
  WiFi.mode(WIFI_AP);
  WiFi.softAP(String(SSID_PROPIO_STR).c_str(), nullptr, CANAL_RADIO, 1 /* oculto */, 1);
  if (esp_now_init() != ESP_OK) {
    while (true) {
      Serial.println("# ERROR: esp_now_init");
      delay(1000);
    }
  }
  esp_now_register_recv_cb(alRecibir);

  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, difusion, 6);
  peer.channel = CANAL_RADIO;
  peer.ifidx = WIFI_IF_AP;  // enviar por la interfaz de punto de acceso
  peer.encrypt = false;
  esp_now_add_peer(&peer);

  uint8_t canalReal; wifi_second_chan_t sec;
  esp_wifi_get_channel(&canalReal, &sec);
  Serial.printf("# Central v%d lista. Grupo %d, canal %d. MAC %s. canal real %d\n",
                PROTO_VERSION, GRUPO, CANAL_RADIO, WiFi.softAPmacAddress().c_str(), (int)canalReal);
  Serial.println("# Formato: id,seq,t_rx_us,t_muestra_us,qw,qx,qy,qz,cal,bateria_mV,flags");
}

void loop() {
  static uint32_t ultimaBaliza = 0;
  static uint16_t seqBaliza = 0;
  if (millis() - ultimaBaliza >= PERIODO_BALIZA_MS) {
    ultimaBaliza = millis();
    Baliza b = { MAGIC_BALIZA, PROTO_VERSION, GRUPO, 0, micros(), seqBaliza++ };
    esp_now_send(difusion, (uint8_t *)&b, sizeof(b));
  }

  Recibido r;
  while (xQueueReceive(cola, &r, 0) == pdTRUE) {
    uint8_t id = r.p.id;
    if (id < MAX_NODOS) {
      if (ultimaSeq[id] >= 0) {
        uint16_t salto = (uint16_t)(r.p.seq - (uint16_t)ultimaSeq[id]);
        if (salto > 1 && salto < 1000) perdidos[id] += salto - 1;
      }
      ultimaSeq[id] = r.p.seq;
      recibidos[id]++;
    }
#if IMPRIMIR_DATOS
    Serial.printf("%u,%u,%lu,%lu,%.4f,%.4f,%.4f,%.4f,%u,%u,%u\n",
                  r.p.id, r.p.seq, (unsigned long)r.t_rx_us, (unsigned long)r.p.t_muestra_us,
                  r.p.q[0] / 16384.0f, r.p.q[1] / 16384.0f, r.p.q[2] / 16384.0f, r.p.q[3] / 16384.0f,
                  r.p.cal, r.p.bateria_mV, r.p.flags);
#endif
  }

  static uint32_t ultimoEstado = 0;
  if (millis() - ultimoEstado >= 5000) {
    ultimoEstado = millis();
    Serial.printf("# ESTADO cola=%u descartados=%lu colaLlena=%lu", (unsigned)uxQueueMessagesWaiting(cola),
                  (unsigned long)descartados, (unsigned long)colaLlena);
    for (uint8_t i = 0; i < MAX_NODOS; i++) {
      if (recibidos[i] || perdidos[i]) {
        uint32_t total = recibidos[i] + perdidos[i];
        Serial.printf(" | nodo%u radio=%lu rx=%lu perd=%lu (%.1f%%)", i, (unsigned long)rxRadio[i], (unsigned long)recibidos[i],
                      (unsigned long)perdidos[i], total ? 100.0f * perdidos[i] / total : 0.0f);
      }
    }
    Serial.println();
  }
}