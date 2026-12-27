// protocolo_imu.h  --  formato comun de los paquetes (version 2)
// Copia ESTE MISMO archivo en las carpetas nodo_imu y central_imu.
#pragma once
#include <stdint.h>

#define PROTO_VERSION   2
#define MAGIC_DATOS     0xA5
#define MAGIC_BALIZA    0x5A

// ---- Configuracion comun: debe coincidir en todos los nodos y en la central ----
#define CANAL_RADIO     6      // 1..13; elige uno alejado del que use el Wi-Fi del laboratorio
#define GRUPO           1      // identifica TU traje; los paquetes de otros grupos se descartan

// Banderas del paquete de datos
#define FLAG_SINCRONIZADO  0x01   // t_muestra_us esta en el reloj de la central
#define FLAG_BATERIA       0x02   // bateria_mV es una medida valida

// Nodo -> central (22 bytes)
typedef struct __attribute__((packed)) {
  uint8_t  magic;          // MAGIC_DATOS
  uint8_t  version;        // PROTO_VERSION
  uint8_t  grupo;          // GRUPO
  uint8_t  id;             // identificador del nodo
  uint16_t seq;            // numero de secuencia
  uint32_t t_muestra_us;   // instante de lectura de la IMU (reloj de la central si FLAG_SINCRONIZADO)
  int16_t  q[4];           // w, x, y, z * 16384
  uint8_t  cal;            // sis<<6 | gir<<4 | acel<<2 | mag
  uint8_t  flags;
  uint16_t bateria_mV;
} PaqueteIMU;

// Central -> nodos (difusion periodica)
typedef struct __attribute__((packed)) {
  uint8_t  magic;          // MAGIC_BALIZA
  uint8_t  version;
  uint8_t  grupo;
  uint8_t  reservado;
  uint32_t t_central_us;   // micros() de la central al enviar
  uint16_t seq;
} Baliza;
