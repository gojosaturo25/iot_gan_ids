/*
  OTA Adaptive AI Controller Attack — ESP32
  ===========================================
  Phase 7: Over-The-Air attack using RL-learned perturbations.
  
  The ESP32 reads real sensor data, applies RL policy perturbations,
  and sends crafted packets to the IDS server over WiFi.
  
  Three attack modes:
    MODE 0 — NORMAL    : Send unmodified sensor data (baseline)
    MODE 1 — RL_ATTACK : Apply RL perturbations (adaptive attack)
    MODE 2 — RANDOM    : Random perturbations (comparison baseline)

  Switch modes via Serial: send '0', '1', or '2'
  
  Hardware: ESP32 + DHT22 sensor
  Server  : collect_data_ids.py running on your laptop
*/
                            
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include "rl_attacker_data.h"

// ═══════════════════════════════════════════════════════
//  CONFIGURATION — CHANGE THESE FOR YOUR SETUP
// ═══════════════════════════════════════════════════════

// WiFi credentials
const char* WIFI_SSID     = "Aarushi";
const char* WIFI_PASSWORD = "Muskan12";

// IDS Server (your laptop's local IP)
const char* SERVER_IP     = "192.168.29.64";
const int   SERVER_PORT   = 8080;

// DHT22 sensor pin
#define DHT_PIN  4
#define DHT_TYPE 22

// Attack configuration
#define SEND_INTERVAL_MS  1000    // 1 second between packets
#define RANDOM_PERTURB    0.3f   // random attack magnitude

// ═══════════════════════════════════════════════════════
//  ATTACK MODES
// ═══════════════════════════════════════════════════════
#define MODE_NORMAL     0
#define MODE_RL_ATTACK  1
#define MODE_RANDOM     2

int attackMode = MODE_NORMAL;

// ═══════════════════════════════════════════════════════
//  GLOBAL STATE
// ═══════════════════════════════════════════════════════
float ids_feedback   = 0.0f;     // last IDS detection signal
int   total_sent     = 0;
int   total_evaded   = 0;
int   total_detected = 0;

// Simple DHT22 reading (bit-bang protocol)
// If you have the DHT library installed, replace with DHT dht(DHT_PIN, DHT22);
float last_temperature = 33.0f;
float last_humidity    = 65.0f;

// ═══════════════════════════════════════════════════════
//  DHT22 READING (simple implementation)
// ═══════════════════════════════════════════════════════

// Bit-bang DHT22 protocol
bool readDHT22(float &temperature, float &humidity) {
    uint8_t data[5] = {0};
    
    // Send start signal
    pinMode(DHT_PIN, OUTPUT);
    digitalWrite(DHT_PIN, LOW);
    delay(20);
    digitalWrite(DHT_PIN, HIGH);
    delayMicroseconds(40);
    pinMode(DHT_PIN, INPUT);
    
    // Wait for response
    unsigned long timeout = micros() + 1000;
    while (digitalRead(DHT_PIN) == HIGH) {
        if (micros() > timeout) return false;
    }
    timeout = micros() + 1000;
    while (digitalRead(DHT_PIN) == LOW) {
        if (micros() > timeout) return false;
    }
    timeout = micros() + 1000;
    while (digitalRead(DHT_PIN) == HIGH) {
        if (micros() > timeout) return false;
    }
    
    // Read 40 bits
    for (int i = 0; i < 40; i++) {
        timeout = micros() + 1000;
        while (digitalRead(DHT_PIN) == LOW) {
            if (micros() > timeout) return false;
        }
        unsigned long t = micros();
        timeout = micros() + 1000;
        while (digitalRead(DHT_PIN) == HIGH) {
            if (micros() > timeout) return false;
        }
        if (micros() - t > 40) {
            data[i / 8] |= (1 << (7 - (i % 8)));
        }
    }
    
    // Verify checksum
    if (data[4] != ((data[0] + data[1] + data[2] + data[3]) & 0xFF)) {
        return false;
    }
    
    // Parse values
    humidity = ((data[0] << 8) | data[1]) * 0.1f;
    int16_t raw_temp = ((data[2] & 0x7F) << 8) | data[3];
    temperature = raw_temp * 0.1f;
    if (data[2] & 0x80) temperature = -temperature;
    
    return true;
}

// ═══════════════════════════════════════════════════════
//  SENSOR READING
// ═══════════════════════════════════════════════════════
void readSensors(float* raw_values) {
    // Read DHT22
    float temp, hum;
    if (readDHT22(temp, hum)) {
        last_temperature = temp;
        last_humidity    = hum;
    }
    
    // Fill feature array matching dataset format:
    // [temperature, humidity, movement, sound_level, battery, fuzz, interval]
    raw_values[0] = last_temperature;
    raw_values[1] = last_humidity;
    raw_values[2] = (float)(digitalRead(2));    // movement sensor (GPIO 2)
    raw_values[3] = 30.0f;                       // sound_level (fixed or analogRead)
    raw_values[4] = 60.0f;                       // battery (simulated)
    raw_values[5] = 0.0f;                        // fuzz (0 = looks normal)
    raw_values[6] = 1000.0f;                     // interval
}

// ═══════════════════════════════════════════════════════
//  APPLY ATTACK PERTURBATION
// ═══════════════════════════════════════════════════════
void applyAttack(float* raw_values, float* perturbed_values) {
    float normalized[RL_ACTION_DIM];
    float perturbation[RL_ACTION_DIM];
    
    // Normalize raw sensor values
    rl_normalize(raw_values, normalized);
    
    switch (attackMode) {
        case MODE_NORMAL:
            // No perturbation — send raw values
            for (int i = 0; i < RL_ACTION_DIM; i++) {
                perturbed_values[i] = raw_values[i];
            }
            return;
            
        case MODE_RL_ATTACK: {
            // Build RL state: 7 normalized features + IDS feedback
            float state[RL_STATE_DIM];
            for (int i = 0; i < RL_ACTION_DIM; i++) {
                state[i] = normalized[i];
            }
            state[RL_ACTION_DIM] = ids_feedback;
            
            // Run RL policy forward pass
            rl_get_perturbation(state, perturbation);
            
            // Apply perturbation in normalized space, then denormalize
            float perturbed_norm[RL_ACTION_DIM];
            for (int i = 0; i < RL_ACTION_DIM; i++) {
                perturbed_norm[i] = normalized[i] + perturbation[i];
            }
            rl_denormalize(perturbed_norm, perturbed_values);
            break;
        }
        
        case MODE_RANDOM: {
            // Random perturbation for comparison
            for (int i = 0; i < RL_ACTION_DIM; i++) {
                float noise = ((float)random(-100, 100) / 100.0f) 
                              * RANDOM_PERTURB * RL_SCALER_STD[i];
                perturbed_values[i] = raw_values[i] + noise;
            }
            break;
        }
    }
    
    // Ensure perturbed values are physically plausible
    // Temperature: 15-50°C, Humidity: 20-100%, etc.
    perturbed_values[0] = constrain(perturbed_values[0], 15.0f, 50.0f);
    perturbed_values[1] = constrain(perturbed_values[1], 20.0f, 100.0f);
    perturbed_values[2] = constrain(perturbed_values[2], 0.0f, 1.0f);
    perturbed_values[3] = constrain(perturbed_values[3], 0.0f, 120.0f);
    perturbed_values[4] = constrain(perturbed_values[4], 0.0f, 100.0f);
    perturbed_values[5] = constrain(perturbed_values[5], 0.0f, 5.0f);
    perturbed_values[6] = constrain(perturbed_values[6], 100.0f, 5000.0f);
}

// ═══════════════════════════════════════════════════════
//  SEND DATA TO IDS SERVER
// ═══════════════════════════════════════════════════════
bool sendToServer(float* values, int &detected) {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("  [!] WiFi disconnected");
        return false;
    }
    
    HTTPClient http;
    String url = String("http://") + SERVER_IP + ":" 
                 + String(SERVER_PORT) + "/data";
    
    http.begin(url);
    http.addHeader("Content-Type", "application/json");
    
    // Build JSON payload matching collect_data.py format
    StaticJsonDocument<256> doc;
    doc["temperature"] = values[0];
    doc["humidity"]    = values[1];
    doc["movement"]    = (int)values[2];
    doc["sound_level"] = values[3];
    doc["battery"]     = values[4];
    doc["fuzz"]        = (int)values[5];
    doc["interval"]    = (int)values[6];
    
    String payload;
    serializeJson(doc, payload);
    
    int httpCode = http.POST(payload);
    
    if (httpCode == 200) {
        String response = http.getString();
        
        // Parse server response for IDS detection result
        StaticJsonDocument<256> respDoc;
        DeserializationError err = deserializeJson(respDoc, response);
        
        if (!err && respDoc.containsKey("detected")) {
            detected = respDoc["detected"].as<int>();
        } else {
            detected = -1;  // no IDS info in response
        }
        
        http.end();
        return true;
    }
    
    http.end();
    return false;
}

// ═══════════════════════════════════════════════════════
//  SETUP
// ═══════════════════════════════════════════════════════
void setup() {
    Serial.begin(115200);
    delay(1000);
    
    Serial.println();
    Serial.println("============================================================");
    Serial.println("  IoT GAN-IDS — Phase 7: OTA Adaptive AI Controller Attack");
    Serial.println("============================================================");
    
    // Connect to WiFi
    Serial.printf("  Connecting to WiFi: %s", WIFI_SSID);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    
    int attempts = 0;
    while (WiFi.status() != WL_CONNECTED && attempts < 30) {
        delay(500);
        Serial.print(".");
        attempts++;
    }
    
    if (WiFi.status() == WL_CONNECTED) {
        Serial.println(" Connected!");
        Serial.printf("  ESP32 IP : %s\n", WiFi.localIP().toString().c_str());
        Serial.printf("  Server   : %s:%d\n", SERVER_IP, SERVER_PORT);
    } else {
        Serial.println(" FAILED!");
        Serial.println("  [!] Check WiFi credentials and restart");
    }
    
    // Initialize pins
    pinMode(DHT_PIN, INPUT);
    pinMode(2, INPUT);  // movement sensor
    
    // Seed random for comparison mode
    randomSeed(analogRead(0));
    
    Serial.println();
    Serial.println("  Attack Modes (send via Serial):");
    Serial.println("    0 = NORMAL (no attack)");
    Serial.println("    1 = RL ATTACK (adaptive AI)");
    Serial.println("    2 = RANDOM (comparison baseline)");
    Serial.printf("  Current mode: %d\n\n", attackMode);
    Serial.println("============================================================");
    Serial.println();
}

// ═══════════════════════════════════════════════════════
//  MAIN LOOP
// ═══════════════════════════════════════════════════════
void loop() {
    // Check for mode change via Serial
    if (Serial.available() > 0) {
        char c = Serial.read();
        if (c == '0') {
            attackMode = MODE_NORMAL;
            Serial.println("\n  >>> Switched to MODE: NORMAL (no attack)");
            total_sent = total_evaded = total_detected = 0;
        } else if (c == '1') {
            attackMode = MODE_RL_ATTACK;
            Serial.println("\n  >>> Switched to MODE: RL ATTACK (adaptive AI)");
            total_sent = total_evaded = total_detected = 0;
        } else if (c == '2') {
            attackMode = MODE_RANDOM;
            Serial.println("\n  >>> Switched to MODE: RANDOM ATTACK");
            total_sent = total_evaded = total_detected = 0;
        }
    }
    
    // Step 1: Read real sensors
    float raw_values[RL_ACTION_DIM];
    readSensors(raw_values);
    
    // Step 2: Apply attack perturbation (if in attack mode)
    float perturbed_values[RL_ACTION_DIM];
    applyAttack(raw_values, perturbed_values);
    
    // Step 3: Send to IDS server
    int detected = -1;
    bool success = sendToServer(perturbed_values, detected);
    
    if (success) {
        total_sent++;
        
        // Step 4: Update RL feedback signal
        if (detected == 0) {
            total_evaded++;
            ids_feedback = 0.0f;   // evaded — low signal
        } else if (detected == 1) {
            total_detected++;
            ids_feedback = 1.0f;   // detected — high signal
        }
        
        // Step 5: Log to Serial Monitor
        float evasion_rate = (total_sent > 0) 
            ? (float)total_evaded / total_sent * 100.0f 
            : 0.0f;
        
        const char* mode_names[] = {"NORMAL", "RL_ATK", "RANDOM"};
        
        Serial.printf("[%s] #%d | ", mode_names[attackMode], total_sent);
        
        if (attackMode != MODE_NORMAL) {
            Serial.printf("Real: T=%.1f H=%.1f | ", 
                          raw_values[0], raw_values[1]);
            Serial.printf("Sent: T=%.1f H=%.1f | ", 
                          perturbed_values[0], perturbed_values[1]);
        } else {
            Serial.printf("T=%.1f H=%.1f | ", 
                          raw_values[0], raw_values[1]);
        }
        
        if (detected == 0) {
            Serial.print("IDS: EVADED  | ");
        } else if (detected == 1) {
            Serial.print("IDS: CAUGHT  | ");
        } else {
            Serial.print("IDS: N/A     | ");
        }
        
        Serial.printf("Evasion: %.1f%% (%d/%d)\n", 
                      evasion_rate, total_evaded, total_sent);
    } else {
        Serial.println("  [!] Failed to reach server");
    }
    
    delay(SEND_INTERVAL_MS);
}
