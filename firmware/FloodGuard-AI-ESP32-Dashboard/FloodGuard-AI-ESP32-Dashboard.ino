// FloodGuard AI - ESP32 dashboard with HC-SR04 ultrasonic + simulation + ML
// ------------------------------------------------------------------
// REAL hardware:
//   Red LED D19, Green LED D18 (330 ohm each, as already wired)
//   HC-SR04 ultrasonic (primary real level sensor):
//     VCC -> 5V rail, GND -> GND rail, Trig -> GPIO25,
//     Echo -> GPIO26 via 1k/2k divider (Echo 5V -> ~3.3V, compulsory)
//     Sensor face mounted 15 cm above tank bottom, pointing down.
//     levelCm = clamp(15 - distanceCm, 0, 12)
// SIMULATED (virtual sensors, labelled as such on the page):
//   Rain sensor slider (mm/hr), flow sensor slider (drain, L/min)
//   and drain blockage slider (%). MANUAL: sliders set the readings.
//   AUTO: ESP32 generates live virtual rain/flow readings itself
//   (weather + debris simulation) and the ML reads them live.
//   -> simulated rain inflow, simulated drain flow, rate of rise
// ML:
//   esp32_model.h must sit in this same sketch folder. It is an MLP
//   neural network (12 engineered features -> 32 -> 32 -> softmax)
//   trained on 100,000,000 streamed physics-based SYNTHETIC samples
//   for this scale model (simulation data, not field/real flood
//   data). It predicts SAFE/WATCH/DANGER probabilities + confidence
//   and minutes to critical from level, rate of rise, rain,
//   blockage and simulated drain flow, all on the ESP32 itself.
// Modes:
//   SIMULATION (default, works with only the 2 LEDs wired):
//     level is simulated; demo speed multiplies simulation time.
//   ULTRASONIC (real HC-SR04): max reliable ping every 50 ms
//     (20 readings/sec; HC-SR04 cycle >60 ms per datasheet, so
//     true 100 readings/sec is impossible/false echoes),
//     median-of-3 (150 ms window) + 0.92 level update each ping;
//     rate measured over ~500 ms windows. ~1 s of no echo (20 pings)
//     = FAULT, barrier fails safe. Simulation default.
// OLED (optional): 0.96" SSD1306 I2C, SDA=GPIO21 SCL=GPIO22,
//   VCC->3V3 GND->GND. Auto-detected (0x3C/0x3D); absent = skipped.
// Pump (optional): GPIO23 PWM *signal only* -> transistor/MOSFET/
//   relay driver, pump on separate 5V supply + flyback diode.
//   NEVER power the pump from GPIO23. Default OFF at boot.
// Servo barrier (optional): signal GPIO13 (50 Hz PWM). Servo red ->
//   external 5V supply, brown/black -> GND common with ESP32.
//   NEVER power the servo from ESP32 3V3. No relay needed.
// Safety overrides: level >= 10 cm in ultrasonic mode = DANGER;
// repeated no-echo = FAULT and barrier fails safe (closed).
// Thresholds/formulas are demo values for the 30x20 cm scale model,
// 10 cm critical level. Not a certified safety system.

#include <WiFi.h>
#include <Wire.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include "esp32_model.h"

// Optional Supabase cloud logging: copy config.example.h (from the
// FloodGuard-AI-Supabase-ML folder) into this sketch folder as
// config.h and fill in Wi-Fi + Supabase anon key. Without config.h
// the dashboard runs fully offline as before.
#if __has_include("config.h")
#include "config.h"
#define CLOUD_ENABLED 1
#else
#define CLOUD_ENABLED 0
#endif

const int RED_PIN = 19; // physical red LED is on D19 on Tanish's breadboard
const int GREEN_PIN = 18; // physical green LED is on D18
const int TRIG_PIN = 25;             // HC-SR04 Trig
const int ECHO_PIN = 26;             // HC-SR04 Echo via 1k/2k divider
const float SENSOR_HEIGHT_CM = 15.0; // sensor face above tank bottom
const unsigned long ULTRASONIC_INTERVAL_MS = 50;   // 20 readings/sec, HC-SR04 max reliable (never below 50)
const unsigned long HISTORY_INTERVAL_MS = 100;     // graph point every 100 ms
const int OLED_SDA_PIN = 21;
const int OLED_SCL_PIN = 22;
const int PUMP_PIN = 23;
const int SERVO_PIN = 13;            // barrier servo signal (external 5V for servo)
const float LEVEL_CM[5] = {2, 4, 6, 8, 10};
const float CRITICAL_CM = 10.0;
const float REOPEN_BELOW_CM = 6.0;

const char *AP_SSID = "Tanish-ESP32";
const char *AP_PASSWORD = "led12345";  // same hotspot as before

WebServer server(80);

// --- State ---
bool ultrasonicMode = false;         // false = simulation, true = HC-SR04 real
float levelCm = 3.0;                 // estimated continuous level
float rainMmHr = 10.0;               // virtual rain sensor
float blockagePct = 20.0;            // drain blockage slider
bool sensorAuto = false;             // false=manual sliders, true=ESP32 generates readings
bool flowOverride = false;           // manual flow-sensor slider sets drain flow directly
float flowSliderLMin = 0.3;          // flow sensor reading (drain, L/min)
float autoRainTarget = 10.0;         // AUTO weather target (mm/hr)
unsigned long autoNextTargetMs = 0;  // when AUTO picks a new rain target
float demoSpeed = 20.0;              // simulation time multiplier (sim mode)
float inflowLMin = 0, drainLMin = 0, simRateCmMin = 0;
float measuredRateCmMin = 0;
bool measuredRateValid = false;
float blendedRateCmMin = 0;
int mlClass = 0;                     // 0 SAFE, 1 WATCH, 2 DANGER
float mlMinutes = 60;
float mlProb[3] = {1.0, 0.0, 0.0};   // SAFE/WATCH/DANGER probabilities
float mlConfidence = 1.0;            // probability of predicted class
bool barrierClosed = false;
String barrierOverride = "auto";
float peakCm = 3.0;
unsigned long dangerMillis = 0;
int lastUploadCode = 0;              // HTTP code of last Supabase upload
unsigned long lastUploadMs = 0;
// --- OLED + pump state ---
bool oledPresent = false;
uint8_t oledAddr = 0;
unsigned long lastOledMs = 0;
String pumpMode = "off";             // off | on | auto (follow rain)
int pumpManualSpeed = 60;            // % for manual ON
float pumpSpeedActual = 0;           // % actually driven (smoothed)
bool pumpCutoff = false;             // overflow/fault safety cutoff
// --- Servo barrier state (calibration: change defaults here) ---
float servoOpenDeg = 90.0f;          // SERVO_OPEN_DEG: arm up
float servoClosedDeg = 0.0f;         // SERVO_CLOSED_DEG: arm horizontal
float servoDeg = 90.0f;              // current commanded angle
float servoTargetDeg = 90.0f;
float servoManualDeg = 90.0f;
unsigned long servoManualUntilMs = 0;
bool servoSweepActive = false;
int servoSweepStage = 0;
unsigned long servoSweepStageMs = 0;
float servoLastWrittenDeg = -999.0f;

// --- Ultrasonic state ---
bool acceptedWet[5] = {false, false, false, false, false}; // derived level marks 2/4/6/8/10
float electrodeCm = 0;               // derived highest level mark (compat field)
bool ultrasonicFault = false;
float ultrasonicCm = -1;             // last median distance cm, -1 = no echo yet
bool ultrasonicOk = false;           // last ping returned a valid echo
float ultraBuf[3] = {0, 0, 0};       // median-of-3 distances (180 ms window)
int ultraBufCount = 0, ultraBufIdx = 0;
int ultraFailCount = 0;              // consecutive no-echo pings (50 ms each)
int ultraOkStreak = 0;               // consecutive valid pings (auto-live at 3)
bool manualModeOverride = false;     // user clicked Simulation this boot
bool autoUltrasonic = false;         // live mode entered automatically
unsigned long lastUltraPingMs = 0, lastUltraOkMs = 0;
float ultraPrevLevelCm = 0;
unsigned long ultraPrevLevelMs = 0;
bool ultraLevelInit = false;

unsigned long lastTick = 0, lastMlTick = 0, lastHistoryTick = 0;
const int HISTORY_SIZE = 90;
float history[HISTORY_SIZE];
int historyIndex = 0;

bool ledRedOn=false, ledGreenOn=false;
void setLed(int pin, int brightness) {
  if(pin==RED_PIN) ledRedOn = brightness>0;
  if(pin==GREEN_PIN) ledGreenOn = brightness>0;
  ledcWrite(pin, constrain(brightness, 0, 255));
}

String statusName() {
  if (ultrasonicMode && ultrasonicFault) return "FAULT";
  if (ultrasonicMode && levelCm >= CRITICAL_CM) return "DANGER";
  return String(floodRiskName(mlClass));
}

int riskScore() {
  if (statusName() == "FAULT") return 50;
  float score = (levelCm / CRITICAL_CM) * 70.0;
  if (blendedRateCmMin > 0) score += min(blendedRateCmMin * 6.0f, 20.0f);
  score += blockagePct * 0.1;
  return constrain((int)score, 0, 100);
}

void updateBarrier() {
  if (barrierOverride == "open") { barrierClosed = false; return; }
  if (barrierOverride == "closed") { barrierClosed = true; return; }
  String s = statusName();
  if (s == "FAULT" || s == "DANGER") { barrierClosed = true; return; }
  if (barrierClosed && levelCm < REOPEN_BELOW_CM) barrierClosed = false;
}

void updateLevelMarks() {
  electrodeCm = 0;
  for (int i = 0; i < 5; i++) {
    acceptedWet[i] = (levelCm >= LEVEL_CM[i]);
    if (acceptedWet[i]) electrodeCm = LEVEL_CM[i];
  }
}

// Upload one reading to Supabase (REST insert, anon key, insert-only RLS).
// Runs every SUPABASE_UPLOAD_INTERVAL_MS when home Wi-Fi is connected.
// Local dashboard/LEDs/barrier keep working whether cloud is up or not.
void uploadToSupabase() {
#if CLOUD_ENABLED
  if (WiFi.status() != WL_CONNECTED) { lastUploadCode = -1; return; }
  WiFiClientSecure client;
  client.setInsecure();  // demo: skip cert check. Production: pin root CA.
  HTTPClient http;
  http.setTimeout(3000);
  String url = String(SUPABASE_URL) + "/rest/v1/readings";
  if (!http.begin(client, url)) { lastUploadCode = -2; return; }
  // Publishable/anon key goes on apikey header ONLY. Sending the new
  // sb_publishable_ key as Authorization Bearer causes "Invalid JWT".
  http.addHeader("apikey", SUPABASE_ANON_KEY);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("Prefer", "return=minimal");

  updateLevelMarks();
  String body = "{";
  body += "\"device_id\":\"" + String(DEVICE_ID) + "\",";
  // Supabase schema check constraint allows only simulation|electrode,
  // so real-sensor (ultrasonic) rows keep sending "electrode".
  body += "\"mode\":\"" + String(ultrasonicMode ? "electrode" : "simulation") + "\",";
  body += "\"level_cm\":" + String(levelCm, 2) + ",";
  body += "\"electrode_cm\":" + String(electrodeCm, 0) + ",";
  body += "\"electrodes\":[";
  for (int i = 0; i < 5; i++) { if (i) body += ","; body += acceptedWet[i] ? "true" : "false"; }
  body += "],";
  body += "\"fault\":" + String((ultrasonicMode && ultrasonicFault) ? "true" : "false") + ",";
  body += "\"rain_mm_hr\":" + String(rainMmHr, 1) + ",";
  body += "\"blockage_pct\":" + String(blockagePct, 1) + ",";
  body += "\"inflow_l_min\":" + String(inflowLMin, 3) + ",";
  body += "\"drain_flow_l_min\":" + String(drainLMin, 3) + ",";
  body += "\"rate_cm_min\":" + String(blendedRateCmMin, 3) + ",";
  body += "\"ml_class\":" + String(mlClass) + ",";
  body += "\"ml_status\":\"" + statusName() + "\",";
  body += "\"ml_minutes\":" + String(mlMinutes, 1) + ",";
  body += "\"barrier\":\"" + String(barrierClosed ? "CLOSED" : "OPEN") + "\",";
  body += "\"risk_score\":" + String(riskScore());
  body += "}";

  lastUploadCode = http.POST(body);  // 201 = inserted
  http.end();
  Serial.print("Supabase upload HTTP ");
  Serial.println(lastUploadCode);
#endif
}

// Virtual rain + virtual flow sensors (demo-scale formulas, same as dataset)
void computeSimulation() {
  inflowLMin = rainMmHr * 0.031;
  float head = constrain(levelCm / CRITICAL_CM, 0.0f, 1.0f);
  if (flowOverride && !sensorAuto) {
    drainLMin = max(flowSliderLMin, 0.0f);   // flow sensor slider reading
  } else {
    drainLMin = 2.2 * (1.0 - blockagePct / 100.0) * sqrt(head);
    flowSliderLMin = drainLMin;              // keep flow slider in sync
  }
  simRateCmMin = (inflowLMin - drainLMin) * 1000.0 / 600.0;  // 30x20 cm tank
}

// AUTO virtual sensors: ESP32 generates live rain + flow readings and
// the ML reads them through exactly the same path as manual sliders.
// Rain random-walks to a new weather target every ~15-25 s (faster at
// demo speed); blockage drifts up with debris in heavy rain and
// recovers when rain is low; drain flow follows level+blockage physics.
void updateAutoSensors(float dt) {
  if (!sensorAuto) return;
  float scale = ultrasonicMode ? 1.0f : sqrt(max(demoSpeed, 1.0f));
  unsigned long now = millis();
  if (now >= autoNextTargetMs) {
    int roll = random(0, 100);
    if (roll < 25) autoRainTarget = random(0, 9);          // clearing
    else if (roll < 60) autoRainTarget = random(10, 46);   // moderate
    else if (roll < 85) autoRainTarget = random(45, 81);   // heavy
    else autoRainTarget = random(80, 106);                 // storm burst
    autoNextTargetMs = now + (unsigned long)(random(15000, 25001) / scale);
  }
  rainMmHr += (autoRainTarget - rainMmHr) * (1.0f - expf(-dt * scale / 8.0f));
  rainMmHr = constrain(rainMmHr, 0.0f, 110.0f);
  if (rainMmHr > 50) blockagePct += dt * scale * 0.20f * (rainMmHr / 100.0f);
  else if (rainMmHr < 20) blockagePct -= dt * scale * 0.12f;
  blockagePct = constrain(blockagePct, 0.0f, 92.0f);
}

void readUltrasonic() {
  // HC-SR04 ping: Trig low 2 us, high 10 us, measure Echo pulse.
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  unsigned long echoUs = pulseIn(ECHO_PIN, HIGH, 30000UL);  // ~30 ms timeout
  float distCm = echoUs * 0.0343f / 2.0f;
  if (echoUs == 0 || distCm < 2.0f || distCm > 30.0f) {
    ultrasonicOk = false; ultraOkStreak = 0;
    if (++ultraFailCount >= 20) ultrasonicFault = true; // ~1 s no echo at 50 ms/ping
    return;
  }
  ultraFailCount = 0; ultraOkStreak++;
  ultrasonicOk = true;
  ultrasonicFault = false;
  lastUltraOkMs = millis();
  ultraBuf[ultraBufIdx] = distCm;
  ultraBufIdx = (ultraBufIdx + 1) % 3;
  if (ultraBufCount < 3) ultraBufCount++;
  // Median of buffered distances (rejects spikes / ripples)
  float sorted[3];
  for (int i = 0; i < ultraBufCount; i++) sorted[i] = ultraBuf[i];
  for (int i = 0; i < ultraBufCount; i++)
    for (int j = i + 1; j < ultraBufCount; j++)
      if (sorted[j] < sorted[i]) { float t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
  ultrasonicCm = sorted[ultraBufCount / 2];
  // Auto-live: stable HC-SR04 -> live sensing feeds ML/LEDs/barrier/OLED/
  // Supabase/dashboard, unless user manually chose Simulation this boot.
  if (!ultrasonicMode && !manualModeOverride && ultraOkStreak >= 3) {
    ultrasonicMode = true; autoUltrasonic = true;
    ultraLevelInit = false; measuredRateValid = false; ultraPrevLevelMs = 0;
  }
  if (!ultrasonicMode) return;  // ping also runs in sim mode for detection hint
  float rawLevel = constrain(SENSOR_HEIGHT_CM - ultrasonicCm, 0.0f, 12.0f);
  if (!ultraLevelInit) { levelCm = rawLevel; ultraLevelInit = true; }
  else levelCm += 0.92f * (rawLevel - levelCm);  // near-instant real-time update
  levelCm = constrain(levelCm, 0.0f, 12.0f);
  // Measured rate over ~500 ms windows (not per 50 ms ping: too noisy).
  unsigned long now = millis();
  if (ultraPrevLevelMs == 0) { ultraPrevLevelCm = levelCm; ultraPrevLevelMs = now; }
  else if (now - ultraPrevLevelMs >= 500) {
    float r = (levelCm - ultraPrevLevelCm) / ((now - ultraPrevLevelMs) / 60000.0f);
    r = constrain(r, -30.0f, 30.0f);
    measuredRateCmMin = measuredRateValid ? (0.5f * measuredRateCmMin + 0.5f * r) : r;
    measuredRateValid = true;
    ultraPrevLevelCm = levelCm; ultraPrevLevelMs = now;
  }
}

void tick() {
  unsigned long now = millis();
  // HC-SR04 ping every 50 ms (20/sec max reliable) in both modes, checked BEFORE
  // the tick dt gate so sensing is never delayed by it. Anchored
  // schedule; pulseIn timeout 30 ms. Level updates immediately.
  if (lastUltraPingMs == 0) {
    lastUltraPingMs = now;
    readUltrasonic();
  } else if (now - lastUltraPingMs >= ULTRASONIC_INTERVAL_MS) {
    lastUltraPingMs += ULTRASONIC_INTERVAL_MS;
    if (now - lastUltraPingMs >= ULTRASONIC_INTERVAL_MS) lastUltraPingMs = now;
    readUltrasonic();
    now = millis();
  }
  float dt = (now - lastTick) / 1000.0;
  if (dt < 0.01) return;
  lastTick = now;

  updateAutoSensors(dt);
  computeSimulation();
  updatePump(dt);
  if (!ultrasonicMode) {
    levelCm += simRateCmMin * (dt * demoSpeed) / 60.0;
    levelCm = constrain(levelCm, 0.0f, 12.0f);
    blendedRateCmMin = simRateCmMin;
  } else {
    // Level comes from readUltrasonic(); frozen while FAULT (no echo).
    bool fresh = measuredRateValid && (now - lastUltraOkMs < 2000);
    blendedRateCmMin = fresh ? (0.6 * measuredRateCmMin + 0.4 * simRateCmMin)
                             : simRateCmMin;
  }
  updateLevelMarks();

  if (now - lastMlTick >= 100) { // ML 10 Hz, tracks real-time level
    lastMlTick = now;
    mlConfidence = predictFloodRiskProbabilities(
        levelCm, blendedRateCmMin, rainMmHr, blockagePct, drainLMin, mlProb);
    mlClass = 0;
    if (mlProb[1] > mlProb[mlClass]) mlClass = 1;
    if (mlProb[2] > mlProb[mlClass]) mlClass = 2;
    mlMinutes = predictMinutesToCritical(levelCm, blendedRateCmMin, rainMmHr,
                                         blockagePct, drainLMin);
  }

  if (levelCm > peakCm) peakCm = levelCm;
  if (statusName() == "DANGER") dangerMillis += (unsigned long)(dt * 1000);
  updateBarrier();

  if (now - lastHistoryTick >= HISTORY_INTERVAL_MS) { // graph point every 100 ms
    lastHistoryTick = now;
    history[historyIndex] = (ultrasonicMode && ultrasonicFault) ? -1 : levelCm;
    historyIndex = (historyIndex + 1) % HISTORY_SIZE;
  }
}

void driveLeds() {
  unsigned long t = millis();
  String s = statusName();
  if (s == "FAULT") {
    unsigned long c = t % 1200;
    bool on = (c < 140) || (c >= 280 && c < 420);
    setLed(RED_PIN, on ? 255 : 0);
    setLed(GREEN_PIN, on ? 255 : 0);
  } else if (s == "DANGER") {
    setLed(RED_PIN, (t % 300) < 150 ? 255 : 0);
    setLed(GREEN_PIN, 0);
  } else if (s == "WATCH") {
    bool redTurn = (t % 800) < 400;
    setLed(RED_PIN, redTurn ? 255 : 0);
    setLed(GREEN_PIN, redTurn ? 0 : 255);
  } else {
    setLed(RED_PIN, 0);
    setLed(GREEN_PIN, 255);
  }
}

String statusJson() {
  updateLevelMarks();
  String j = "{";
  j += "\"mode\":\"" + String(ultrasonicMode ? "ultrasonic" : "simulation") + "\",";
  j += "\"redLed\":" + String(ledRedOn?"true":"false") + ",";
  j += "\"greenLed\":" + String(ledGreenOn?"true":"false") + ",";
  j += "\"level\":" + String(levelCm, 2) + ",";
  j += "\"electrodeCm\":" + String(electrodeCm, 0) + ",";
  j += "\"ultrasonicCm\":" + String(ultrasonicCm, 2) + ",";
  j += "\"ultrasonicOk\":" + String(ultrasonicOk ? "true" : "false") + ",";
  j += "\"sensorHeightCm\":15,\"autoUltrasonic\":" + String(autoUltrasonic ? "true" : "false") + ",";
  j += "\"manualModeOverride\":" + String(manualModeOverride ? "true" : "false") + ",";
  j += "\"lastUltraOkAgeMs\":" + String(lastUltraOkMs ? (long)(millis()-lastUltraOkMs) : -1) + ",";
  j += "\"ultrasonicIntervalMs\":" + String(ULTRASONIC_INTERVAL_MS) + ",";
  j += "\"nextUltraInMs\":" + String(lastUltraPingMs ? (long)max(0L, (long)(lastUltraPingMs + ULTRASONIC_INTERVAL_MS - millis())) : 0) + ",";
  j += "\"fault\":" + String((ultrasonicMode && ultrasonicFault) ? "true" : "false") + ",";
  j += "\"electrodes\":[";
  for (int i = 0; i < 5; i++) { if (i) j += ","; j += acceptedWet[i] ? "true" : "false"; }
  j += "],";
  j += "\"status\":\"" + statusName() + "\",";
  j += "\"mlClass\":" + String(mlClass) + ",";
  j += "\"mlMinutes\":" + String(mlMinutes, 1) + ",";
  j += "\"mlProb\":[" + String(mlProb[0], 4) + "," + String(mlProb[1], 4) +
       "," + String(mlProb[2], 4) + "],";
  j += "\"mlConfidence\":" + String(mlConfidence, 4) + ",";
  j += "\"mlModel\":\"" + String(FLOODGUARD_ML_MODEL_NAME) + "\",";
  j += "\"mlSamples\":100000000,";  // FLOODGUARD_ML_SAMPLES_TRAINED
  j += "\"mlAccuracy\":" + String(FLOODGUARD_ML_SYNTHETIC_ACCURACY, 4) + ",";
  j += "\"rate\":" + String(blendedRateCmMin, 2) + ",";
  j += "\"rain\":" + String(rainMmHr, 1) + ",";
  j += "\"blockage\":" + String(blockagePct, 1) + ",";
  j += "\"inflow\":" + String(inflowLMin, 2) + ",";
  j += "\"drainFlow\":" + String(drainLMin, 3) + ",";
  j += "\"sensorAuto\":" + String(sensorAuto ? "true" : "false") + ",";
  j += "\"flowSlider\":" + String(flowSliderLMin, 3) + ",";
  j += "\"flowOverride\":" + String(flowOverride ? "true" : "false") + ",";
  j += "\"barrier\":\"" + String(barrierClosed ? "CLOSED" : "OPEN") + "\",";
  j += "\"pumpMode\":\"" + pumpMode + "\",";
  j += "\"pumpSpeed\":" + String((int)roundf(pumpSpeedActual)) + ",";
  j += "\"pumpManualSpeed\":" + String(pumpManualSpeed) + ",";
  j += "\"pumpCutoff\":" + String(pumpCutoff ? "true" : "false") + ",";
  j += "\"oledPresent\":" + String(oledPresent ? "true" : "false") + ",";
  j += "\"oledAddr\":\"" + String(oledPresent ? (oledAddr == 0x3C ? "0x3C" : "0x3D") : "") + "\",";
  j += "\"servoDeg\":" + String(servoDeg, 1) + ",";
  j += "\"servoTarget\":" + String(servoTargetDeg, 1) + ",";
  j += "\"servoOpen\":" + String(servoOpenDeg, 1) + ",";
  j += "\"servoClosed\":" + String(servoClosedDeg, 1) + ",";
  j += "\"override\":\"" + barrierOverride + "\",";
  j += "\"risk\":" + String(riskScore()) + ",";
  j += "\"peak\":" + String(peakCm, 1) + ",";
  j += "\"dangerSec\":" + String(dangerMillis / 1000) + ",";
  j += "\"speed\":" + String(demoSpeed, 0) + ",";
  j += "\"cloud\":" + String(CLOUD_ENABLED ? "true" : "false") + ",";
  j += "\"wifi\":" + String(WiFi.status() == WL_CONNECTED ? "true" : "false") + ",";
  j += "\"staIp\":\"" + (WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString() : String("")) + "\",";
  j += "\"uploadCode\":" + String(lastUploadCode) + ",";
  j += "\"uptimeSec\":" + String(millis() / 1000) + ",";
  j += "\"freeHeap\":" + String(ESP.getFreeHeap()) + ",";
  j += "\"history\":[";
  for (int i = 0; i < HISTORY_SIZE; i++) {
    int idx = (historyIndex + i) % HISTORY_SIZE;
    if (i) j += ",";
    j += String(history[idx], 2);
  }
  j += "]}";
  return j;
}


// ===== OLED SSD1306 raw I2C driver (no external libraries) =====
// 5x7 font, 50 glyphs (A-Z 0-9 and punctuation), 250 bytes.
static const char OLED_FONT_CHARS[] = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.:%-+/><=()_!";
static const uint8_t OLED_FONT[][5] PROGMEM = {
  {0x00,0x00,0x00,0x00,0x00}, // ' '
  {0x7E,0x09,0x09,0x09,0x7E}, // 'A'
  {0x7F,0x49,0x49,0x49,0x36}, // 'B'
  {0x3E,0x41,0x41,0x41,0x41}, // 'C'
  {0x7F,0x41,0x41,0x41,0x3E}, // 'D'
  {0x7F,0x49,0x49,0x49,0x41}, // 'E'
  {0x7F,0x09,0x09,0x09,0x01}, // 'F'
  {0x3E,0x41,0x41,0x49,0x79}, // 'G'
  {0x7F,0x08,0x08,0x08,0x7F}, // 'H'
  {0x41,0x41,0x7F,0x41,0x41}, // 'I'
  {0x21,0x41,0x41,0x41,0x3F}, // 'J'
  {0x7F,0x08,0x14,0x22,0x41}, // 'K'
  {0x7F,0x40,0x40,0x40,0x40}, // 'L'
  {0x7F,0x02,0x0C,0x02,0x7F}, // 'M'
  {0x7F,0x02,0x04,0x08,0x7F}, // 'N'
  {0x3E,0x41,0x41,0x41,0x3E}, // 'O'
  {0x7F,0x09,0x09,0x09,0x06}, // 'P'
  {0x3E,0x41,0x51,0x21,0x5E}, // 'Q'
  {0x7F,0x09,0x19,0x29,0x46}, // 'R'
  {0x46,0x49,0x49,0x49,0x31}, // 'S'
  {0x01,0x01,0x7F,0x01,0x01}, // 'T'
  {0x3F,0x40,0x40,0x40,0x3F}, // 'U'
  {0x1F,0x20,0x40,0x20,0x1F}, // 'V'
  {0x7F,0x20,0x18,0x20,0x7F}, // 'W'
  {0x41,0x22,0x1C,0x22,0x41}, // 'X'
  {0x03,0x04,0x78,0x04,0x03}, // 'Y'
  {0x61,0x51,0x49,0x45,0x43}, // 'Z'
  {0x3E,0x49,0x45,0x43,0x3E}, // '0'
  {0x44,0x42,0x7F,0x40,0x40}, // '1'
  {0x42,0x61,0x51,0x49,0x46}, // '2'
  {0x21,0x41,0x45,0x4B,0x31}, // '3'
  {0x18,0x14,0x12,0x7F,0x10}, // '4'
  {0x27,0x45,0x45,0x45,0x39}, // '5'
  {0x3E,0x49,0x49,0x49,0x30}, // '6'
  {0x01,0x01,0x79,0x05,0x03}, // '7'
  {0x36,0x49,0x49,0x49,0x36}, // '8'
  {0x06,0x49,0x49,0x49,0x3E}, // '9'
  {0x00,0x60,0x60,0x00,0x00}, // '.'
  {0x00,0x36,0x36,0x00,0x00}, // ':'
  {0x63,0x13,0x28,0x66,0x41}, // '%'
  {0x08,0x08,0x08,0x08,0x08}, // '-'
  {0x08,0x08,0x3E,0x08,0x08}, // '+'
  {0x60,0x10,0x08,0x06,0x01}, // '/'
  {0x41,0x22,0x14,0x08,0x00}, // '>'
  {0x00,0x08,0x14,0x22,0x41}, // '<'
  {0x14,0x14,0x14,0x14,0x14}, // '='
  {0x00,0x1C,0x22,0x41,0x00}, // '('
  {0x00,0x41,0x22,0x1C,0x00}, // ')'
  {0x40,0x40,0x40,0x40,0x40}, // '_'
  {0x00,0x00,0x5F,0x00,0x00}, // '!'
};
static uint8_t oledFb[1024];  // 128x64 framebuffer, page-major

bool oledCmd(uint8_t c) {
  Wire.beginTransmission(oledAddr);
  Wire.write(0x00); Wire.write(c);
  return Wire.endTransmission() == 0;
}
bool oledInit() {
  Wire.begin(OLED_SDA_PIN, OLED_SCL_PIN);
  Wire.setClock(400000);
  Wire.setTimeOut(50);  // never hang the dashboard on a missing OLED
  const uint8_t addrs[2] = {0x3C, 0x3D};
  for (int i = 0; i < 2; i++) {
    Wire.beginTransmission(addrs[i]);
    if (Wire.endTransmission() == 0) { oledAddr = addrs[i]; break; }
  }
  if (!oledAddr) { oledPresent = false; return false; }
  const uint8_t init[] = {0xAE,0xD5,0x80,0xA8,0x3F,0xD3,0x00,0x40,
    0x8D,0x14,0x20,0x00,0xA1,0xC8,0xDA,0x12,0x81,0xCF,0xD9,0xF1,
    0xDB,0x40,0xA4,0xA6,0xAF};
  for (uint8_t c : init) if (!oledCmd(c)) { oledPresent = false; return false; }
  oledPresent = true;
  Serial.print("OLED SSD1306 detected at 0x");
  Serial.println(oledAddr, HEX);
  return true;
}
void oledPixel(int x, int y, bool on) {
  if (x < 0 || x > 127 || y < 0 || y > 63) return;
  uint8_t &b = oledFb[(y / 8) * 128 + x];
  if (on) b |= (1 << (y % 8)); else b &= ~(1 << (y % 8));
}
void oledText(int x, int y, const String &t, int scale) {
  for (unsigned i = 0; i < t.length(); i++) {
    char ch = toupper(t[i]);
    const char *hit = strchr(OLED_FONT_CHARS, ch);
    int idx = hit ? (int)(hit - OLED_FONT_CHARS) : 0;
    for (int col = 0; col < 5; col++) {
      uint8_t bits = pgm_read_byte(&OLED_FONT[idx][col]);
      for (int row = 0; row < 7; row++) if (bits & (1 << row))
        for (int dx = 0; dx < scale; dx++)
          for (int dy = 0; dy < scale; dy++)
            oledPixel(x + col * scale + dx, y + row * scale + dy, true);
    }
    x += 6 * scale;
    if (x > 127) break;
  }
}
void oledFlush() {
  for (int page = 0; page < 8; page++) {
    oledCmd(0xB0 + page); oledCmd(0x00); oledCmd(0x10);
    for (int chunk = 0; chunk < 128; chunk += 32) {
      Wire.beginTransmission(oledAddr);
      Wire.write(0x40);
      for (int i = 0; i < 32; i++) Wire.write(oledFb[page * 128 + chunk + i]);
      if (Wire.endTransmission() != 0) return;  // give up quietly
    }
  }
}
void oledUpdate() {
  if (!oledPresent) return;
  unsigned long now = millis();
  if (now - lastOledMs < 500) return;  // max 2 Hz
  lastOledMs = now;
  memset(oledFb, 0, sizeof(oledFb));
  String ip = (WiFi.status() == WL_CONNECTED)
      ? WiFi.localIP().toString() : String("");
  int dot = ip.lastIndexOf('.');
  String title = "FLOODGUARD AI";
  if (dot >= 0) title += " ." + ip.substring(dot + 1);
  oledText(0, 0, title, 1);
  String st = statusName();
  oledText(0, 9, st, 2);  // big status
  char buf[32];
  snprintf(buf, sizeof(buf), "LV %.2fCM RATE%+.2f", levelCm, blendedRateCmMin);
  oledText(0, 26, buf, 1);
  snprintf(buf, sizeof(buf), "ML %s %.0f%% ETA%.0fM",
           floodRiskName(mlClass), mlConfidence * 100, mlMinutes);
  oledText(0, 35, buf, 1);
  if (ultrasonicOk)
    snprintf(buf, sizeof(buf), "US%.1fCM R%.0f F%.2f", ultrasonicCm, rainMmHr, drainLMin);
  else
    snprintf(buf, sizeof(buf), "US--CM R%.0f F%.2f", rainMmHr, drainLMin);
  oledText(0, 44, buf, 1);
  String log = !CLOUD_ENABLED ? "NOLOG" :
      (lastUploadCode == 201 ? "LOGOK" : "LOG--");
  snprintf(buf, sizeof(buf), "%s PUMP%.0f%% %s",
           barrierClosed ? "CLOSED" : "OPEN", pumpSpeedActual, log.c_str());
  oledText(0, 53, buf, 1);
  oledFlush();
}

// ===== 5V pump control (GPIO23 PWM signal -> driver stage) =====
// AUTO: speed follows rain (rain<5 off, else 35-100% so the pump
// actually starts). Safety cutoff: level>=11 cm or FAULT forces the
// pump off (overflow protection); resumes below 10 cm, fault clear.
float pumpTargetSpeed() {
  if (pumpCutoff) return 0;
  if (pumpMode == "on") return pumpManualSpeed;
  if (pumpMode == "auto") {
    if (rainMmHr < 5) return 0;
    return 35.0f + 65.0f * constrain((rainMmHr - 5) / 105.0f, 0.0f, 1.0f);
  }
  return 0;
}
void updatePump(float dt) {
  if (levelCm >= 11.0f || statusName() == "FAULT") pumpCutoff = true;
  else if (pumpCutoff && levelCm < 10.0f) pumpCutoff = false;
  float target = pumpTargetSpeed();
  pumpSpeedActual += (target - pumpSpeedActual) * (1.0f - expf(-dt * 2.0f));
  if (target == 0 && pumpSpeedActual < 1.0f) pumpSpeedActual = 0;
  if (fabsf(target - pumpSpeedActual) < 0.5f) pumpSpeedActual = target;
  ledcWrite(PUMP_PIN, (int)roundf(pumpSpeedActual * 255.0f / 100.0f));
}

// ===== Servo barrier (GPIO13, 50 Hz LEDC, no library) =====
// Pulse: 0 deg = 500 us, 90 deg = 1500 us, 180 deg = 2500 us.
// 16-bit duty at 50 Hz (20000 us period): duty = pulse/20000*65535.
uint32_t servoDutyForDeg(float deg) {
  float pulseUs = 500.0f + constrain(deg, 0.0f, 180.0f) * (2000.0f / 180.0f);
  return (uint32_t)roundf(pulseUs / 20000.0f * 65535.0f);
}
void servoWriteDeg(float deg) {
  if (fabsf(deg - servoLastWrittenDeg) <= 0.5f) return;  // anti-jitter
  servoLastWrittenDeg = deg;
  ledcWrite(SERVO_PIN, servoDutyForDeg(deg));
}
void updateServo() {
  static unsigned long lastMs = 0;
  unsigned long now = millis();
  float dt = lastMs ? (now - lastMs) / 1000.0f : 0.0f;
  lastMs = now;
  if (servoSweepActive) {
    const float sweepAngles[4] = {0.0f, 90.0f, 180.0f, 90.0f};
    servoTargetDeg = sweepAngles[servoSweepStage];
    if ((fabsf(servoDeg - servoTargetDeg) < 1.0f && now - servoSweepStageMs > 400) ||
        now - servoSweepStageMs > 3000) {
      servoSweepStage++;
      servoSweepStageMs = now;
      if (servoSweepStage >= 4) servoSweepActive = false;
    }
  } else if (now < servoManualUntilMs) {
    servoTargetDeg = servoManualDeg;
  } else {
    servoTargetDeg = barrierClosed ? servoClosedDeg : servoOpenDeg;
  }
  float maxStep = 90.0f * dt;  // 90 deg/sec, non-blocking
  if (servoDeg < servoTargetDeg) servoDeg = min(servoDeg + maxStep, servoTargetDeg);
  else if (servoDeg > servoTargetDeg) servoDeg = max(servoDeg - maxStep, servoTargetDeg);
  servoWriteDeg(servoDeg);
}

String pageHtml() {
  return String(R"HTML(
<!DOCTYPE html><html><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>FloodGuard AI — Scientific Dashboard</title><style>
:root{--bg:#d7e5ec;--panel:#f4f8fa;--panel2:#e4eef3;--ink:#10222e;--muted:#4d6575;
--line:#b4c9d4;--accent:#0e7c9c;--water:#1b9bc4;--safe:#1d9e62;--watch:#d98a06;
--danger:#d63a2f;--fault:#8b46c7;--chip:#fff;--shadow:0 12px 30px rgba(16,52,72,.16);
--state:var(--safe)}
@media(prefers-color-scheme:dark){:root{--bg:#06121b;--panel:#0d212f;--panel2:#12303f;
--ink:#e6f2f7;--muted:#93b2c2;--line:#224657;--accent:#35b6d9;--water:#27a8cf;
--safe:#2ecc7f;--watch:#f2a93b;--danger:#ff5a4d;--fault:#c084fc;--chip:#14303f;
--shadow:0 14px 32px rgba(0,0,0,.5)}}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--ink);
background:radial-gradient(1100px 520px at 85% -10%,rgba(14,124,156,.16),transparent 60%),
radial-gradient(900px 500px at -10% 0%,rgba(27,155,196,.12),transparent 55%),var(--bg);
margin:0 auto;padding:18px 26px 34px;text-align:center;max-width:1540px;min-width:1024px;
transition:background .6s}
body[data-state=WATCH]{--state:var(--watch)}body[data-state=DANGER]{--state:var(--danger)}
body[data-state=FAULT]{--state:var(--fault)}
h1{font-size:36px;margin:4px 0 0;font-weight:800;letter-spacing:-.02em}
h3{margin:14px 0 8px;font-size:13px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.card>h3:first-child{margin-top:0;color:var(--accent)}
.sub{color:var(--muted);margin:4px 0 10px;font-size:13.5px}
.mono,b,.ppct,#log,.stat b{font-family:ui-monospace,Menlo,Consolas,monospace;
font-variant-numeric:tabular-nums}
.card{background:var(--panel);border:1px solid var(--line);border-radius:16px;
padding:18px;margin:0;box-shadow:var(--shadow);transition:border-color .35s,box-shadow .35s}
body[data-state=DANGER] .card{border-color:rgba(214,58,47,.45)}
body[data-state=WATCH] .card{border-color:rgba(217,138,6,.45)}
.wrap{display:grid;grid-template-columns:repeat(12,1fr);gap:16px;align-items:start}
.wrap>.card:nth-child(1){grid-column:span 7;grid-row:span 2}
.wrap>.card:nth-child(2),.wrap>.card:nth-child(3){grid-column:span 5}
.wrap>.card:nth-child(4),.wrap>.card:nth-child(5),.wrap>.card:nth-child(6){grid-column:span 4}
.wrap>.card:nth-child(7){grid-column:span 12}
@media(max-width:1100px){body{min-width:0;padding:14px}.wrap>.card{grid-column:span 12!important}
.simctl{grid-template-columns:1fr!important}.tabbtn{min-width:0;flex:1}}
#status{display:inline-flex;align-items:center;gap:10px;font-size:30px;font-weight:800;
letter-spacing:.04em;color:#fff;background:var(--state);border-radius:999px;
padding:8px 30px 8px 22px;transition:background .35s,box-shadow .35s}
#status::before{content:'';width:14px;height:14px;border-radius:50%;background:#fff;
animation:pulseDot 1.6s ease-in-out infinite}
@keyframes pulseDot{0%,100%{transform:scale(1);opacity:.95}50%{transform:scale(1.35);opacity:.6}}
body[data-state=WATCH] #status{animation:pillPulse 1.4s ease-out infinite}
body[data-state=DANGER] #status{box-shadow:0 0 22px rgba(214,58,47,.55);
animation:pillPulse .9s ease-out infinite}
body[data-state=FAULT] #status{box-shadow:0 0 22px rgba(139,70,199,.55)}
@keyframes pillPulse{0%{box-shadow:0 0 0 0 rgba(214,58,47,.45)}
100%{box-shadow:0 0 0 16px rgba(214,58,47,0)}}
#level{font-size:19px;margin-top:8px;font-family:ui-monospace,monospace;
font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin-top:10px}
@media(min-width:520px){.grid3{grid-template-columns:1fr 1fr 1fr}}
.stat{background:var(--chip);border:1px solid var(--line);border-radius:14px;
padding:10px 6px;transition:border-color .3s,transform .2s}
.stat:hover{transform:translateY(-1px)}
.stat b{display:block;font-size:17px}
.stat span{color:var(--muted);font-size:10px;letter-spacing:.06em;font-weight:700}
.stat i{display:block;color:var(--muted);font-size:10px;font-style:normal;margin-top:2px}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:8px;
border-radius:99px;margin:14px 0;cursor:pointer;outline:none;
background:linear-gradient(90deg,var(--accent) var(--fill,50%),var(--panel2) var(--fill,50%));
transition:opacity .25s}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:22px;height:22px;
border-radius:50%;background:#fff;border:2px solid var(--accent);
box-shadow:0 2px 8px rgba(16,52,72,.3);transition:transform .15s}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.18)}
input[type=range]::-moz-range-thumb{width:20px;height:20px;border-radius:50%;
background:#fff;border:2px solid var(--accent)}
button{background:var(--chip);color:var(--ink);border:1px solid var(--line);
border-radius:11px;padding:11px 12px;margin:4px;font-size:14.5px;font-weight:600;
min-width:118px;cursor:pointer;transition:border-color .15s,background .15s,
transform .15s,box-shadow .15s,color .15s}
button:hover{transform:translateY(-2px);border-color:var(--accent);
box-shadow:0 6px 14px rgba(16,52,72,.16)}
button:active{transform:translateY(0) scale(.97)}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.warn{border-color:var(--watch);color:var(--watch)}
.danger{border-color:var(--danger);color:var(--danger)}
.ok{border-color:var(--safe);color:var(--safe)}
.grey{color:var(--muted)}
#log{text-align:left;font-size:12.5px;max-height:150px;overflow:auto;line-height:1.6}
#log div{padding:5px 2px;border-bottom:1px dashed var(--line);
animation:logIn .45s cubic-bezier(.2,.9,.3,1)}
@keyframes logIn{from{opacity:0;transform:translateY(-8px)}to{opacity:1;transform:none}}
canvas{width:100%;background:#0b1c28;border:1px solid var(--line);border-radius:14px;
box-shadow:inset 0 0 0 1px rgba(255,255,255,.03)}
#chart{height:320px}#nn{height:270px}
.dot{display:inline-flex;align-items:center;justify-content:center;width:38px;height:38px;
border-radius:50%;background:var(--chip);border:1px solid var(--line);color:var(--muted);
margin:8px 3px 2px;font-size:12px;font-weight:700;font-family:ui-monospace,monospace;
transition:background .25s,color .25s,box-shadow .25s,transform .25s}
.dot.wet{background:var(--water);color:#fff;border-color:var(--water);
box-shadow:0 0 16px var(--water);transform:scale(1.08);
animation:bulbPulse 1.5s ease-in-out infinite}
@keyframes bulbPulse{0%,100%{box-shadow:0 0 8px var(--water)}
50%{box-shadow:0 0 20px var(--water)}}
.prow{display:flex;align-items:center;gap:8px;margin:7px 0;text-align:left}
.prow label{width:64px;font-size:12px;font-weight:700}
.pbar{flex:1;background:var(--panel2);border:1px solid var(--line);border-radius:99px;
height:16px;overflow:hidden;position:relative}
.pfill{height:100%;width:0%;border-radius:99px;position:relative;overflow:hidden;
transition:width .12s linear}
.pfill::after{content:'';position:absolute;inset:0;
background:linear-gradient(100deg,transparent 30%,rgba(255,255,255,.45) 50%,transparent 70%);
animation:shimmer 1.8s linear infinite}
@keyframes shimmer{from{transform:translateX(-100%)}to{transform:translateX(100%)}}
.ppct{width:58px;text-align:right;font-size:13px}
.feat{text-align:left;font-size:12px;color:var(--muted);line-height:1.75}
.cap{font-size:11.5px;color:var(--muted);margin:6px 0 0;line-height:1.5}
.tabs{display:flex;gap:8px;justify-content:center;margin:10px auto 16px;
background:var(--panel);border:1px solid var(--line);border-radius:999px;
padding:5px;width:fit-content;box-shadow:var(--shadow)}
.tabbtn{background:transparent;border:1px solid transparent;color:var(--muted);
border-radius:999px;padding:11px 30px;font-size:16px;font-weight:700;min-width:230px;margin:0}
.tabbtn:hover{transform:none;box-shadow:none;color:var(--ink)}
.tabbtn.active{background:var(--accent);color:#fff;border-color:var(--accent);
box-shadow:0 6px 16px rgba(14,124,156,.4)}
#simSection{display:none;text-align:center}
.tabfade{animation:tabIn .38s cubic-bezier(.2,.9,.3,1)}
@keyframes tabIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
#simCanvas{width:100%;height:auto}
.simbar{display:flex;gap:14px;align-items:center;justify-content:space-between;
margin:0 0 10px;font-family:ui-monospace,monospace;font-size:14px;flex-wrap:wrap;
background:var(--panel);border:1px solid var(--line);border-radius:14px;
padding:10px 16px;box-shadow:var(--shadow)}
#fps{color:var(--safe);font-weight:800;font-size:18px}
#syncInfo{color:var(--accent)}
.simctl{display:grid;grid-template-columns:1.25fr 1.45fr .9fr;gap:16px;
margin-top:14px;text-align:left}
.simctl .card{padding:14px}.simctl h3{font-size:12px}
.modebtn{background:var(--chip);border:1px solid var(--line);color:var(--muted);min-width:140px}
.modebtn.activeMode{background:var(--accent);color:#fff;border-color:var(--accent);
box-shadow:0 6px 16px rgba(14,124,156,.35)}
.sensorAutoNote{color:var(--accent);font-size:12.5px;min-height:16px}
@media(prefers-reduced-motion:reduce){
*,*::before,*::after{animation:none!important;transition:none!important}}
</style></head><body data-state='SAFE'>
<h1>🌊 FloodGuard AI</h1>
<p class='sub'>Scientific telemetry · 30×20 cm scale-model tank · critical level 10 cm<br>
Ultrasonic HC-SR04 (real, Trig D25 Echo D26 via 1k/2k divider) + virtual rain/flow (simulated) + on-device neural network</p>
<div class='tabs'>
<button class='tabbtn active' id='tabDash' onclick="showTab('dash')">📊 Dashboard</button>
<button class='tabbtn' id='tabSim' onclick="showTab('sim')">🌊 Virtual Simulator</button>
</div>
<div class='card' id='liveUltra' style='max-width:1540px;margin:0 auto 16px;text-align:left'>
<h3>📡 LIVE ULTRASONIC MONITORING — HC-SR04 → ESP32 ML → Supabase → dashboard</h3>
<div class='grid grid3'>
<div class='stat'><b id='luDist'>—</b><span>DISTANCE TO WATER</span><i>Trig D25 · Echo D26 divider</i></div>
<div class='stat'><b id='luLevel'>—</b><span>CALCULATED LEVEL</span><i>15 cm − distance</i></div>
<div class='stat'><b id='luOk'>—</b><span>SENSOR</span><i id='luAge'>last echo —</i></div>
<div class='stat'><b id='luStatus'>—</b><span>STATUS</span><i id='luMode'>—</i></div>
<div class='stat'><b id='luMl'>—</b><span>ML PREDICTION</span><i id='luMlSub'>—</i></div>
<div class='stat'><b id='luBarrier'>—</b><span>BARRIER · SUPABASE</span><i id='luCloud'>—</i></div>
</div><p class='cap'>20 sensor readings/sec (HC-SR04 max) · 60 FPS live display. Three valid pings auto-switch to Ultrasonic (real) unless you click Simulation. Rain/flow remain simulated.</p></div>
<div class='wrap' id='dashSection'>

<div class='card'><h3>Hydrology — live state</h3>
<div id='status'>SAFE</div><div id='level'>Level — cm</div>
<div><span class='dot' id='e0'>2</span><span class='dot' id='e1'>4</span>
<span class='dot' id='e2'>6</span><span class='dot' id='e3'>8</span>
<span class='dot' id='e4'>10</span></div>
<p class='sub' id='modeLabel'>Mode: SIMULATION</p>
<canvas id='chart' width='900' height='320'></canvas>
<p class='cap'>Hydrograph: level (cm) vs time · dashed = forecast extrapolation at current
rate-of-rise, shaded cone = growing uncertainty · WATCH ≥5 cm, DANGER ≥8.5 cm,
CRITICAL 10 cm (configurable demo zones for the scale model)</p>
<div class='grid grid3'>
<div class='stat'><b id='barrier'>OPEN</b><span>BARRIER</span></div>
<div class='stat'><b id='risk'>0</b><span>RISK SCORE /100</span></div>
<div class='stat'><b id='rate'>—</b><span>RATE OF RISE</span><i id='rateMm'>— mm/min</i></div>
<div class='stat'><b id='tWatch'>—</b><span>TIME TO WATCH (5 cm)</span><i>at current rate</i></div>
<div class='stat'><b id='tDanger'>—</b><span>TIME TO DANGER (8.5 cm)</span><i>at current rate</i></div>
<div class='stat'><b id='eta'>—</b><span>ML MIN TO CRITICAL</span><i>neural-network head</i></div>
<div class='stat'><b id='peak'>—</b><span>PEAK LEVEL</span></div>
<div class='stat'><b id='dangerSec'>0 s</b><span>TIME IN DANGER</span></div>
<div class='stat'><b id='quality'>—</b><span>DATA QUALITY</span><i id='qualitySub'>—</i></div>
<div class='stat'><b id='cloud'>OFF</b><span>SUPABASE CLOUD LOG</span></div>
<div class='stat'><b id='uptime'>—</b><span>ESP32 UPTIME</span><i id='heap'>free heap —</i></div>
<div class='stat'><b id='samples'>0</b><span>TELEMETRY SAMPLES</span><i>this page session, 1 Hz</i></div>
</div></div>

<div class='card'><h3>Physics — derived quantities</h3>
<p class='sub'>Computed live from level h · tank base A = 30×20 cm = 0.060 m² · ρ = 1000 kg/m³ · g = 9.81 m/s²</p>
<div class='grid grid3'>
<div class='stat'><b id='vol'>—</b><span>WATER VOLUME</span><i>V = A·h</i></div>
<div class='stat'><b id='mass'>—</b><span>WATER MASS</span><i>m = ρ·V</i></div>
<div class='stat'><b id='press'>—</b><span>BASE PRESSURE</span><i>P = ρ·g·h</i></div>
<div class='stat'><b id='netflow'>—</b><span>NET FLOW dV/dt</span><i>Qin − Qout (sim sensors)</i></div>
<div class='stat'><b id='flows'>—</b><span>INFLOW / DRAIN</span><i>L/min, simulated</i></div>
<div class='stat'><b id='torr'>—</b><span>DRAIN EXIT SPEED</span><i>v = √(2gh) Torricelli</i></div>
<div class='stat'><b id='pe'>—</b><span>POTENTIAL ENERGY</span><i>E = ½·m·g·h</i></div>
<div class='stat'><b id='freeboard'>—</b><span>FREEBOARD</span><i>10 cm − h</i></div>
<div class='stat'><b id='headroom'>—</b><span>HEADROOM VOLUME</span><i>litres to critical</i></div>
</div>
<p class='cap'>Scale-model physics: exact for this tank geometry; rain/drain flows are
simulated inputs, so flow-derived values inherit that simulation.</p></div>

<div class='card'><h3>Neural Inference — MLP on ESP32</h3>
<canvas id='nn' width='760' height='270'></canvas>
<p class='cap'>12 engineered features → 32 → 32 (ReLU) → softmax · hidden layers drawn
representatively (8 of 32 nodes) · output glow ∝ live probability</p>
<div class='prow'><label style='color:#4ade80'>SAFE</label>
<div class='pbar'><div class='pfill' id='pSafe' style='background:#4ade80'></div></div>
<span class='ppct' id='pSafePct'>—</span></div>
<div class='prow'><label style='color:#fbbf24'>WATCH</label>
<div class='pbar'><div class='pfill' id='pWatch' style='background:#fbbf24'></div></div>
<span class='ppct' id='pWatchPct'>—</span></div>
<div class='prow'><label style='color:#ff5a5a'>DANGER</label>
<div class='pbar'><div class='pfill' id='pDanger' style='background:#ff5a5a'></div></div>
<span class='ppct' id='pDangerPct'>—</span></div>
<div class='grid grid3'>
<div class='stat'><b id='ml'>SAFE</b><span>ML PREDICTION</span></div>
<div class='stat'><b id='mlConf'>—</b><span>CONFIDENCE</span><i>max softmax p</i></div>
<div class='stat'><b id='entropy'>—</b><span>ENTROPY H</span><i>−Σ p·log₂p, bits (max 1.585)</i></div>
<div class='stat'><b id='mlEta2'>—</b><span>MIN TO CRITICAL</span><i>regression head</i></div>
<div class='stat'><b id='margin'>—</b><span>DECISION MARGIN</span><i>p₁ − p₂</i></div>
<div class='stat'><b>1,604</b><span>PARAMETERS</span><i>weights + biases, both heads</i></div>
</div>
<p class='feat mono' id='mlFeat'>Live input features: —</p>
<p class='sub' id='mlInfo'>Model card: —</p>
</div>

<div class='card'><h3>Controls</h3>
<button class='ok' onclick="send('/mode?m=simulation')">Simulation</button>
<button onclick="send('/mode?m=ultrasonic')">Ultrasonic (real)</button>
<p class='cap'>HC-SR04 wiring: VCC→5V rail · GND→GND · Trig→D25 · Echo→D26 via
1k/2k divider (compulsory) · sensor face 15 cm above tank bottom, pointing down.
Dots = level marks 2/4/6/8/10 cm derived from ultrasonic level.</p>
<h3>Manual level (simulation, cm)</h3>
<input type='range' min='0' max='12' step='0.1' value='3' oninput="send('/level?v='+this.value)">
<h3>Virtual sensors — rain + flow</h3>
<button class='modebtn manualBtn activeMode' onclick="sensorMode(0)">✋ Manual</button>
<button class='modebtn autoBtn' onclick="sensorMode(1)">🤖 AUTO (ML live readings)</button>
<p class='sensorAutoNote' id='sensorModeLabel'>MANUAL — you set the virtual sensor readings</p>
<h3>Rain sensor (virtual): <span id='rainVal'>10</span> mm/hr</h3>
<input id='rainSlider' type='range' min='0' max='110' step='0.5' value='10'
 oninput="document.getElementById('rainVal').textContent=this.value;send('/rain?v='+this.value)">
<h3>Flow sensor (virtual, drain): <span id='flowVal'>0.30</span> L/min</h3>
<input id='flowSlider' type='range' min='0' max='2.5' step='0.01' value='0.3'
 oninput="document.getElementById('flowVal').textContent=(+this.value).toFixed(2);send('/flow?v='+this.value)">
<h3>Drain blockage: <span id='blockVal'>20</span>%</h3>
<input id='blockSlider' type='range' min='0' max='100' value='20'
 oninput="document.getElementById('blockVal').textContent=this.value;send('/blockage?v='+this.value)">

<h3>Water pump (5V, GPIO23 signal)</h3>
<button class='modebtn pumpBtn' data-m='off' onclick="pumpModeSet('off')">OFF</button>
<button class='modebtn pumpBtn' data-m='on' onclick="pumpModeSet('on')">ON</button>
<button class='modebtn pumpBtn' data-m='auto' onclick="pumpModeSet('auto')">AUTO follow rain</button>
<p class='sensorAutoNote' id='pumpStatus'>Pump OFF</p>
<h3>Pump speed (manual): <span id='pumpSpeedVal'>60</span>%</h3>
<input id='pumpSpeed' type='range' min='0' max='100' value='60'
 oninput="pumpSpeedSet(this.value)">
<p class='cap' id='oledStatus'>OLED: checking…</p>
<p class='cap'>Wiring: OLED VCC→3V3 GND→GND SCL→D22 SDA→D21 ·
Pump: D23 signal → transistor/MOSFET/relay driver, pump on separate
5V supply + flyback diode — never power the pump from GPIO23.
AUTO pump + AUTO sensors: pump physically creates inflow matching
the virtual rain. Safety cutoff at 11 cm / FAULT, resumes below 10 cm.</p>
<h3>Demo speed (simulation time)</h3>
<button class='grey' onclick="send('/speed?v=1')">×1 real</button>
<button class='grey' onclick="send('/speed?v=10')">×10</button>
<button class='grey' onclick="send('/speed?v=30')">×30</button>
</div>
<div class='card'><h3>Scenarios</h3>
<button class='ok' onclick="scenario('drizzle')">Drizzle</button>
<button class='warn' onclick="scenario('heavy')">Heavy rain</button>
<button class='danger' onclick="scenario('cloudburst')">Cloudburst + blocked</button>
<button class='ok' onclick="scenario('recovery')">Recovery</button>
<button class='grey' onclick="send('/reset')">Reset stats</button>
</div>
<div class='card'><h3>Barrier override</h3>
<button class='ok' onclick="send('/override?o=auto')">AUTO</button>
<button onclick="send('/override?o=open')">Force OPEN</button>
<button class='danger' onclick="send('/override?o=closed')">Force CLOSED</button>
<h3>Servo barrier (GPIO13)</h3>
<p class='sensorAutoNote' id='servoStatus'>Servo —°</p>
<button class='ok' onclick="servoTestOpen()">Test OPEN</button>
<button class='danger' onclick="servoTestClosed()">Test CLOSED</button>
<button class='grey' onclick="send('/servo?sweep=1')">Sweep test</button>
<p class='cap'>Wiring: signal → D13 · servo red → external 5V supply ·
brown/black → GND common with ESP32. Never power servo from ESP32 3V3.
No relay needed. Test moves return to barrier control after 10 s.</p>
</div>
<div class='card'><h3>Event log</h3><div id='log'></div></div>
</div>
<div id='simSection'>
<div class='simbar'><span id='fps'>— FPS</span>
<span id='syncInfo'>● SYNCED WITH ESP32 · waiting for first /status poll…</span>
<span style='color:#8fa6b3'>60 FPS live display · requestAnimationFrame (up to display refresh) · state interpolated between 20/sec live polls</span></div>
<canvas id='simCanvas' width='1400' height='620'></canvas>
<p class='cap'>Virtual simulator — mirrors live ESP32 state; live HC-SR04 ultrasonic sensing (Trig D25/Echo D26), rain/flow simulated ·
tank level, level marks, barrier, LEDs and ML readout all follow the board in real time</p>
<div class='simctl'>
<div class='card'><h3>Scenarios (sent to ESP32)</h3>
<button class='ok' onclick="scenario('drizzle')">Drizzle</button>
<button class='warn' onclick="scenario('heavy')">Heavy rain</button>
<button class='danger' onclick="scenario('cloudburst')">Cloudburst + blocked</button>
<button class='ok' onclick="scenario('recovery')">Recovery</button></div>
<div class='card'><h3>Virtual sensors — rain + flow</h3>
<button class='modebtn manualBtn activeMode' onclick="sensorMode(0)">✋ Manual</button>
<button class='modebtn autoBtn' onclick="sensorMode(1)">🤖 AUTO (ML live readings)</button>
<p class='sensorAutoNote' id='simSensorModeLabel'>MANUAL — you set the virtual sensor readings</p>
<h3>Rain sensor (virtual): <span id='simRainVal'>10</span> mm/hr</h3>
<input id='simRain' type='range' min='0' max='110' step='0.5' value='10'
 oninput="simSlider('rain',this.value)">
<h3>Flow sensor (virtual, drain): <span id='simFlowVal'>0.30</span> L/min</h3>
<input id='simFlow' type='range' min='0' max='2.5' step='0.01' value='0.3'
 oninput="simSlider('flow',this.value)">
<h3>Drain blockage: <span id='simBlockVal'>20</span>%</h3>
<input id='simBlock' type='range' min='0' max='100' value='20'
 oninput="simSlider('block',this.value)"></div>
<div class='card'><h3>Barrier override</h3>
<button class='ok' onclick="send('/override?o=auto')">AUTO</button>
<button onclick="send('/override?o=open')">OPEN</button>
<button class='danger' onclick="send('/override?o=closed')">CLOSED</button>
<h3>Water pump (5V, GPIO23)</h3>
<button class='modebtn pumpBtn' data-m='off' onclick="pumpModeSet('off')">OFF</button>
<button class='modebtn pumpBtn' data-m='on' onclick="pumpModeSet('on')">ON</button>
<button class='modebtn pumpBtn' data-m='auto' onclick="pumpModeSet('auto')">AUTO rain</button>
<p class='sensorAutoNote' id='simPumpStatus'>Pump OFF</p>
<h3>Pump speed: <span id='simPumpSpeedVal'>60</span>%</h3>
<input id='simPumpSpeed' type='range' min='0' max='100' value='60'
 oninput="pumpSpeedSet(this.value)">
<p class='cap' id='simOledStatus'>OLED: checking…</p>
<p class='cap'>HC-SR04: VCC 5V · GND · Trig D25 · Echo D26 via 1k/2k divider · face 15 cm above tank bottom. D23 is signal only → transistor/MOSFET/relay, pump on
separate 5V + flyback diode. OLED: VCC 3V3 · GND · SCL D22 · SDA D21.</p>
<h3>Servo barrier (GPIO13)</h3>
<p class='sensorAutoNote' id='simServoStatus'>Servo —°</p>
<button class='ok' onclick="servoTestOpen()">Test OPEN</button>
<button class='danger' onclick="servoTestClosed()">Test CLOSED</button>
<button class='grey' onclick="send('/servo?sweep=1')">Sweep test</button>
<p class='cap'>Signal D13 · red → external 5V · brown → GND common with
ESP32 · never ESP32 3V3 · no relay needed.</p>
</div>
</div></div>
<p class='sub'>Critical 10 cm · barrier reopens below 6 cm · rain/flow simulated ·
scale-model prototype, not a certified public-road safety system</p>
<script>
let lastStatus='',synced=false,samples=0,phase=0;
let latestStatus=null,lastPollAt=0;
const _ec={};const $=id=>_ec[id]||(_ec[id]=document.getElementById(id));
const REDUCED=matchMedia('(prefers-reduced-motion: reduce)').matches;
function paintSlider(el){if(!el)return;let pc=(el.value-el.min)/(el.max-el.min)*100;
el.style.setProperty('--fill',pc+'%');}
function paintAllSliders(){document.querySelectorAll('input[type=range]').forEach(paintSlider);}
function send(u){fetch(u);}
function scenario(s){send('/scenario?s='+s);synced=false;}
function sensorMode(a){send('/sensorauto?v='+a);}
function pumpModeSet(m){send('/pump?m='+m);}
function servoTestOpen(){send('/servo?deg='+(latestStatus?latestStatus.servoOpen:90));}
function servoTestClosed(){send('/servo?deg='+(latestStatus?latestStatus.servoClosed:0));}
function pumpSpeedSet(v){$('pumpSpeedVal').textContent=v;
$('simPumpSpeedVal').textContent=v;$('pumpSpeed').value=v;
$('simPumpSpeed').value=v;paintSlider($('pumpSpeed'));
paintSlider($('simPumpSpeed'));send('/pumpspeed?v='+v);}
function logEvent(m){let el=$('log'),d=document.createElement('div');
d.textContent=new Date().toLocaleTimeString()+' · '+m;
el.insertBefore(d,el.firstChild);
while(el.children.length>40)el.removeChild(el.lastChild);}
function fmtEta(min){if(!isFinite(min)||min>600)return'—';
if(min<=0)return'now';if(min<1)return Math.round(min*60)+' s';
return min>=59.5?'60+ min':min.toFixed(1)+' min';}
function etaTo(s,target){if(s.level>=target)return 0;
return s.rate>0.005?(target-s.level)/s.rate:Infinity;}

let chartCtx=null,chartBg=null,chartBgKey='',chartFpsEl=null;
let dashFps=60,dashFpsAt=0;
function smoothPath(x,pts){ // Catmull-Rom -> quadratic midpoints
x.moveTo(pts[0][0],pts[0][1]);
for(let i=1;i<pts.length-1;i++){
let mx=(pts[i][0]+pts[i+1][0])/2,my=(pts[i][1]+pts[i+1][1])/2;
x.quadraticCurveTo(pts[i][0],pts[i][1],mx,my);}
x.lineTo(pts[pts.length-1][0],pts[pts.length-1][1]);}
function chartBackground(W,H,L,T,pw,ph,histW,Y){
let key=W+'x'+H;
if(chartBg&&chartBgKey===key)return chartBg;
chartBg=document.createElement('canvas');chartBg.width=W;chartBg.height=H;
chartBgKey=key;let x=chartBg.getContext('2d');
// zones
x.fillStyle='rgba(251,191,36,.06)';x.fillRect(L,Y(8.5),pw,Y(5)-Y(8.5));
x.fillStyle='rgba(255,90,90,.08)';x.fillRect(L,T,pw,Y(8.5)-T);
// gridlines + y axis (cm)
x.font='10px monospace';x.textAlign='right';
for(let cm=0;cm<=12;cm+=2){x.strokeStyle='#16303f';x.beginPath();
x.moveTo(L,Y(cm));x.lineTo(L+pw,Y(cm));x.stroke();
x.fillStyle='#7e97a6';x.fillText(cm,L-4,Y(cm)+3);}
x.textAlign='left';x.fillText('cm',2,T+2);
// threshold lines
function thr(cm,col,lab){x.strokeStyle=col;x.setLineDash([5,4]);x.beginPath();
x.moveTo(L,Y(cm));x.lineTo(L+pw,Y(cm));x.stroke();x.setLineDash([]);
x.fillStyle=col;x.fillText(lab,L+4,Y(cm)-3);}
thr(5,'#fbbf24','WATCH 5');thr(8.5,'#ff5a5a','DANGER 8.5');thr(10,'#f472b6','CRITICAL 10');
// now divider + static x labels (history = 90 samples x 100 ms = 9 s)
let nowX=L+histW;
x.strokeStyle='#2b4a5e';x.beginPath();x.moveTo(nowX,T);x.lineTo(nowX,T+ph);x.stroke();
x.fillStyle='#7e97a6';x.textAlign='center';
x.fillText('-9 s',L+16,H-8);x.fillText('now',nowX,H-8);
return chartBg;}
function drawChart(s,now){
let c=$('chart');if(!chartCtx)chartCtx=c.getContext('2d');
let x=chartCtx,W=c.width,H=c.height;
if(!chartFpsEl){chartFpsEl=document.getElementById('chartFps');
if(!chartFpsEl){chartFpsEl=document.createElement('span');chartFpsEl.id='chartFps';
chartFpsEl.style.cssText='float:right;font:11px monospace;opacity:.75';
c.parentNode.insertBefore(chartFpsEl,c);}}
let L=34,R=8,T=10,B=22,pw=W-L-R,ph=H-T-B;
let histW=pw*0.68,fcW=pw-histW;               // right 32% = forecast
let Y=cm=>T+ph-(cm/12)*ph,nowX=L+histW;
x.clearRect(0,0,W,H);
x.drawImage(chartBackground(W,H,L,T,pw,ph,histW,Y),0,0);
x.font='10px monospace';
let horizon=s.rate>0.005?Math.min(Math.max((10-s.level)/s.rate,2),30):10;
x.fillStyle='#7e97a6';x.textAlign='center';
x.fillText('+'+horizon.toFixed(0)+' min forecast',nowX+fcW/2,H-8);
// history: smooth-scrolling filled area + smoothed line.
// Fractional shift between 100 ms history points, flows at display FPS;
// interpolated current level appended at the right edge (nowX).
let h=s.history,pts=[];
let off=REDUCED?0:Math.max(0,Math.min(1,((now||performance.now())-lastPollAt)/100));
for(let i=0;i<h.length;i++)if(h[i]>=0)
pts.push([L+(i-off)/(h.length-1)*histW,Y(h[i])]);
pts.push([nowX,Y(s.level)]);
if(pts.length>2){
x.save();x.beginPath();x.rect(L,T,histW,ph);x.clip();
x.beginPath();smoothPath(x,pts);
x.lineTo(nowX,Y(0));x.lineTo(pts[0][0],Y(0));x.closePath();
x.fillStyle='rgba(56,189,248,.20)';x.fill();
x.beginPath();smoothPath(x,pts);
x.strokeStyle='#38bdf8';x.lineWidth=2.5;x.lineJoin='round';x.stroke();
x.lineWidth=1;x.restore();}
// forecast: dashed extrapolation + widening uncertainty cone
let ent=entropy(s.mlProb);
let fx=t=>nowX+t*fcW, fy=t=>Y(Math.max(0,Math.min(12,s.level+s.rate*horizon*t)));
let sig=t=>(0.08+0.85*Math.sqrt(t)*(0.45+ent))*ph/12;   // cone half-width px
x.beginPath();x.moveTo(nowX,fy(0));
for(let i=1;i<=20;i++){let t=i/20;x.lineTo(fx(t),fy(t)-sig(t));}
for(let i=20;i>=0;i--){let t=i/20;x.lineTo(fx(t),fy(t)+sig(t));}
x.closePath();x.fillStyle='rgba(167,139,250,.16)';x.fill();
x.beginPath();x.moveTo(nowX,fy(0));
for(let i=1;i<=20;i++){let t=i/20;x.lineTo(fx(t),fy(t));}
x.strokeStyle='#a78bfa';x.setLineDash([6,4]);x.lineWidth=2;x.stroke();
x.setLineDash([]);x.lineWidth=1;
// current point
x.beginPath();x.arc(nowX,Y(s.level),4,0,7);x.fillStyle='#e0f2fe';x.fill();
x.fillStyle='#e0f2fe';x.textAlign='right';
x.fillText(s.level.toFixed(2)+' cm',nowX-6,Y(s.level)-7);
}
function entropy(p){let H=0;for(let i=0;i<3;i++)if(p[i]>1e-9)H-=p[i]*Math.log2(p[i]);return H;}

function features(s){
let eta=s.rate>0.01?Math.min(60,Math.max(0,(10-s.level)/s.rate)):60;
let inflow=s.rain*0.031,net=inflow-s.drainFlow;
return [['h/12',s.level/12],['rate/5',s.rate/5],['rain/110',s.rain/110],
['block/100',s.blockage/100],['drain/2.5',s.drainFlow/2.5],
['(h/12)²',Math.pow(s.level/12,2)],['headroom',(10-s.level)/10],
['eta/60',eta/60],['log eta',Math.log(1+eta)/Math.log(61)],
['inflow/3.5',inflow/3.5],['net/3.5',net/3.5],['√(h/10)',Math.sqrt(Math.max(0,s.level/10))]];
}
let nnCtx=null;
function drawNN(s){
let c=$('nn');if(!nnCtx)nnCtx=c.getContext('2d');
let x=nnCtx,W=c.width,H=c.height;
x.clearRect(0,0,W,H);phase+=0.35;
let f=features(s);
let layers=[{n:12,x:96},{n:8,x:225},{n:8,x:345},{n:3,x:452}];
let pos=layers.map(L=>{let a=[];for(let i=0;i<L.n;i++)
a.push([L.x,26+i*(H-58)/(L.n-1||1)]);return a;});
// connections (faint, pulsing)
for(let l=0;l<3;l++)for(let a of pos[l])for(let b of pos[l+1]){
x.strokeStyle='rgba(56,189,248,'+(0.05+0.04*Math.sin(phase+a[1]*0.05+b[1]*0.03))+')';
x.beginPath();x.moveTo(a[0],a[1]);x.lineTo(b[0],b[1]);x.stroke();}
// input nodes + labels
x.font='9.5px monospace';
pos[0].forEach((p,i)=>{let v=Math.max(0,Math.min(1,Math.abs(f[i][1])));
x.beginPath();x.arc(p[0],p[1],5,0,7);
x.fillStyle='rgba(56,189,248,'+(0.25+0.75*v)+')';x.fill();
x.fillStyle='#9fb8c6';x.textAlign='right';
x.fillText(f[i][0]+' '+f[i][1].toFixed(2),p[0]-9,p[1]+3);});
// hidden nodes
[1,2].forEach(l=>pos[l].forEach((p,i)=>{
x.beginPath();x.arc(p[0],p[1],6,0,7);
x.fillStyle='rgba(167,139,250,'+(0.35+0.4*Math.abs(Math.sin(phase*0.7+i*1.3+l)))+')';x.fill();}));
// output nodes glow by probability
let cols=['#4ade80','#fbbf24','#ff5a5a'],names=['SAFE','WATCH','DANGER'];
pos[3].forEach((p,i)=>{let pr=s.mlProb[i];
// cheap glow: layered alpha circles instead of shadowBlur
for(let g=3;g>=1;g--){x.beginPath();
x.arc(p[0],p[1],(9+7*pr)+g*7*pr,0,7);x.fillStyle=cols[i];
x.globalAlpha=0.05*pr;x.fill();}
x.beginPath();x.arc(p[0],p[1],9+7*pr,0,7);x.fillStyle=cols[i];
x.globalAlpha=0.25+0.75*pr;x.fill();x.globalAlpha=1;
x.fillStyle=cols[i];x.textAlign='left';x.font='bold 10px monospace';
x.fillText(names[i]+' '+(pr*100).toFixed(1)+'%',p[0]+16,p[1]+3);x.font='9.5px monospace';});
// layer captions
x.fillStyle='#7e97a6';x.textAlign='center';
x.fillText('INPUT ×12',96,H-6);x.fillText('HIDDEN ×32',225,H-6);
x.fillText('HIDDEN ×32',345,H-6);x.fillText('SOFTMAX ×3',452,H-6);
}

// ---- smooth display state: lerp toward /status targets every frame ----
let T=null,D=null,txtCache={};
function setTxt(id,v){if(txtCache[id]!==v){txtCache[id]=v;$(id).textContent=v;}}
let refreshBusy=false;
async function refresh(){if(refreshBusy)return;refreshBusy=true;try{let r=await fetch('/status');let s=await r.json();
latestStatus=s;lastPollAt=performance.now();syncSimControls(s);
samples++;setTxt('samples',''+samples);
document.body.dataset.state=s.status;
setTxt('status',s.status);
setTxt('modeLabel','Mode: '+(s.mode=='ultrasonic'||s.mode=='electrode'?
'ULTRASONIC HC-SR04 (real) · Trig D25 Echo D26 divider · distance '+
(s.ultrasonicOk?s.ultrasonicCm.toFixed(1)+' cm':'—')+
(s.ultrasonicOk?'':' · ⚠ ultrasonic not detected — check VCC 5V, GND, Trig D25, Echo D26 via 1k/2k divider')
:'SIMULATION')+(s.mode=='simulation'?' · demo speed ×'+s.speed:''));
setTxt('luDist',s.ultrasonicOk?s.ultrasonicCm.toFixed(2)+' cm':'no echo');
setTxt('luLevel',s.mode=='ultrasonic'?s.level.toFixed(2)+' cm':Math.max(0,Math.min(12,15-s.ultrasonicCm)).toFixed(2)+' cm (preview)');
setTxt('luOk',s.ultrasonicOk?'ECHO OK ✓':'NO ECHO ⚠');
setTxt('luAge','last echo '+(s.lastUltraOkAgeMs>=0?s.lastUltraOkAgeMs+' ms ago':'—')+' · next ping in '+(s.nextUltraInMs||0)+' ms · 20 sensor readings/sec (HC-SR04 max) · 60 FPS live display');
setTxt('luStatus',s.status);
setTxt('luMode',s.mode=='ultrasonic'?(s.autoUltrasonic?'ULTRASONIC (real, auto-live)':'ULTRASONIC (real)'):'SIMULATION'+(s.manualModeOverride?' (manual)':''));
setTxt('luMl',['SAFE','WATCH','DANGER'][s.mlClass]+' '+(s.mlConfidence*100).toFixed(1)+'%');
setTxt('luMlSub',s.mlMinutes.toFixed(1)+' min to critical');
setTxt('luBarrier',s.barrier);
setTxt('luCloud',!s.cloud?'cloud OFF':(!s.wifi?'Wi-Fi connecting':(s.uploadCode==201?'LOGGING ✓':'HTTP '+s.uploadCode)));
for(let i=0;i<5;i++){let cn='dot'+(s.electrodes[i]?' wet':'');
if($('e'+i).className!==cn)$('e'+i).className=cn;}
setTxt('barrier',s.barrier+(s.override!='auto'?' ('+s.override+')':''));
setTxt('dangerSec',s.dangerSec+' s');
setTxt('quality',s.fault?'FAULT':'VALID');
$('quality').style.color=s.fault?'var(--fault)':'var(--safe)';
setTxt('qualitySub',(s.mode=='ultrasonic'||s.mode=='electrode')?
(s.ultrasonicOk?'HC-SR04 echo OK · '+s.ultrasonicCm.toFixed(1)+' cm to water'
:'⚠ ultrasonic not detected — check Trig D25 / Echo D26 divider / 5V')
:'simulated level source');
setTxt('cloud',!s.cloud?'OFF (no config)':
(!s.wifi?'Wi-Fi connecting':(s.uploadCode==201?'LOGGING ✓':'HTTP '+s.uploadCode)));
if(s.uptimeSec!==undefined){let u=s.uptimeSec;
setTxt('uptime',Math.floor(u/3600)+'h '+Math.floor(u%3600/60)+'m '+(u%60)+'s');
setTxt('heap','free heap '+(s.freeHeap/1024).toFixed(0)+' KB');}
setTxt('ml',['SAFE','WATCH','DANGER'][s.mlClass]);
setTxt('mlInfo','Model card: '+s.mlModel+' · trained on '+
s.mlSamples.toLocaleString()+' synthetic scale-model samples (simulation data, '+
'not field data) · held-out synthetic accuracy '+(s.mlAccuracy*100).toFixed(2)+
'% · synthetic-data accuracy only, not a real-world claim');
setTxt('mlFeat','Live input features: level '+s.level.toFixed(2)+
' cm · rate '+s.rate.toFixed(2)+' cm/min · rain '+s.rain+' mm/hr · blockage '+
s.blockage+'% · drain '+s.drainFlow.toFixed(2)+' L/min → 12 engineered features (left of network)');
if(!synced){$('rainSlider').value=s.rain;$('rainVal').textContent=s.rain;
$('blockSlider').value=s.blockage;$('blockVal').textContent=s.blockage;synced=true;
paintAllSliders();}
T={level:s.level,dist:s.ultrasonicCm,rate:s.rate,risk:s.risk,peak:s.peak,mlMinutes:s.mlMinutes,
conf:s.mlConfidence,prob:[s.mlProb[0],s.mlProb[1],s.mlProb[2]],
inflow:s.inflow,drain:s.drainFlow};
if(!D||REDUCED)D=JSON.parse(JSON.stringify(T));
if(s.status!=lastStatus){if(lastStatus)logEvent('Status '+lastStatus+' → '+
s.status+' at '+s.level.toFixed(2)+' cm · ML conf '+(s.mlConfidence*100).toFixed(0)+'%');
lastStatus=s.status;}
}catch(e){}finally{refreshBusy=false;}}
let dashRaf=0,dashLastT=0,frameNo=0;
function dashFrame(now){dashRaf=0;if(simVisible||!latestStatus){
if(!simVisible)dashRaf=requestAnimationFrame(dashFrame);return;}
let dt=Math.min(.05,(now-dashLastT)/1000||.016);dashLastT=now;frameNo++;
let s=latestStatus,k=REDUCED?1:1-Math.exp(-dt*25); // tau ~40 ms, no perceptible lag
if(T&&D){for(let f of['level','dist','rate','risk','peak','mlMinutes','conf','inflow','drain'])
D[f]+=(T[f]-D[f])*k;
for(let i=0;i<3;i++)D.prob[i]+=(T.prob[i]-D.prob[i])*k;}
let d=D||{level:s.level,dist:s.ultrasonicCm,rate:s.rate,risk:s.risk,peak:s.peak,
mlMinutes:s.mlMinutes,conf:s.mlConfidence,prob:s.mlProb,
inflow:s.inflow,drain:s.drainFlow};
setTxt('level',s.fault?'Ultrasonic fault — no echo, check wiring':
'Level '+d.level.toFixed(2)+' cm'+((s.mode=='ultrasonic'||s.mode=='electrode')?
' (HC-SR04, '+(s.ultrasonicOk?s.ultrasonicCm.toFixed(1)+' cm to water':'no echo')+')'
:' (simulated)'));
if(s.ultrasonicOk&&d.dist>=0){setTxt('luDist',d.dist.toFixed(2)+' cm');setTxt('luLevel',(s.mode=='ultrasonic'?d.level:Math.max(0,Math.min(12,15-d.dist))).toFixed(2)+' cm'+(s.mode=='ultrasonic'?'':' (preview)'));}
if(s.nextUltraInMs!==undefined)setTxt('luAge','last echo '+(s.lastUltraOkAgeMs>=0?Math.round(s.lastUltraOkAgeMs+now-lastPollAt)+' ms ago':'—')+' · next ping in '+Math.max(0,Math.round(s.nextUltraInMs-(now-lastPollAt)))+' ms · 20 sensor readings/sec (HC-SR04 max) · '+Math.round(dashFps)+' FPS live display');
setTxt('risk',''+Math.round(d.risk));
setTxt('rate',(d.rate>=0?'+':'')+d.rate.toFixed(2)+' cm/min');
setTxt('rateMm',(d.rate*10>=0?'+':'')+(d.rate*10).toFixed(1)+' mm/min');
let ds={level:d.level,rate:d.rate};
setTxt('tWatch',fmtEta(etaTo(ds,5)));
setTxt('tDanger',fmtEta(etaTo(ds,8.5)));
setTxt('eta',fmtEta(d.mlMinutes));
setTxt('peak',d.peak.toFixed(1)+' cm');
// physics from interpolated level/flows
let h=d.level/100,vol=0.6*d.level,mass=vol,press=1000*9.81*h;
setTxt('vol',vol.toFixed(2)+' L');
setTxt('mass',mass.toFixed(2)+' kg');
setTxt('press',press.toFixed(0)+' Pa · '+(press/1000).toFixed(2)+' kPa');
let netMl=(d.inflow-d.drain)*1000/60;
setTxt('netflow',(netMl>=0?'+':'')+netMl.toFixed(1)+' mL/s');
setTxt('flows',d.inflow.toFixed(2)+' / '+d.drain.toFixed(2)+' L/min');
setTxt('torr',Math.sqrt(2*9.81*Math.max(0,h)).toFixed(2)+' m/s');
setTxt('pe',(0.5*mass*9.81*h).toFixed(3)+' J');
setTxt('freeboard',(10-d.level).toFixed(2)+' cm');
setTxt('headroom',Math.max(0,0.6*(10-d.level)).toFixed(2)+' L');
// ML bars from interpolated probabilities
let ids=['pSafe','pWatch','pDanger'];
for(let i=0;i<3;i++){let pct=d.prob[i]*100;
$(ids[i]).style.width=pct.toFixed(1)+'%';
setTxt(ids[i]+'Pct',pct.toFixed(1)+'%');}
setTxt('mlConf',(d.conf*100).toFixed(1)+'%');
setTxt('entropy',entropy(d.prob).toFixed(3)+' bits');
let sorted=[...d.prob].sort((a,b)=>b-a);
setTxt('margin',((sorted[0]-sorted[1])*100).toFixed(1)+' pts');
setTxt('mlEta2',fmtEta(d.mlMinutes));
// canvases: chart every frame (cached bg), neural every 3rd frame (~20fps)
let vs=Object.assign({},s,{level:d.level,rate:d.rate,mlProb:d.prob});
if(dt>0)dashFps+=(Math.min(120,1/dt)-dashFps)*0.08;
if(chartFpsEl&&now-dashFpsAt>500){dashFpsAt=now;
chartFpsEl.textContent=Math.round(dashFps)+' FPS';}
drawChart(vs,now);
if(frameNo%3==0)drawNN(vs);
dashRaf=requestAnimationFrame(dashFrame);}

// ===== Virtual Simulator tab (60 FPS, synced to ESP32 /status) =====
let simVisible=false,simRaf=0,simLastT=0,fpsSmooth=60,fpsShownAt=0;
let dispLevel=3,barrierFrac=0,carX=700,carV=0,simT=0,lightning=0,nextBolt=4;
const rainDrops=[],bubbles=[],spray=[];
for(let i=0;i<70;i++)spray.push({x:0,y:0,vx:0,vy:0,life:0});
for(let i=0;i<260;i++)rainDrops.push({x:Math.random()*1400,y:Math.random()*620,
v:520+Math.random()*380,l:12+Math.random()*16});
for(let i=0;i<42;i++)bubbles.push({x:Math.random(),y:Math.random(),
r:1.5+Math.random()*3.5,v:.03+Math.random()*.09,w:Math.random()*7});
function sizeSimCanvas(){let c=$('simCanvas');
let dpr=Math.min(1.5,window.devicePixelRatio||1);
let w=Math.round((c.clientWidth||1400)*dpr);
w=Math.max(700,Math.min(2100,w));
if(c.width!==w){c.width=w;c.height=Math.round(w*620/1400);}}
function showTab(t){simVisible=(t=='sim');
let dash=$('dashSection'),sim=$('simSection');
dash.style.display=simVisible?'none':'grid';
sim.style.display=simVisible?'block':'none';
let shown=simVisible?sim:dash;
shown.classList.remove('tabfade');void shown.offsetWidth;
shown.classList.add('tabfade');
$('tabDash').className='tabbtn'+(simVisible?'':' active');
$('tabSim').className='tabbtn'+(simVisible?' active':'');
if(simVisible){sizeSimCanvas();
if(dashRaf){cancelAnimationFrame(dashRaf);dashRaf=0;}
if(!simRaf){simLastT=performance.now();simRaf=requestAnimationFrame(simFrame);}}
else{if(simRaf){cancelAnimationFrame(simRaf);simRaf=0;}
if(!dashRaf){dashLastT=performance.now();dashRaf=requestAnimationFrame(dashFrame);}}}
function simSlider(kind,v){v=+v;
if(kind=='rain'){$('simRainVal').textContent=v;$('rainSlider').value=v;
$('rainVal').textContent=v;send('/rain?v='+v);}
else if(kind=='flow'){$('simFlowVal').textContent=v.toFixed(2);
$('flowSlider').value=v;$('flowVal').textContent=v.toFixed(2);send('/flow?v='+v);}
else{$('simBlockVal').textContent=v;$('blockSlider').value=v;
$('blockVal').textContent=v;send('/blockage?v='+v);}paintAllSliders();}
function syncSimControls(s){
let ae=document.activeElement;
if(ae!=$('simRain')){$('simRain').value=s.rain;$('simRainVal').textContent=s.rain;}
if(ae!=$('rainSlider')){$('rainSlider').value=s.rain;$('rainVal').textContent=s.rain;}
if(ae!=$('simBlock')){$('simBlock').value=s.blockage;$('simBlockVal').textContent=s.blockage;}
if(ae!=$('blockSlider')){$('blockSlider').value=s.blockage;$('blockVal').textContent=s.blockage;}
let fl=(s.flowSlider!==undefined?s.flowSlider:s.drainFlow);
if(ae!=$('simFlow')){$('simFlow').value=fl;$('simFlowVal').textContent=fl.toFixed(2);}
if(ae!=$('flowSlider')){$('flowSlider').value=fl;$('flowVal').textContent=fl.toFixed(2);}
document.querySelectorAll('.autoBtn').forEach(b=>
b.className='modebtn autoBtn'+(s.sensorAuto?' activeMode':''));
document.querySelectorAll('.manualBtn').forEach(b=>
b.className='modebtn manualBtn'+(s.sensorAuto?'':' activeMode'));
let note=s.sensorAuto?
'AUTO — virtual sensors generated on ESP32, ML reads them live (simulated, not physical sensors) · drag a slider to take control':
'MANUAL — you set the virtual sensor readings';
$('sensorModeLabel').textContent=note;$('simSensorModeLabel').textContent=note;
['rainSlider','flowSlider','blockSlider','simRain','simFlow','simBlock']
.forEach(id=>$(id).style.opacity=s.sensorAuto?'0.65':'1');
paintAllSliders();
// pump + OLED sync
if(s.pumpMode!==undefined){
document.querySelectorAll('.pumpBtn').forEach(b=>
b.className='modebtn pumpBtn'+(b.dataset.m==s.pumpMode?' activeMode':''));
let ptxt='Pump '+s.pumpMode.toUpperCase()+' · '+s.pumpSpeed+'%'+
(s.pumpCutoff?' · ⚠ SAFETY CUTOFF (level/fault)':'');
$('pumpStatus').textContent=ptxt;$('simPumpStatus').textContent=ptxt;
if(ae!=$('pumpSpeed')&&ae!=$('simPumpSpeed')){
$('pumpSpeed').value=s.pumpManualSpeed;$('simPumpSpeed').value=s.pumpManualSpeed;
$('pumpSpeedVal').textContent=s.pumpManualSpeed;
$('simPumpSpeedVal').textContent=s.pumpManualSpeed;}
let otxt=s.oledPresent?('OLED: detected '+s.oledAddr+' ✓'):
'OLED: not detected — check SDA21/SCL22 wiring';
$('oledStatus').textContent=otxt;$('simOledStatus').textContent=otxt;
if(s.servoDeg!==undefined){let stxt='Servo '+s.servoDeg.toFixed(0)+'° → target '+
s.servoTarget.toFixed(0)+'° (open '+s.servoOpen.toFixed(0)+'° / closed '+
s.servoClosed.toFixed(0)+'°)';
$('servoStatus').textContent=stxt;$('simServoStatus').textContent=stxt;}}}
function rr(x,a,b,w,h,r){x.beginPath();x.moveTo(a+r,b);x.arcTo(a+w,b,a+w,b+h,r);
x.arcTo(a+w,b+h,a,b+h,r);x.arcTo(a,b+h,a,b,r);x.arcTo(a,b,a+w,b,r);x.closePath();}
function simFrame(now){simRaf=0;if(!simVisible)return;
let dt=Math.min(.05,(now-simLastT)/1000||.016);simLastT=now;simT+=dt;
if(dt>0)fpsSmooth+=(1/dt-fpsSmooth)*.06;
if(now-fpsShownAt>250){fpsShownAt=now;$('fps').textContent=fpsSmooth.toFixed(0)+' FPS';
let age=lastPollAt?((now-lastPollAt)/1000).toFixed(1):'—';
$('syncInfo').textContent='● SYNCED WITH ESP32 · last /status '+age+' s ago'+
(latestStatus?' · level '+latestStatus.level.toFixed(2)+' cm · '+latestStatus.status:'');}
drawSim(dt);
simRaf=requestAnimationFrame(simFrame);}
function drawSim(dt){
let c=$('simCanvas'),x=c.getContext('2d'),W=1400,H=620;
x.setTransform(c.width/1400,0,0,c.width/1400,0,0);
let s=latestStatus||{level:3,status:'SAFE',rate:0,rain:10,blockage:20,inflow:.3,
drainFlow:.3,barrier:'OPEN',mlClass:0,mlProb:[1,0,0],mlMinutes:60,risk:5,
mode:'simulation',electrodes:[1,0,0,0,0],cloud:false,uploadCode:0,sensorAuto:false};
let k=1-Math.exp(-dt*18);dispLevel+=(s.level-dispLevel)*k; // real-time sim level
barrierFrac+=(((s.barrier=='CLOSED')?1:0)-barrierFrac)*(1-Math.exp(-dt*2.2));
let rainN=Math.round(Math.min(260,s.rain/110*260));
// sky darkens with rain + lightning
let dark=Math.min(1,s.rain/110);
let g=x.createLinearGradient(0,0,0,H);
g.addColorStop(0,'rgb('+(10-5*dark)+','+(22-9*dark)+','+(38-14*dark)+')');
g.addColorStop(1,'#0a141d');x.fillStyle=g;x.fillRect(0,0,W,H);
if(s.rain>70){nextBolt-=dt;if(nextBolt<=0){lightning=.14;nextBolt=2.5+Math.random()*4;}}
if(lightning>0){lightning-=dt;x.fillStyle='rgba(220,235,255,'+(lightning*2.2)+')';
x.fillRect(0,0,W,H);
x.strokeStyle='rgba(255,255,200,.9)';x.lineWidth=3;x.beginPath();
let bx=1050+Math.sin(simT*13)*160;x.moveTo(bx,70);x.lineTo(bx-28,150);
x.lineTo(bx+8,150);x.lineTo(bx-38,245);x.stroke();x.lineWidth=1;}
// clouds
for(let i=0;i<7;i++){let cx=((i*230+simT*(6+dark*22))%1600)-100,cy=42+(i%3)*26;
x.fillStyle='rgba('+(70-38*dark)+','+(88-40*dark)+','+(105-42*dark)+',.85)';
for(let j=0;j<5;j++){x.beginPath();
x.ellipse(cx+j*44-80,cy+Math.sin(j*2.1+i)*7,58,24,0,0,7);x.fill();}}
// ground
x.fillStyle='#10202b';x.fillRect(0,512,W,108);
x.fillStyle='#17303f';x.fillRect(0,512,W,4);
// ---- tank ----
let tx=110,ty=172,tw=380,th=340,bot=ty+th,pxCm=th/12;
let lvlY=bot-Math.max(0,Math.min(12,dispLevel))*pxCm;
let wcol=s.status=='DANGER'?'rgba(239,68,68,':(s.status=='WATCH'?'rgba(245,158,11,':'rgba(14,165,233,');
// inlet pipe + falling stream
x.fillStyle='#33566b';x.fillRect(tx+tw-58,96,26,86);
x.fillStyle='#7dd3fc';x.font='12px monospace';x.textAlign='center';
x.fillText('INLET '+s.inflow.toFixed(2)+' L/min',tx+tw-45,88);
if(s.inflow>.02){x.fillStyle='rgba(125,211,252,.75)';
let sw=3+s.inflow*7;x.fillRect(tx+tw-45-sw/2,182,sw,Math.max(0,lvlY-182));
for(let i=0;i<14;i++){let fy=182+((simT*(260+s.inflow*260)+i*37)%Math.max(20,lvlY-182));
x.fillRect(tx+tw-47+(i%3)*3,fy,2,9);}}
// water body with layered waves
for(let layer=0;layer<3;layer++){x.beginPath();x.moveTo(tx,bot);
for(let px=0;px<=tw;px+=8){let wy=lvlY+layer*5+
Math.sin(px*.045+simT*(2.4+layer)+layer*2)*(2.2-layer*.5)+
Math.sin(px*.013-simT*1.6)*1.6;x.lineTo(tx+px,wy);}
x.lineTo(tx+tw,bot);x.closePath();
x.fillStyle=wcol+(.30+layer*.17)+')';x.fill();}
// foam + bubbles
x.fillStyle='rgba(240,249,255,.8)';
for(let i=0;i<26;i++){let fx=tx+((i*53+simT*22)%tw);
x.beginPath();x.ellipse(fx,lvlY+Math.sin(fx*.045+simT*2.4)*2.2,5+(i%4)*2,2,0,0,7);x.fill();}
bubbles.forEach(b=>{b.y-=b.v*dt;if(b.y<0){b.y=1;b.x=Math.random();}
let by=lvlY+8+b.y*Math.max(4,bot-lvlY-14);if(by<bot-3){
x.beginPath();x.arc(tx+12+b.x*(tw-24)+Math.sin(simT*3+b.w)*3,by,b.r,0,7);
x.strokeStyle='rgba(224,242,254,.55)';x.stroke();}});
// tank glass + ruler
x.strokeStyle='rgba(186,230,253,.85)';x.lineWidth=3;
x.strokeRect(tx,ty,tw,th);x.lineWidth=1;
x.font='11px monospace';x.textAlign='right';
for(let cm=0;cm<=12;cm++){let y=bot-cm*pxCm;
x.strokeStyle=cm==10?'#f472b6':'#33566b';x.beginPath();
x.moveTo(tx-(cm%2?8:14),y);x.lineTo(tx,y);x.stroke();
x.fillStyle=cm==10?'#f472b6':'#8fa6b3';x.fillText(cm,tx-18,y+3);}
x.textAlign='center';x.fillStyle='#bae6fd';x.font='bold 14px monospace';
x.fillText('TANK 30×20 cm · '+dispLevel.toFixed(2)+' cm',tx+tw/2,bot+26);
// level marks 2..10 cm derived from ultrasonic level + HC-SR04 sensor
for(let i=0;i<5;i++){let cm=2+i*2,y=bot-cm*pxCm;
let wet=s.electrodes?s.electrodes[i]:(dispLevel>=cm);
x.fillStyle=wet?'#38bdf8':'#475569';
rr(x,tx+tw-34,y-5,30,10,4);x.fill();
if(wet){x.shadowColor='#38bdf8';x.shadowBlur=14;x.fill();x.shadowBlur=0;}
x.fillStyle=wet?'#e0f2fe':'#7e97a6';x.textAlign='left';x.font='11px monospace';
x.fillText(cm+'cm mark',tx+tw+8,y+3);}
// HC-SR04 above tank (face 15cm above bottom = 3cm above 12cm ruler top)
let usY=bot-15*pxCm,usX=tx+tw/2;
x.fillStyle='#1e3a4c';rr(x,usX-52,usY-26,104,26,6);x.fill();
x.strokeStyle='#38bdf8';x.strokeRect(usX-52,usY-26,104,26);
[-26,26].forEach(o=>{x.beginPath();x.arc(usX+o,usY-13,10,0,7);
x.fillStyle='#0ea5e9';x.fill();x.fillStyle='#082f49';
x.beginPath();x.arc(usX+o,usY-13,5,0,7);x.fill();});
x.fillStyle='#bae6fd';x.font='bold 11px monospace';x.textAlign='center';
x.fillText('HC-SR04 Trig D25 Echo D26',usX,usY-34);
x.strokeStyle=s.ultrasonicOk?'rgba(56,189,248,.75)':'rgba(248,113,113,.6)';
x.setLineDash([5,5]);x.beginPath();x.moveTo(usX,usY);x.lineTo(usX-34,lvlY);
x.moveTo(usX,usY);x.lineTo(usX+34,lvlY);x.stroke();x.setLineDash([]);
x.fillStyle=s.ultrasonicOk?'#7dd3fc':'#f87171';x.font='11px monospace';
x.fillText(s.ultrasonicOk?('echo '+s.ultrasonicCm.toFixed(1)+' cm'):'no echo',usX+86,(usY+lvlY)/2);
// drain pipe, flow dashes, blockage debris, bucket
x.fillStyle='#33566b';x.fillRect(tx+tw,bot-26,74,20);
let drainSpd=s.drainFlow*160;
x.fillStyle='rgba(125,211,252,.9)';
for(let i=0;i<6;i++){let dx=tx+tw+((simT*drainSpd+i*15)%70);
if(s.drainFlow>.02)x.fillRect(dx,bot-20,8,7);}
if(s.blockage>4){x.fillStyle='#a16207';
let n=Math.round(s.blockage/14);
for(let i=0;i<n;i++){x.beginPath();
x.arc(tx+tw+8+(i*11)%58,bot-16+(i%3)*4,5+(i%3)*2,0,7);x.fill();}}
x.fillStyle='#7dd3fc';x.textAlign='left';x.font='12px monospace';
x.fillText('DRAIN '+s.drainFlow.toFixed(2)+' L/min · blocked '+s.blockage+'%',tx+tw+2,bot+26);
x.strokeStyle='#64748b';x.lineWidth=3;
x.beginPath();x.moveTo(tx+tw+52,bot+34);x.lineTo(tx+tw+62,bot+78);
x.lineTo(tx+tw+118,bot+78);x.lineTo(tx+tw+128,bot+34);x.stroke();x.lineWidth=1;
if(s.drainFlow>.02){x.fillStyle='rgba(125,211,252,.8)';
x.fillRect(tx+tw+86,bot-6,5,42);}
x.fillStyle='rgba(14,165,233,.5)';x.fillRect(tx+tw+64,bot+58,52,18);
// ---- ESP32 board ----
let ex=560,ey=196;x.fillStyle='#14532d';rr(x,ex,ey,118,176,10);x.fill();
x.strokeStyle='#22c55e';x.strokeRect(ex,ey,118,176);
x.fillStyle='#0f172a';rr(x,ex+24,ey+18,70,52,5);x.fill();
x.fillStyle='#e2e8f0';x.textAlign='center';x.font='bold 12px monospace';
x.fillText('ESP32',ex+59,ey+42);x.font='10px monospace';
x.fillText('WROOM-32',ex+59,ey+58);
let redOn=!!s.redLed,grnOn=!!s.greenLed; // exact ESP32 LED state, phase-synced
[['D19 RED',redOn,'#ef4444',ey+104],['D18 GRN',grnOn,'#22c55e',ey+140]].forEach(L=>{
x.beginPath();x.arc(ex+30,L[3],11,0,7);
x.fillStyle=L[1]?L[2]:'#1e293b';
if(L[1]){x.shadowColor=L[2];x.shadowBlur=22;}x.fill();x.shadowBlur=0;
x.fillStyle='#cbd5e1';x.textAlign='left';x.font='11px monospace';
x.fillText(L[0],ex+48,L[3]+4);});
x.fillStyle='#bae6fd';x.textAlign='center';x.font='bold 12px monospace';
x.fillText('ML '+['SAFE','WATCH','DANGER'][s.mlClass]+' '+
(s.mlProb[s.mlClass]*100).toFixed(0)+'%',ex+59,ey+198);
x.fillStyle='#8fa6b3';x.font='11px monospace';
x.fillText('risk '+s.risk+'/100 · '+s.mlMinutes.toFixed(0)+' min',ex+59,ey+216);
// ---- road, barrier, car ----
let roadY=512;x.fillStyle='#1f2937';x.fillRect(700,roadY-34,700,66);
x.fillStyle='#facc15';
for(let i=0;i<9;i++)x.fillRect(716+i*78,roadY-2,42,5);
x.fillStyle='#8fa6b3';x.textAlign='left';x.font='12px monospace';
x.fillText('UNDERPASS ROAD',716,roadY-48);
// barrier post + arm (angle from barrierFrac)
let pivX=1010,pivY=roadY-34;
x.fillStyle='#e2e8f0';rr(x,pivX-13,pivY-64,26,64,5);x.fill();
x.fillStyle='#b91c1c';x.fillRect(pivX-13,pivY-64,26,12);
let ang=-1.32*(1-barrierFrac);           // 0=closed horizontal, -75deg=open
x.save();x.translate(pivX,pivY-56);x.rotate(ang);
for(let i=0;i<7;i++){x.fillStyle=i%2?'#f8fafc':'#dc2626';
x.fillRect(i*44,-7,44,14);}
x.restore();
x.beginPath();x.arc(pivX,pivY-56,10,0,7);x.fillStyle='#334155';x.fill();
// amber beacon when closed/moving
let beacon=(barrierFrac>.05)&&(simT%.8<.4);
x.beginPath();x.arc(pivX,pivY-78,9,0,7);
x.fillStyle=beacon?'#f59e0b':'#451a03';
if(beacon){x.shadowColor='#f59e0b';x.shadowBlur=26;}x.fill();x.shadowBlur=0;
x.fillStyle=s.barrier=='CLOSED'?'#ff5a5a':'#4ade80';
x.font='bold 15px monospace';x.textAlign='center';
x.fillText('BARRIER '+s.barrier,pivX+120,pivY-104);
// car: approaches, brakes at closed barrier, drives through when open
let stopX=pivX-210,blocked=barrierFrac>.35;
let targetV=blocked?(carX<stopX?Math.max(0,(stopX-carX)*1.4):0):230;
if(carX>stopX+60)targetV=230;            // already past: keep going
carV+=(Math.min(230,targetV)-carV)*(1-Math.exp(-dt*2.4));
carX+=carV*dt;if(carX>1430){carX=690;carV=0;}
let braking=blocked&&carX<stopX+10&&carV<60;
let cy=roadY-34,wheelRot=carX/17;
x.fillStyle='#2563eb';rr(x,carX,cy-44,150,36,12);x.fill();
x.fillStyle='#1d4ed8';rr(x,carX+34,cy-70,78,32,12);x.fill();
x.fillStyle='#bae6fd';rr(x,carX+42,cy-65,28,22,5);x.fill();
rr(x,carX+76,cy-65,28,22,5);x.fill();
x.fillStyle='#fef08a';x.beginPath();x.arc(carX+146,cy-28,6,0,7);x.fill();
x.beginPath();x.arc(carX+4,cy-28,6,0,7);
x.fillStyle=braking?'#ef4444':'#7f1d1d';
if(braking){x.shadowColor='#ef4444';x.shadowBlur=20;}x.fill();x.shadowBlur=0;
[32,116].forEach(off=>{x.beginPath();x.arc(carX+off,cy-6,17,0,7);
x.fillStyle='#0f172a';x.fill();x.strokeStyle='#94a3b8';x.lineWidth=3;
for(let sp=0;sp<3;sp++){let a=wheelRot+sp*2.09;x.beginPath();
x.moveTo(carX+off,cy-6);
x.lineTo(carX+off+Math.cos(a)*14,cy-6+Math.sin(a)*14);x.stroke();}
x.lineWidth=1;});
// rain particles (density+speed from ESP32 rain)
x.strokeStyle='rgba(147,197,253,.55)';x.lineWidth=1.6;x.beginPath();
for(let i=0;i<rainN;i++){let d=rainDrops[i];
d.y+=d.v*(0.55+dark)*dt;d.x-=90*dt;
if(d.y>512){d.y=-20;d.x=Math.random()*1500;}
x.moveTo(d.x,d.y);x.lineTo(d.x-4,d.y+d.l);}
x.stroke();x.lineWidth=1;

// Hyper-realistic layer (ported look: overpass, volumetric light, signal tower,
// OLED cutaway, level-mark pulses, splashes, spray, wet reflections)
function drawHyper(x,s,dt,tx,ty,tw,th,bot,lvlY,ex,ey,pivX,pivY,roadY){
let t=simT,dark=Math.min(1,s.rain/110);
// concrete overpass across road side
let og=x.createLinearGradient(0,86,0,150);og.addColorStop(0,'#334155');og.addColorStop(.7,'#1e293b');og.addColorStop(1,'#0f172a');
x.fillStyle=og;x.fillRect(690,92,710,54);
x.fillStyle='rgba(148,163,184,.25)';for(let i=0;i<18;i++)x.fillRect(700+i*39,98,2,42);
x.fillStyle='#facc15';for(let i=0;i<12;i++){x.save();x.translate(700+i*60,146);x.transform(1,0,-.6,1,0,0);x.fillRect(0,0,28,8);x.restore();}
[730,1340].forEach(px=>{let pg=x.createLinearGradient(px,0,px+44,0);pg.addColorStop(0,'#1e293b');pg.addColorStop(.5,'#475569');pg.addColorStop(1,'#111827');x.fillStyle=pg;x.fillRect(px,146,44,366);x.fillStyle='rgba(0,0,0,.35)';x.fillRect(px,146,7,366);});
x.fillStyle='#cbd5e1';x.font='bold 13px monospace';x.textAlign='center';
x.fillText('CONCRETE OVERPASS · UNDERPASS',1045,124);
// wet-road reflection sheen + lane glow
let rg=x.createLinearGradient(0,roadY-34,0,roadY+34);rg.addColorStop(0,'rgba(125,211,252,.16)');rg.addColorStop(.5,'rgba(125,211,252,.03)');rg.addColorStop(1,'rgba(0,0,0,.25)');
x.fillStyle=rg;x.fillRect(700,roadY-34,700,68);
x.fillStyle='rgba(186,230,253,.20)';for(let i=0;i<26;i++){let rx=710+((i*97+t*30)%680);x.fillRect(rx,roadY+12+(i%4)*5,18+(i%5)*7,2);}
// water specular + caustics
x.strokeStyle='rgba(224,242,254,.85)';x.lineWidth=2;x.beginPath();
for(let px=0;px<=tw;px+=8){let wy=lvlY+Math.sin(px*.045+t*2.4)*2.2+Math.sin(px*.013-t*1.6)*1.6;px?x.lineTo(tx+px,wy):x.moveTo(tx+px,wy);}x.stroke();x.lineWidth=1;
x.strokeStyle='rgba(125,211,252,.28)';for(let i=0;i<12;i++){let cx=tx+24+((i*67+t*18)%(tw-48)),cy=lvlY+26+(i*29)%Math.max(20,bot-lvlY-40);
if(cy<bot-8){x.beginPath();x.ellipse(cx,cy,16+(i%4)*6,4,0,0,7);x.stroke();}}
// pulse rings from reached level marks (derived from ultrasonic level)
for(let i=0;i<5;i++){let cm=2+i*2,y=bot-cm*(th/12),wet=s.electrodes?s.electrodes[i]:(dispLevel>=cm);
if(wet){let ph=(t*.7+i*.18)%1;x.strokeStyle='rgba(56,189,248,'+(.55*(1-ph))+')';x.lineWidth=2;
x.beginPath();x.arc(tx+tw-19,y,8+ph*30,0,7);x.stroke();x.lineWidth=1;}}
x.fillStyle='#7dd3fc';x.font='11px monospace';x.textAlign='left';
x.fillText('HC-SR04 TRIG D25 · ECHO D26 DIVIDER · FACE 15CM',tx,ty-12);
// traffic signal tower beside barrier
let sx=pivX+178,sy=roadY-34;x.fillStyle='#111827';rr(x,sx,sy-150,42,118,9);x.fill();
x.strokeStyle='#475569';x.strokeRect(sx,sy-150,42,118);x.fillStyle='#334155';x.fillRect(sx+17,sy-32,8,32);
let sig=[['#ef4444',s.barrier=='CLOSED'||s.status=='DANGER'],['#f59e0b',s.status=='WATCH'],['#22c55e',s.status=='SAFE'&&s.barrier!='CLOSED']];
sig.forEach((L,i)=>{x.beginPath();x.arc(sx+21,sy-128+i*38,13,0,7);x.fillStyle=L[1]?L[0]:'#1e293b';
if(L[1]){x.shadowColor=L[0];x.shadowBlur=24;}x.fill();x.shadowBlur=0;
x.fillStyle='rgba(255,255,255,.75)';x.beginPath();x.arc(sx+16,sy-133+i*38,4,0,7);x.fill();});
// volumetric beacon cone when barrier closed/moving
if(barrierFrac>.05){let blink=(t%.9<.5)?.20:.05;let cg=x.createRadialGradient(pivX,pivY-78,4,pivX,pivY-78,230);
cg.addColorStop(0,'rgba(245,158,11,'+(blink+.18)+')');cg.addColorStop(1,'rgba(245,158,11,0)');
x.fillStyle=cg;x.beginPath();x.moveTo(pivX,pivY-78);x.arc(pivX,pivY-78,230,-.25,1.15);x.closePath();x.fill();}
// car headlight beam + reflection + spray
let cy=roadY-34;
let hg=x.createLinearGradient(carX+150,0,carX+390,0);hg.addColorStop(0,'rgba(254,240,138,.34)');hg.addColorStop(1,'rgba(254,240,138,0)');
x.fillStyle=hg;x.beginPath();x.moveTo(carX+148,cy-30);x.lineTo(carX+390,cy-6);x.lineTo(carX+390,cy+26);x.lineTo(carX+148,cy-18);x.closePath();x.fill();
x.fillStyle='rgba(37,99,235,.28)';x.beginPath();x.ellipse(carX+75,roadY+24,82,9,0,0,7);x.fill();
spray.forEach(p=>{if(p.life>0){p.life-=dt*1.8;p.x+=p.vx*dt;p.y+=p.vy*dt;p.vy+=420*dt;
x.fillStyle='rgba(186,230,253,'+(.65*Math.max(0,p.life))+')';x.beginPath();x.arc(p.x,p.y,2.2,0,7);x.fill();}
else if(carV>70&&dark>.12&&Math.random()<.25){p.x=carX+18;p.y=roadY-8;p.vx=-90-Math.random()*130;p.vy=-70-Math.random()*120;p.life=.8;}});
// rain splashes on road + tank surface
if(s.rain>4){x.strokeStyle='rgba(186,230,253,.55)';for(let i=0;i<34;i++){
let ph=(t*2.6+i*.37)%1,sx2=i<20?tx+((i*61)%tw):710+((i*83)%660),sy2=i<20?lvlY+2:roadY+16+(i%3)*7;
x.globalAlpha=.6*(1-ph);x.beginPath();x.ellipse(sx2,sy2,2+ph*9,1+ph*3,0,0,7);x.stroke();}x.globalAlpha=1;}
// OLED cutaway + PCB traces on ESP32 board
x.strokeStyle='rgba(74,222,128,.35)';for(let i=0;i<6;i++){x.beginPath();x.moveTo(ex+10,ey+84+i*14);x.lineTo(ex+42,ey+84+i*14);x.lineTo(ex+58,ey+70+i*14);x.stroke();}
x.fillStyle='#020617';rr(x,ex+8,ey-58,150,48,6);x.fill();x.strokeStyle='#38bdf8';x.strokeRect(ex+8,ey-58,150,48);
x.fillStyle='#7dd3fc';x.font='bold 11px monospace';x.textAlign='left';
x.fillText('OLED SSD1306',ex+16,ey-42);x.fillStyle=s.status=='DANGER'?'#f87171':(s.status=='WATCH'?'#fbbf24':'#4ade80');
x.fillText(s.status+' '+dispLevel.toFixed(2)+'cm',ex+16,ey-26);
x.fillStyle='#94a3b8';x.font='10px monospace';x.fillText('ML '+(s.mlProb[s.mlClass]*100).toFixed(0)+'% · '+s.mlMinutes.toFixed(0)+'min · D18GRN D19RED',ex+16,ey-13);
// telemetry corner brackets + honest caption
x.strokeStyle='rgba(56,189,248,.65)';x.lineWidth=2;[[18,116,1,1],[1382,116,-1,1],[18,602,1,-1],[1382,602,-1,-1]].forEach(c=>{
x.beginPath();x.moveTo(c[0]+26*c[2],c[1]);x.lineTo(c[0],c[1]);x.lineTo(c[0],c[1]+26*c[3]);x.stroke();});x.lineWidth=1;
x.fillStyle='rgba(2,6,23,.62)';rr(x,820,556,562,42,9);x.fill();
x.fillStyle='#bae6fd';x.font='11px monospace';x.textAlign='center';
x.fillText('HYPER-REALISTIC · critical 10 cm · ultrasonic real when wired',1101,573);
x.fillStyle='#8fa6b3';x.fillText('rain/flow simulated · ML MLP 100M synthetic · 98.31% held-out synthetic',1101,589);
// vignette
let vg=x.createRadialGradient(700,310,320,700,310,860);vg.addColorStop(0,'rgba(0,0,0,0)');vg.addColorStop(1,'rgba(0,0,0,.42)');
x.fillStyle=vg;x.fillRect(0,0,1400,620);
}

drawHyper(x,s,dt,tx,ty,tw,th,bot,lvlY,ex,ey,pivX,pivY,roadY);
// HUD overlay
x.fillStyle='rgba(7,13,18,.72)';rr(x,16,14,640,86,12);x.fill();
x.strokeStyle='#1e3446';x.strokeRect(16,14,640,86);
let scol=s.status=='DANGER'?'#ff5a5a':(s.status=='WATCH'?'#fbbf24':'#4ade80');
x.textAlign='left';x.font='bold 24px monospace';x.fillStyle=scol;
x.fillText(s.status+'  '+dispLevel.toFixed(2)+' cm',32,48);
x.font='14px monospace';x.fillStyle='#cfe3ee';
x.fillText('rate '+(s.rate>=0?'+':'')+s.rate.toFixed(2)+' cm/min · ML '+
s.mlMinutes.toFixed(1)+' min to critical · rain '+s.rain+' mm/hr',32,72);
x.fillText('flow '+s.drainFlow.toFixed(2)+' L/min · blockage '+s.blockage+
'% · sensors '+(s.sensorAuto?'🤖 AUTO':'✋ MANUAL')+' · '+
(!s.cloud?'cloud OFF':(s.uploadCode==201?'LOGGING ✓':'cloud HTTP '+s.uploadCode))+
' · '+fpsSmooth.toFixed(0)+' FPS',32,92);
}

document.querySelectorAll('input[type=range]').forEach(el=>
el.addEventListener('input',()=>paintSlider(el)));
paintAllSliders();
setInterval(refresh,50);refresh(); // dashboard poll every 50 ms = 20/sec, matching sensor (in-flight guard in refresh)
dashLastT=performance.now();dashRaf=requestAnimationFrame(dashFrame);
logEvent('Dashboard connected · 20 sensor readings/sec (HC-SR04 max), 50ms dashboard poll, 60 FPS live display');
</script></body></html>
)HTML");
}

void handleRoot() { server.send(200, "text/html", pageHtml()); }
void handleStatus() { server.send(200, "application/json", statusJson()); }

void handleMode() {
  String m = server.hasArg("m") ? server.arg("m") : "simulation";
  ultrasonicMode = (m == "ultrasonic" || m == "electrode");  // electrode = legacy alias
  manualModeOverride = !ultrasonicMode;  // Simulation click respected till reboot
  if (ultrasonicMode) autoUltrasonic = false;
  if (ultrasonicMode) {
    ultraFailCount = 0; ultrasonicFault = false;
    ultraLevelInit = false; measuredRateValid = false; ultraPrevLevelMs = 0;
    ultraBufCount = 0; ultraBufIdx = 0;
  }
  server.send(200, "text/plain", "ok");
}
void handleLevel() {
  if (server.hasArg("v")) {
    ultrasonicMode = false; manualModeOverride = true;
    levelCm = constrain(server.arg("v").toFloat(), 0.0f, 12.0f);
  }
  server.send(200, "text/plain", "ok");
}
void handleRain() {
  if (server.hasArg("v")) {
    sensorAuto = false;  // user takes control
    rainMmHr = constrain(server.arg("v").toFloat(), 0.0f, 110.0f);
  }
  server.send(200, "text/plain", "ok");
}
void handleFlow() {
  if (server.hasArg("v")) {
    sensorAuto = false;  // user takes control
    flowOverride = true;
    flowSliderLMin = constrain(server.arg("v").toFloat(), 0.0f, 2.5f);
    // Keep blockage % roughly consistent with the flow reading:
    // blockage = 100 * (1 - flow / maxDrainAtCurrentHead)
    float head = constrain(levelCm / CRITICAL_CM, 0.0f, 1.0f);
    float maxDrain = 2.2f * sqrt(head);
    if (maxDrain > 0.05f)
      blockagePct = constrain(100.0f * (1.0f - flowSliderLMin / maxDrain),
                              0.0f, 100.0f);
  }
  server.send(200, "text/plain", "ok");
}
void handleBlockage() {
  if (server.hasArg("v")) {
    sensorAuto = false;  // user takes control
    flowOverride = false;  // flow recomputed from blockage physics
    blockagePct = constrain(server.arg("v").toFloat(), 0.0f, 100.0f);
  }
  server.send(200, "text/plain", "ok");
}
void handleSensorAuto() {
  if (server.hasArg("v")) {
    sensorAuto = (server.arg("v").toInt() != 0);
    if (sensorAuto) {
      flowOverride = false;  // flow follows level+blockage physics
      autoRainTarget = rainMmHr;
      autoNextTargetMs = millis() + 3000;  // first weather change soon
    }
    // AUTO off: current readings freeze as the manual starting point
  }
  server.send(200, "text/plain", "ok");
}
void handleSpeed() {
  if (server.hasArg("v")) demoSpeed = constrain(server.arg("v").toFloat(), 1.0f, 60.0f);
  server.send(200, "text/plain", "ok");
}
void handleScenario() {
  sensorAuto = false; flowOverride = false;  // scenarios set explicit values
  String s = server.hasArg("s") ? server.arg("s") : "";
  if (s == "drizzle") { rainMmHr = 10; blockagePct = 20; }
  else if (s == "heavy") { rainMmHr = 45; blockagePct = 60; }
  else if (s == "cloudburst") { rainMmHr = 80; blockagePct = 85; }
  else if (s == "recovery") { rainMmHr = 0; blockagePct = 10; }
  server.send(200, "text/plain", "ok");
}
void handleOverride() {
  if (server.hasArg("o")) barrierOverride = server.arg("o");
  updateBarrier();
  server.send(200, "text/plain", "ok");
}
void handlePump() {
  if (server.hasArg("m")) {
    String m = server.arg("m");
    if (m == "off" || m == "on" || m == "auto") pumpMode = m;
  }
  server.send(200, "text/plain", "ok");
}
void handlePumpSpeed() {
  if (server.hasArg("v"))
    pumpManualSpeed = constrain(server.arg("v").toInt(), 0, 100);
  server.send(200, "text/plain", "ok");
}
void handleServo() {
  if (server.hasArg("sweep")) {
    servoSweepActive = true;
    servoSweepStage = 0;
    servoSweepStageMs = millis();
    servoManualUntilMs = 0;
  } else if (server.hasArg("deg")) {
    servoSweepActive = false;
    servoManualDeg = constrain(server.arg("deg").toFloat(), 0.0f, 180.0f);
    servoManualUntilMs = millis() + 10000;  // test 10 s, then barrier control
  }
  server.send(200, "text/plain", "ok");
}
void handleServoOpen() {
  if (server.hasArg("v"))
    servoOpenDeg = constrain(server.arg("v").toFloat(), 0.0f, 180.0f);
  server.send(200, "text/plain", "ok");
}
void handleServoClosed() {
  if (server.hasArg("v"))
    servoClosedDeg = constrain(server.arg("v").toFloat(), 0.0f, 180.0f);
  server.send(200, "text/plain", "ok");
}
void handleReset() {
  peakCm = levelCm;
  dangerMillis = 0;
  server.send(200, "text/plain", "ok");
}

void setup() {
  Serial.begin(115200);
  ledcAttach(RED_PIN, 5000, 8);
  ledcAttach(GREEN_PIN, 5000, 8);
  pinMode(PUMP_PIN, OUTPUT);
  digitalWrite(PUMP_PIN, LOW);       // pump OFF at boot, always
  ledcAttach(PUMP_PIN, 20000, 8);    // 20 kHz PWM signal to driver
  ledcWrite(PUMP_PIN, 0);
  pinMode(SERVO_PIN, OUTPUT);
  digitalWrite(SERVO_PIN, LOW);
  ledcAttach(SERVO_PIN, 50, 16);     // servo: 50 Hz, 16-bit duty
  servoDeg = servoTargetDeg = servoOpenDeg;
  servoWriteDeg(servoDeg);
  oledInit();                        // optional; absent OLED is fine
  pinMode(TRIG_PIN, OUTPUT);
  digitalWrite(TRIG_PIN, LOW);
  pinMode(ECHO_PIN, INPUT_PULLDOWN);  // Echo via 1k/2k divider (~3.3V max); pulldown = clean no-echo if unwired
  for (int i = 0; i < HISTORY_SIZE; i++) history[i] = levelCm;

  WiFi.mode(WIFI_AP_STA);  // local hotspot + home Wi-Fi for Supabase
  WiFi.softAP(AP_SSID, AP_PASSWORD);
#if CLOUD_ENABLED
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.println("Connecting to home Wi-Fi for Supabase logging...");
#endif
  Serial.println("FloodGuard HC-SR04 ultrasonic + simulation + ML dashboard");
  Serial.print("Network: "); Serial.println(AP_SSID);
  Serial.print("Open: http://"); Serial.println(WiFi.softAPIP());
  // Same-WiFi access: dashboard also answers at floodguard.local
  // for devices on the phone-hotspot/home network (no AP switch).
  if (MDNS.begin("floodguard")) {
    MDNS.addService("http", "tcp", 80);
    Serial.println("Same-WiFi: http://floodguard.local");
  }

  server.on("/", handleRoot);
  server.on("/status", handleStatus);
  server.on("/mode", handleMode);
  server.on("/level", handleLevel);
  server.on("/rain", handleRain);
  server.on("/blockage", handleBlockage);
  server.on("/flow", handleFlow);
  server.on("/sensorauto", handleSensorAuto);
  server.on("/speed", handleSpeed);
  server.on("/scenario", handleScenario);
  server.on("/override", handleOverride);
  server.on("/reset", handleReset);
  server.on("/pump", handlePump);
  server.on("/pumpspeed", handlePumpSpeed);
  server.on("/servo", handleServo);
  server.on("/servoopen", handleServoOpen);
  server.on("/servoclosed", handleServoClosed);
  server.begin();

  for (int i = 0; i < 3; i++) {
    setLed(RED_PIN, 255); setLed(GREEN_PIN, 255); delay(160);
    setLed(RED_PIN, 0); setLed(GREEN_PIN, 0); delay(160);
  }
  randomSeed(micros());
  lastTick = millis();
}

void loop() {
#if CLOUD_ENABLED
  static bool staAnnounced = false;
  if (!staAnnounced && WiFi.status() == WL_CONNECTED) {
    staAnnounced = true;
    Serial.print("Same-WiFi IP: http://"); Serial.println(WiFi.localIP());
    MDNS.end();
    if (MDNS.begin("floodguard")) MDNS.addService("http", "tcp", 80);
  }
  // Repeat the address so opening Serial Monitor after boot still shows it
  // (mDNS is often blocked on phone hotspots; the raw IP is the fallback).
  static unsigned long lastIpPrintMs = 0;
  if (millis() - lastIpPrintMs >= 15000) {
    lastIpPrintMs = millis();
    if (WiFi.status() == WL_CONNECTED) {
      Serial.print("Dashboard: http://"); Serial.print(WiFi.localIP());
      Serial.println("  or  http://floodguard.local  or  http://192.168.4.1 (Tanish-ESP32)");
    } else {
      Serial.print("Dashboard: http://192.168.4.1 (Tanish-ESP32) | Wi-Fi not connected. Looking for: ");
      Serial.println(WIFI_SSID);
      int found = WiFi.scanNetworks();
      Serial.print("Networks ESP32 can see (2.4 GHz only): ");
      Serial.println(found);
      for (int i = 0; i < found && i < 15; i++) {
        Serial.print("  - "); Serial.print(WiFi.SSID(i));
        Serial.print(" ("); Serial.print(WiFi.RSSI(i)); Serial.println(" dBm)");
      }
      WiFi.scanDelete();
    }
  }
#endif
  server.handleClient();
  tick();
  updateServo();
  driveLeds();
  oledUpdate();
#if CLOUD_ENABLED
  if (millis() - lastUploadMs >= SUPABASE_UPLOAD_INTERVAL_MS) {
    lastUploadMs = millis();
    uploadToSupabase();
  }
#endif
  delay(6);
}
