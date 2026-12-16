// FloodGuard AI - ESP32 dashboard with electrodes + simulation + ML
// ------------------------------------------------------------------
// REAL hardware:
//   Red LED D18, Green LED D19 (330 ohm each, as already wired)
//   Electrodes (tank-alarm style, BC547 per level, see README):
//     Common rod  -> GPIO 14 via 4.7k (pulsed only while reading)
//     2 cm  -> GPIO 32    4 cm -> GPIO 33    6 cm -> GPIO 25
//     8 cm  -> GPIO 26   10 cm -> GPIO 27   (INPUT_PULLUP, wet = LOW)
// SIMULATED (virtual sensors, labelled as such on the page):
//   Rain intensity slider (mm/hr) and drain blockage slider (%)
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
//   ELECTRODES (after wiring the tank electrodes):
//     level is estimated between electrode steps and corrected at
//     every electrode crossing; rate is measured from crossing times.
// Safety overrides: 10 cm electrode wet = DANGER; impossible electrode
// pattern = FAULT and barrier fails safe (closed).
// Thresholds/formulas are demo values for the 30x20 cm scale model,
// 10 cm critical level. Not a certified safety system.

#include <WiFi.h>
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

const int RED_PIN = 18;
const int GREEN_PIN = 19;
const int COMMON_PIN = 14;
const int LEVEL_PINS[5] = {32, 33, 25, 26, 27};
const float LEVEL_CM[5] = {2, 4, 6, 8, 10};
const float CRITICAL_CM = 10.0;
const float REOPEN_BELOW_CM = 6.0;

const char *AP_SSID = "Tanish-ESP32";
const char *AP_PASSWORD = "led12345";  // same hotspot as before

WebServer server(80);

// --- State ---
bool electrodeMode = false;          // false = simulation, true = electrodes
float levelCm = 3.0;                 // estimated continuous level
float rainMmHr = 10.0;               // virtual rain sensor
float blockagePct = 20.0;            // drain blockage slider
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

// --- Electrode state ---
bool acceptedWet[5] = {false, false, false, false, false};
float electrodeCm = 0;               // highest accepted wet electrode
bool electrodeFault = false;
float candidateCm = 0;
bool candidateFault = false;
bool candidateWet[5] = {false, false, false, false, false};
int candidateCount = 0;
unsigned long lastCrossMs = 0;
float lastCrossCm = 0;

unsigned long lastTick = 0, lastElectrodeRead = 0, lastMlTick = 0, lastHistoryTick = 0;
const int HISTORY_SIZE = 90;
float history[HISTORY_SIZE];
int historyIndex = 0;

void setLed(int pin, int brightness) {
  ledcWrite(pin, constrain(brightness, 0, 255));
}

String statusName() {
  if (electrodeMode && electrodeFault) return "FAULT";
  if (electrodeMode && electrodeCm >= CRITICAL_CM) return "DANGER";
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

  String body = "{";
  body += "\"device_id\":\"" + String(DEVICE_ID) + "\",";
  body += "\"mode\":\"" + String(electrodeMode ? "electrode" : "simulation") + "\",";
  body += "\"level_cm\":" + String(levelCm, 2) + ",";
  body += "\"electrode_cm\":" + String(electrodeCm, 0) + ",";
  body += "\"electrodes\":[";
  for (int i = 0; i < 5; i++) { if (i) body += ","; body += acceptedWet[i] ? "true" : "false"; }
  body += "],";
  body += "\"fault\":" + String((electrodeMode && electrodeFault) ? "true" : "false") + ",";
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
  drainLMin = 2.2 * (1.0 - blockagePct / 100.0) * sqrt(head);
  simRateCmMin = (inflowLMin - drainLMin) * 1000.0 / 600.0;  // 30x20 cm tank
}

void readElectrodes() {
  digitalWrite(COMMON_PIN, HIGH);   // pulse excitation: anti-corrosion
  delay(5);
  bool wet[5];
  for (int i = 0; i < 5; i++) wet[i] = (digitalRead(LEVEL_PINS[i]) == LOW);
  digitalWrite(COMMON_PIN, LOW);

  bool fault = false;
  float cm = 0;
  for (int i = 0; i < 5; i++) {
    if (wet[i]) cm = LEVEL_CM[i];
    else {
      for (int j = i + 1; j < 5; j++) if (wet[j]) fault = true;
    }
  }

  bool same = (fault == candidateFault) && (cm == candidateCm);
  for (int i = 0; i < 5; i++) if (wet[i] != candidateWet[i]) same = false;
  if (same) candidateCount++;
  else {
    candidateCm = cm; candidateFault = fault; candidateCount = 1;
    for (int i = 0; i < 5; i++) candidateWet[i] = wet[i];
  }
  if (candidateCount < 2) return;   // debounce: 2 identical reads (~1 s)

  bool changed = (cm != electrodeCm) || (fault != electrodeFault);
  for (int i = 0; i < 5; i++) acceptedWet[i] = wet[i];
  electrodeFault = fault;
  if (!fault && changed) {
    unsigned long now = millis();
    if (lastCrossMs > 0 && cm != lastCrossCm && now - lastCrossMs > 2000) {
      measuredRateCmMin = (cm - lastCrossCm) / ((now - lastCrossMs) / 60000.0);
      measuredRateValid = true;
    }
    if (cm != lastCrossCm) { lastCrossCm = cm; lastCrossMs = now; }
    // Correct the continuous estimate at the electrode boundary
    if (cm > electrodeCm) levelCm = max(levelCm, cm);
    if (cm < electrodeCm) levelCm = min(levelCm, cm + 1.9f);
    electrodeCm = cm;
  }
}

void tick() {
  unsigned long now = millis();
  float dt = (now - lastTick) / 1000.0;
  if (dt < 0.05) return;
  lastTick = now;

  computeSimulation();

  if (!electrodeMode) {
    levelCm += simRateCmMin * (dt * demoSpeed) / 60.0;
    levelCm = constrain(levelCm, 0.0f, 12.0f);
    blendedRateCmMin = simRateCmMin;
  } else {
    if (now - lastElectrodeRead >= 500) {
      lastElectrodeRead = now;
      readElectrodes();
    }
    // Estimate between electrodes, corrected at each crossing
    if (!electrodeFault) {
      levelCm += simRateCmMin * dt / 60.0;
      float upper = (electrodeCm >= CRITICAL_CM) ? 12.0 : electrodeCm + 1.9;
      levelCm = constrain(levelCm, electrodeCm, upper);
    }
    bool fresh = measuredRateValid && (now - lastCrossMs < 180000);
    blendedRateCmMin = fresh ? (0.6 * measuredRateCmMin + 0.4 * simRateCmMin)
                             : simRateCmMin;
  }

  if (now - lastMlTick >= 250) {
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

  if (now - lastHistoryTick >= 500) {
    lastHistoryTick = now;
    history[historyIndex] = (electrodeMode && electrodeFault) ? -1 : levelCm;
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
  String j = "{";
  j += "\"mode\":\"" + String(electrodeMode ? "electrode" : "simulation") + "\",";
  j += "\"level\":" + String(levelCm, 2) + ",";
  j += "\"electrodeCm\":" + String(electrodeCm, 0) + ",";
  j += "\"fault\":" + String((electrodeMode && electrodeFault) ? "true" : "false") + ",";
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
  j += "\"rain\":" + String(rainMmHr, 0) + ",";
  j += "\"blockage\":" + String(blockagePct, 0) + ",";
  j += "\"inflow\":" + String(inflowLMin, 2) + ",";
  j += "\"drainFlow\":" + String(drainLMin, 2) + ",";
  j += "\"barrier\":\"" + String(barrierClosed ? "CLOSED" : "OPEN") + "\",";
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

String pageHtml() {
  return String(R"HTML(
<!DOCTYPE html><html><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>FloodGuard AI — Scientific Dashboard</title><style>
*{box-sizing:border-box}
body{font-family:system-ui,sans-serif;background:#070d12;color:#e6f0f5;margin:0 auto;padding:18px 26px;text-align:center;max-width:1540px;min-width:1024px;
background-image:linear-gradient(#0d1822 1px,transparent 1px),linear-gradient(90deg,#0d1822 1px,transparent 1px);background-size:28px 28px}
h1{font-size:34px;margin:4px 0 0;letter-spacing:.5px}
h3{margin:4px 0 10px;font-size:15px;letter-spacing:2px;text-transform:uppercase;color:#7dd3fc}
.sub{color:#8fa6b3;margin:2px 0 10px;font-size:13px}
.mono,b,.ppct,#log{font-family:ui-monospace,Menlo,Consolas,monospace}
.card{background:rgba(16,27,37,.94);border:1px solid #1e3446;border-radius:16px;padding:18px;margin:0;box-shadow:0 6px 24px rgba(0,0,0,.45)}
.wrap{display:grid;grid-template-columns:repeat(12,1fr);gap:16px;align-items:start;text-align:center}
.wrap>.card:nth-child(1){grid-column:span 7;grid-row:span 2}
.wrap>.card:nth-child(2){grid-column:span 5}
.wrap>.card:nth-child(3){grid-column:span 5}
.wrap>.card:nth-child(4){grid-column:span 4}
.wrap>.card:nth-child(5){grid-column:span 4}
.wrap>.card:nth-child(6){grid-column:span 4}
.wrap>.card:nth-child(7){grid-column:span 12}
@media(max-width:1100px){body{min-width:0}.wrap>.card{grid-column:span 12!important}}
#status{font-size:40px;font-weight:800;letter-spacing:2px}
#level{font-size:19px;color:#cfe3ee}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin-top:10px}
@media(min-width:520px){.grid3{grid-template-columns:1fr 1fr 1fr}}
.stat{background:#0a141d;border:1px solid #18303f;border-radius:12px;padding:9px 6px}
.stat b{display:block;font-size:17px;color:#eaf6ff}
.stat span{color:#7e97a6;font-size:10px;letter-spacing:.6px}
.stat i{display:block;color:#55707f;font-size:10px;font-style:normal;margin-top:2px}
input[type=range]{width:100%;height:34px;accent-color:#0ea5e9}
button{background:#2563eb;color:#fff;border:0;border-radius:12px;padding:12px 10px;margin:4px;font-size:15px;min-width:118px;cursor:pointer}
.warn{background:#b45309}.danger{background:#b91c1c}.ok{background:#0f766e}.grey{background:#374151}
#log{text-align:left;font-size:12px;color:#b9cbd6;max-height:130px;overflow:auto;line-height:1.6}
canvas{width:100%;background:#08121a;border:1px solid #18303f;border-radius:12px}
#chart{height:320px}#nn{height:270px}
.dot{display:inline-block;width:36px;height:36px;line-height:36px;border-radius:50%;background:#0a141d;
border:1px solid #24455a;color:#8fa6b3;margin:3px;font-size:12px;font-weight:700}
.dot.wet{background:#0284c7;color:#fff;box-shadow:0 0 14px #0284c7}
.prow{display:flex;align-items:center;gap:8px;margin:6px 0;text-align:left}
.prow label{width:64px;font-size:12px;font-weight:700}
.pbar{flex:1;background:#0a141d;border-radius:8px;height:16px;overflow:hidden}
.pfill{height:100%;width:0%;transition:width .4s}
.ppct{width:54px;text-align:right;font-size:13px}
.feat{text-align:left;font-size:12px;color:#9fb8c6;line-height:1.75}
.cap{font-size:11px;color:#6d8797;margin:6px 0 0}
</style></head><body>
<h1>🌊 FloodGuard AI</h1>
<p class='sub'>Scientific telemetry · 30×20 cm scale-model tank · critical level 10 cm<br>
Electrodes (real) + virtual rain/flow (simulated) + on-device neural network</p>
<div class='wrap'>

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
<div class='stat'><b id='samples'>0</b><span>TELEMETRY SAMPLES</span><i>this page session, 2 Hz</i></div>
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
<button onclick="send('/mode?m=electrode')">Electrodes</button>
<h3>Manual level (simulation, cm)</h3>
<input type='range' min='0' max='12' step='0.1' value='3' oninput="send('/level?v='+this.value)">
<h3>Virtual rain sensor: <span id='rainVal'>10</span> mm/hr</h3>
<input id='rainSlider' type='range' min='0' max='110' value='10'
 oninput="document.getElementById('rainVal').textContent=this.value;send('/rain?v='+this.value)">
<h3>Drain blockage: <span id='blockVal'>20</span>%</h3>
<input id='blockSlider' type='range' min='0' max='100' value='20'
 oninput="document.getElementById('blockVal').textContent=this.value;send('/blockage?v='+this.value)">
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
</div>
<div class='card'><h3>Event log</h3><div id='log'></div></div>
</div>
<p class='sub'>Critical 10 cm · barrier reopens below 6 cm · rain/flow simulated ·
scale-model prototype, not a certified public-road safety system</p>
<script>
let lastStatus='',synced=false,samples=0,phase=0;
const $=id=>document.getElementById(id);
function send(u){fetch(u);}
function scenario(s){send('/scenario?s='+s);synced=false;}
function logEvent(m){let el=$('log');
el.innerHTML='<div>'+new Date().toLocaleTimeString()+' · '+m+'</div>'+el.innerHTML;}
function fmtEta(min){if(!isFinite(min)||min>600)return'—';
if(min<=0)return'now';if(min<1)return Math.round(min*60)+' s';
return min>=59.5?'60+ min':min.toFixed(1)+' min';}
function etaTo(s,target){if(s.level>=target)return 0;
return s.rate>0.005?(target-s.level)/s.rate:Infinity;}

function drawChart(s){
let c=$('chart'),x=c.getContext('2d'),W=c.width,H=c.height;
x.clearRect(0,0,W,H);
let L=34,R=8,T=10,B=22,pw=W-L-R,ph=H-T-B;
let histW=pw*0.68,fcW=pw-histW;               // right 32% = forecast
let Y=cm=>T+ph-(cm/12)*ph;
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
// now divider + x labels (history = 90 samples x 0.5 s = 45 s)
let nowX=L+histW;
x.strokeStyle='#2b4a5e';x.beginPath();x.moveTo(nowX,T);x.lineTo(nowX,T+ph);x.stroke();
x.fillStyle='#7e97a6';x.textAlign='center';
x.fillText('-45 s',L+16,H-8);x.fillText('now',nowX,H-8);
let horizon=s.rate>0.005?Math.min(Math.max((10-s.level)/s.rate,2),30):10;
x.fillText('+'+horizon.toFixed(0)+' min forecast',nowX+fcW/2,H-8);
// history: filled area + line
let h=s.history,pts=[];
for(let i=0;i<h.length;i++)if(h[i]>=0)pts.push([L+i/(h.length-1)*histW,Y(h[i])]);
if(pts.length>1){
x.beginPath();x.moveTo(pts[0][0],Y(0));
pts.forEach(p=>x.lineTo(p[0],p[1]));
x.lineTo(pts[pts.length-1][0],Y(0));x.closePath();
x.fillStyle='rgba(56,189,248,.20)';x.fill();
x.beginPath();pts.forEach((p,i)=>i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1]));
x.strokeStyle='#38bdf8';x.lineWidth=2.5;x.stroke();x.lineWidth=1;}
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
function drawNN(s){
let c=$('nn'),x=c.getContext('2d'),W=c.width,H=c.height;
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
x.shadowColor=cols[i];x.shadowBlur=26*pr;
x.beginPath();x.arc(p[0],p[1],9+7*pr,0,7);x.fillStyle=cols[i];
x.globalAlpha=0.25+0.75*pr;x.fill();x.globalAlpha=1;x.shadowBlur=0;
x.fillStyle=cols[i];x.textAlign='left';x.font='bold 10px monospace';
x.fillText(names[i]+' '+(pr*100).toFixed(1)+'%',p[0]+16,p[1]+3);x.font='9.5px monospace';});
// layer captions
x.fillStyle='#7e97a6';x.textAlign='center';
x.fillText('INPUT ×12',96,H-6);x.fillText('HIDDEN ×32',225,H-6);
x.fillText('HIDDEN ×32',345,H-6);x.fillText('SOFTMAX ×3',452,H-6);
}

async function refresh(){try{let r=await fetch('/status');let s=await r.json();
samples++;$('samples').textContent=samples;
let st=$('status');st.textContent=s.status;
st.style.color=s.status=='DANGER'?'#ff5a5a':(s.status=='WATCH'?'#fbbf24':
(s.status=='FAULT'?'#f472b6':'#4ade80'));
$('level').textContent=s.fault?'Electrode fault — check wiring':
'Level '+s.level.toFixed(2)+' cm'+(s.mode=='electrode'?
' (electrode '+s.electrodeCm+' cm)':' (simulated)');
$('modeLabel').textContent='Mode: '+(s.mode=='electrode'?
'ELECTRODES (real conductivity sensing)':'SIMULATION')+
(s.mode=='simulation'?' · demo speed ×'+s.speed:'');
for(let i=0;i<5;i++)$('e'+i).className='dot'+(s.electrodes[i]?' wet':'');
$('barrier').textContent=s.barrier+(s.override!='auto'?' ('+s.override+')':'');
$('risk').textContent=s.risk;
$('rate').textContent=(s.rate>=0?'+':'')+s.rate.toFixed(2)+' cm/min';
$('rateMm').textContent=(s.rate*10>=0?'+':'')+(s.rate*10).toFixed(1)+' mm/min';
$('tWatch').textContent=fmtEta(etaTo(s,5));
$('tDanger').textContent=fmtEta(etaTo(s,8.5));
$('eta').textContent=fmtEta(s.mlMinutes);
$('peak').textContent=s.peak.toFixed(1)+' cm';
$('dangerSec').textContent=s.dangerSec+' s';
// data quality: electrode pattern must be monotone (wet below, dry above)
let mono=true,seenDry=false;
for(let i=0;i<5;i++){if(!s.electrodes[i])seenDry=true;else if(seenDry)mono=false;}
$('quality').textContent=s.fault?'FAULT':(mono?'VALID':'CHECK');
$('quality').style.color=s.fault?'#f472b6':(mono?'#4ade80':'#fbbf24');
$('qualitySub').textContent=s.mode=='electrode'?
(mono?'electrode pattern monotone':'non-monotone pattern'):'simulated level source';
$('cloud').textContent=!s.cloud?'OFF (no config)':
(!s.wifi?'Wi-Fi connecting':(s.uploadCode==201?'LOGGING ✓':'HTTP '+s.uploadCode));
if(s.uptimeSec!==undefined){let u=s.uptimeSec;
$('uptime').textContent=Math.floor(u/3600)+'h '+Math.floor(u%3600/60)+'m '+(u%60)+'s';
$('heap').textContent='free heap '+(s.freeHeap/1024).toFixed(0)+' KB';}
// physics
let h=s.level/100,vol=0.6*s.level,mass=vol,press=1000*9.81*h;
$('vol').textContent=vol.toFixed(2)+' L';
$('mass').textContent=mass.toFixed(2)+' kg';
$('press').textContent=press.toFixed(0)+' Pa · '+(press/1000).toFixed(2)+' kPa';
let netMl=(s.inflow-s.drainFlow)*1000/60;
$('netflow').textContent=(netMl>=0?'+':'')+netMl.toFixed(1)+' mL/s';
$('flows').textContent=s.inflow.toFixed(2)+' / '+s.drainFlow.toFixed(2)+' L/min';
$('torr').textContent=Math.sqrt(2*9.81*Math.max(0,h)).toFixed(2)+' m/s';
$('pe').textContent=(0.5*mass*9.81*h).toFixed(3)+' J';
$('freeboard').textContent=(10-s.level).toFixed(2)+' cm';
$('headroom').textContent=Math.max(0,0.6*(10-s.level)).toFixed(2)+' L';
// ML
$('ml').textContent=['SAFE','WATCH','DANGER'][s.mlClass];
let ids=['pSafe','pWatch','pDanger'];
for(let i=0;i<3;i++){let pct=s.mlProb[i]*100;
$(ids[i]).style.width=pct.toFixed(1)+'%';
$(ids[i]+'Pct').textContent=pct.toFixed(1)+'%';}
$('mlConf').textContent=(s.mlConfidence*100).toFixed(1)+'%';
$('entropy').textContent=entropy(s.mlProb).toFixed(3)+' bits';
let sorted=[...s.mlProb].sort((a,b)=>b-a);
$('margin').textContent=((sorted[0]-sorted[1])*100).toFixed(1)+' pts';
$('mlEta2').textContent=fmtEta(s.mlMinutes);
$('mlInfo').textContent='Model card: '+s.mlModel+' · trained on '+
s.mlSamples.toLocaleString()+' synthetic scale-model samples (simulation data, '+
'not field data) · held-out synthetic accuracy '+(s.mlAccuracy*100).toFixed(2)+
'% · synthetic-data accuracy only, not a real-world claim';
$('mlFeat').textContent='Live input features: level '+s.level.toFixed(2)+
' cm · rate '+s.rate.toFixed(2)+' cm/min · rain '+s.rain+' mm/hr · blockage '+
s.blockage+'% · drain '+s.drainFlow.toFixed(2)+' L/min → 12 engineered features (left of network)';
if(!synced){$('rainSlider').value=s.rain;$('rainVal').textContent=s.rain;
$('blockSlider').value=s.blockage;$('blockVal').textContent=s.blockage;synced=true;}
drawChart(s);drawNN(s);
if(s.status!=lastStatus){if(lastStatus)logEvent('Status '+lastStatus+' → '+
s.status+' at '+s.level.toFixed(2)+' cm · ML conf '+(s.mlConfidence*100).toFixed(0)+'%');
lastStatus=s.status;}
}catch(e){}}
setInterval(refresh,500);refresh();logEvent('Dashboard connected · telemetry 2 Hz');
</script></body></html>
)HTML");
}

void handleRoot() { server.send(200, "text/html", pageHtml()); }
void handleStatus() { server.send(200, "application/json", statusJson()); }

void handleMode() {
  String m = server.hasArg("m") ? server.arg("m") : "simulation";
  electrodeMode = (m == "electrode");
  if (electrodeMode) { levelCm = electrodeCm; lastCrossMs = 0; measuredRateValid = false; }
  server.send(200, "text/plain", "ok");
}
void handleLevel() {
  if (server.hasArg("v")) {
    electrodeMode = false;
    levelCm = constrain(server.arg("v").toFloat(), 0.0f, 12.0f);
  }
  server.send(200, "text/plain", "ok");
}
void handleRain() {
  if (server.hasArg("v")) rainMmHr = constrain(server.arg("v").toFloat(), 0.0f, 110.0f);
  server.send(200, "text/plain", "ok");
}
void handleBlockage() {
  if (server.hasArg("v")) blockagePct = constrain(server.arg("v").toFloat(), 0.0f, 100.0f);
  server.send(200, "text/plain", "ok");
}
void handleSpeed() {
  if (server.hasArg("v")) demoSpeed = constrain(server.arg("v").toFloat(), 1.0f, 60.0f);
  server.send(200, "text/plain", "ok");
}
void handleScenario() {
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
void handleReset() {
  peakCm = levelCm;
  dangerMillis = 0;
  server.send(200, "text/plain", "ok");
}

void setup() {
  Serial.begin(115200);
  ledcAttach(RED_PIN, 5000, 8);
  ledcAttach(GREEN_PIN, 5000, 8);
  pinMode(COMMON_PIN, OUTPUT);
  digitalWrite(COMMON_PIN, LOW);
  for (int i = 0; i < 5; i++) pinMode(LEVEL_PINS[i], INPUT_PULLUP);
  for (int i = 0; i < HISTORY_SIZE; i++) history[i] = levelCm;

  WiFi.mode(WIFI_AP_STA);  // local hotspot + home Wi-Fi for Supabase
  WiFi.softAP(AP_SSID, AP_PASSWORD);
#if CLOUD_ENABLED
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.println("Connecting to home Wi-Fi for Supabase logging...");
#endif
  Serial.println("FloodGuard electrodes + simulation + ML dashboard");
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
  server.on("/speed", handleSpeed);
  server.on("/scenario", handleScenario);
  server.on("/override", handleOverride);
  server.on("/reset", handleReset);
  server.begin();

  for (int i = 0; i < 3; i++) {
    setLed(RED_PIN, 255); setLed(GREEN_PIN, 255); delay(160);
    setLed(RED_PIN, 0); setLed(GREEN_PIN, 0); delay(160);
  }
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
  driveLeds();
#if CLOUD_ENABLED
  if (millis() - lastUploadMs >= SUPABASE_UPLOAD_INTERVAL_MS) {
    lastUploadMs = millis();
    uploadToSupabase();
  }
#endif
  delay(6);
}
