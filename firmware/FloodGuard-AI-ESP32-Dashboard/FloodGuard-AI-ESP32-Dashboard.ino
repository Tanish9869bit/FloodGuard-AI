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
<!DOCTYPE html><html><head>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>FloodGuard AI Dashboard</title><style>
body{font-family:sans-serif;background:#0b1116;color:#eef4f7;margin:0;padding:16px;text-align:center}
h1{font-size:24px;margin:6px 0 2px}.sub{color:#8fa6b3;margin:0 0 12px}
.card{background:#16202a;border-radius:16px;padding:16px;margin:12px auto;max-width:460px}
#status{font-size:38px;font-weight:800;letter-spacing:1px}
#level{font-size:20px;color:#cfe3ee}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px}
.stat{background:#0f1720;border-radius:12px;padding:10px}
.stat b{display:block;font-size:19px}.stat span{color:#8fa6b3;font-size:11px}
input[type=range]{width:100%;height:34px}
button{background:#2563eb;color:#fff;border:0;border-radius:12px;padding:12px 10px;margin:4px;font-size:15px;min-width:124px}
.warn{background:#b45309}.danger{background:#b91c1c}.ok{background:#0f766e}.grey{background:#374151}
#log{text-align:left;font-size:13px;color:#b9cbd6;max-height:140px;overflow:auto}
canvas{width:100%;height:130px;background:#0f1720;border-radius:12px}
.dot{display:inline-block;width:34px;height:34px;line-height:34px;border-radius:50%;
background:#0f1720;color:#8fa6b3;margin:3px;font-size:12px;font-weight:700}
.dot.wet{background:#0284c7;color:#fff}
.prow{display:flex;align-items:center;gap:8px;margin:6px 0;text-align:left}
.prow label{width:64px;font-size:12px;font-weight:700}
.pbar{flex:1;background:#0f1720;border-radius:8px;height:16px;overflow:hidden}
.pfill{height:100%;width:0%;transition:width .4s}
.ppct{width:52px;text-align:right;font-size:13px}
.feat{text-align:left;font-size:13px;color:#b9cbd6;line-height:1.7}
</style></head><body>
<h1>FloodGuard AI</h1>
<p class='sub'>Electrodes (real) + virtual rain/flow + ML prediction</p>
<div class='card'><div id='status'>SAFE</div><div id='level'>Level 3.0 cm</div>
<div id='dots'><span class='dot' id='e0'>2</span><span class='dot' id='e1'>4</span>
<span class='dot' id='e2'>6</span><span class='dot' id='e3'>8</span>
<span class='dot' id='e4'>10</span></div>
<p class='sub' id='modeLabel'>Mode: SIMULATION</p>
<canvas id='chart' width='430' height='130'></canvas>
<div class='grid'>
<div class='stat'><b id='barrier'>OPEN</b><span>BARRIER</span></div>
<div class='stat'><b id='risk'>0</b><span>RISK SCORE /100</span></div>
<div class='stat'><b id='ml'>SAFE</b><span>ML PREDICTION</span></div>
<div class='stat'><b id='eta'>-</b><span>ML MINUTES TO CRITICAL</span></div>
<div class='stat'><b id='rate'>0 cm/min</b><span>RATE OF RISE</span></div>
<div class='stat'><b id='flows'>0 / 0</b><span>INFLOW / DRAIN L/min (SIM)</span></div>
<div class='stat'><b id='peak'>3 cm</b><span>PEAK LEVEL</span></div>
<div class='stat'><b id='dangerSec'>0s</b><span>TIME IN DANGER</span></div>
<div class='stat'><b id='cloud'>OFF</b><span>SUPABASE CLOUD LOG</span></div>
</div></div>
<div class='card'><h3>🤖 ML Model — running on ESP32</h3>
<p class='sub' id='mlInfo'>Neural network (MLP) trained on 100,000,000 synthetic
scale-model samples (simulation data, not field data)</p>
<div class='prow'><label style='color:#4ade80'>SAFE</label>
<div class='pbar'><div class='pfill' id='pSafe' style='background:#4ade80'></div></div>
<span class='ppct' id='pSafePct'>-</span></div>
<div class='prow'><label style='color:#fbbf24'>WATCH</label>
<div class='pbar'><div class='pfill' id='pWatch' style='background:#fbbf24'></div></div>
<span class='ppct' id='pWatchPct'>-</span></div>
<div class='prow'><label style='color:#ff5a5a'>DANGER</label>
<div class='pbar'><div class='pfill' id='pDanger' style='background:#ff5a5a'></div></div>
<span class='ppct' id='pDangerPct'>-</span></div>
<div class='grid'>
<div class='stat'><b id='mlConf'>-</b><span>ML CONFIDENCE</span></div>
<div class='stat'><b id='mlEta2'>-</b><span>MINUTES TO CRITICAL</span></div>
</div>
<p class='feat' id='mlFeat'>Live input features: -</p>
</div>
<div class='card'><h3>Level source</h3>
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
<button class='grey' onclick="send('/speed?v=1')">x1 real</button>
<button class='grey' onclick="send('/speed?v=10')">x10</button>
<button class='grey' onclick="send('/speed?v=30')">x30</button>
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
<p class='sub'>Critical 10 cm - barrier reopens below 6 cm - rain/flow are simulated</p>
<script>
let lastStatus='', synced=false;
function send(u){fetch(u);}
function scenario(s){send('/scenario?s='+s);synced=false;}
function logEvent(m){let el=document.getElementById('log');
el.innerHTML='<div>'+new Date().toLocaleTimeString()+' - '+m+'</div>'+el.innerHTML;}
function draw(h){let c=document.getElementById('chart'),x=c.getContext('2d');
x.clearRect(0,0,c.width,c.height);
function line(cm,col){x.strokeStyle=col;x.setLineDash([5,5]);
let y=c.height-(cm/12)*c.height;x.beginPath();x.moveTo(0,y);x.lineTo(c.width,y);x.stroke();}
line(5,'#b45309');line(8.5,'#b91c1c');line(10,'#f472b6');x.setLineDash([]);
x.strokeStyle='#38bdf8';x.lineWidth=2.5;x.beginPath();let started=false;
for(let i=0;i<h.length;i++){if(h[i]<0){started=false;continue;}
let px=i/(h.length-1)*c.width,py=c.height-(h[i]/12)*c.height;
if(!started){x.moveTo(px,py);started=true;}else x.lineTo(px,py);}x.stroke();}
async function refresh(){try{let r=await fetch('/status');let s=await r.json();
let st=document.getElementById('status');st.textContent=s.status;
st.style.color=s.status=='DANGER'?'#ff5a5a':(s.status=='WATCH'?'#fbbf24':
(s.status=='FAULT'?'#f472b6':'#4ade80'));
document.getElementById('level').textContent=s.fault?
'Electrode fault - check wiring':'Level '+s.level.toFixed(1)+' cm'+
(s.mode=='electrode'?' (electrode '+s.electrodeCm+' cm)':' (simulated)');
document.getElementById('modeLabel').textContent='Mode: '+
(s.mode=='electrode'?'ELECTRODES (real)':'SIMULATION')+
(s.mode=='simulation'?' - demo speed x'+s.speed:'');
for(let i=0;i<5;i++)document.getElementById('e'+i).className=
'dot'+(s.electrodes[i]?' wet':'');
document.getElementById('barrier').textContent=s.barrier+
(s.override!='auto'?' ('+s.override+')':'');
document.getElementById('risk').textContent=s.risk;
document.getElementById('ml').textContent=
['SAFE','WATCH','DANGER'][s.mlClass];
document.getElementById('eta').textContent=
s.mlMinutes>=59.5?'60+ min':s.mlMinutes.toFixed(1)+' min';
let ids=['pSafe','pWatch','pDanger'];
for(let i=0;i<3;i++){let pct=(s.mlProb[i]*100);
document.getElementById(ids[i]).style.width=pct.toFixed(1)+'%';
document.getElementById(ids[i]+'Pct').textContent=pct.toFixed(1)+'%';}
document.getElementById('mlConf').textContent=(s.mlConfidence*100).toFixed(1)+'%';
document.getElementById('mlEta2').textContent=
s.mlMinutes>=59.5?'60+ min':s.mlMinutes.toFixed(1)+' min';
document.getElementById('mlInfo').textContent=s.mlModel+
' - trained on '+s.mlSamples.toLocaleString()+' synthetic scale-model samples'+
' (simulation data, not field data) - held-out synthetic accuracy '+
(s.mlAccuracy*100).toFixed(2)+'%';
document.getElementById('mlFeat').textContent='Live input features: level '+
s.level.toFixed(2)+' cm, rate '+s.rate.toFixed(2)+' cm/min, rain '+s.rain+
' mm/hr, blockage '+s.blockage+'%, drain flow '+s.drainFlow.toFixed(2)+' L/min';
document.getElementById('rate').textContent=s.rate.toFixed(2)+' cm/min';
document.getElementById('flows').textContent=
s.inflow.toFixed(2)+' / '+s.drainFlow.toFixed(2);
document.getElementById('peak').textContent=s.peak.toFixed(1)+' cm';
document.getElementById('dangerSec').textContent=s.dangerSec+'s';
document.getElementById('cloud').textContent=!s.cloud?'OFF (no config)':
(!s.wifi?'Wi-Fi connecting':(s.uploadCode==201?'LOGGING ✓':'HTTP '+s.uploadCode));
if(!synced){document.getElementById('rainSlider').value=s.rain;
document.getElementById('rainVal').textContent=s.rain;
document.getElementById('blockSlider').value=s.blockage;
document.getElementById('blockVal').textContent=s.blockage;synced=true;}
draw(s.history);
if(s.status!=lastStatus){if(lastStatus)logEvent('Status '+lastStatus+
' -> '+s.status+' at '+s.level.toFixed(1)+' cm');lastStatus=s.status;}
}catch(e){}}
setInterval(refresh,500);refresh();logEvent('Dashboard connected');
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
