# 🌊 FloodGuard AI

## ▶️ Open the dashboard

**[Launch FloodGuard AI Simulator](https://tanish9869bit.github.io/FloodGuard-AI/)** — runs in your browser, no install. For the live ESP32 dashboard, join the same Wi-Fi as the board and open `http://floodguard.local`, or join the **Tanish-ESP32** hotspot and open `http://192.168.4.1`.

**Predictive flash-flood detection & autonomous access control** — a scale-model
prototype that senses rising water, predicts flood risk with an on-device ML
model, closes a barrier automatically, and logs every reading to the cloud.

Built for **Hack The Hardware (TECHNEX-26)**, Problem Statement PS06 —
Safety & Disaster Management.

> ⚠️ This is a controlled scale-model prototype (30 × 20 cm tank, 10 cm
> critical level). It is **not** a certified public-road safety system.
> Thresholds are configurable demo values.

## Team — Hack Elite

| Member | Role |
|---|---|
| Rohan Shelke | Team lead |
| Tanish Kholapure | ESP32 firmware, ML model, dashboard, cloud logging |
| Yuvraj Jagtab | Hardware / model build |
| Devanshu Sonwal | Hardware / presentation |

## How it works

```
 HC-SR04 ultrasonic ─┐
 (real, live)        │
 Virtual rain/flow ──┼─► ESP32 ─► MLP neural network (on-device)
 (simulated,         │      │        SAFE / WATCH / DANGER
  labelled as such)  │      │        + probabilities + confidence
                     │      │        + minutes to critical
                     │      ├─► LEDs (red/green) + barrier logic (fail-safe)
                     │      ├─► Web dashboard (own hotspot + same-WiFi)
                     │      └─► Supabase cloud log (every 5 s)
```

- **Water level (real, live):** HC-SR04 ultrasonic sensor face-down 15 cm
  above the tank bottom; level = 15 − distance (median-of-5 + smoothing).
  Stable echo auto-switches the ESP32 to Ultrasonic (real) mode (unless the
  user manually chose Simulation), feeding ML, LEDs, barrier, OLED,
  Supabase (every 5 s) and the dashboard live. No echo = FAULT → barrier
  fails safe. Live flow: HC-SR04 → ESP32 ML → Supabase → dashboard/Pages.
- **Rain & drain flow (simulated):** virtual sensors on the dashboard,
  honestly labelled simulated — inflow from rain intensity, drain flow from
  blockage % and water head, giving rate-of-rise.
- **ML prediction:** a neural network running entirely on the ESP32 (no
  cloud needed for prediction) outputs SAFE/WATCH/DANGER probabilities,
  confidence, and minutes-to-critical.
- **Dashboard:** smooth 60 FPS hydrograph with forecast cone, physics panel,
  animated neural-network visual, ML probability bars, input features,
  scenarios (drizzle / heavy rain / cloudburst / recovery), barrier override,
  plus a hyper-realistic Virtual Simulator tab synced to the ESP32. The
  GitHub Pages version (`index.html`) shows the same simulator live from
  Supabase readings.
- **Cloud:** readings POST to Supabase every 5 s for later retraining on
  real ultrasonic data.

## Hardware pin map (ESP32)

| Function | Pin | Notes |
|---|---|---|
| Green LED | D18 | 330 Ω resistor (as wired on the breadboard) |
| Red LED | D19 | 330 Ω resistor (as wired on the breadboard) |
| OLED display (SSD1306 I2C) | SDA D21, SCL D22 | VCC 3V3, auto-detected 0x3C/0x3D |
| Servo barrier | D13 | Signal only — servo on external 5V, common GND, no relay |
| Pump (optional) | D23 | PWM signal only — separate 5V + MOSFET driver + flyback diode, never from an ESP32 pin |
| HC-SR04 Trig | D25 | 10 µs trigger pulse |
| HC-SR04 Echo | D26 | via compulsory 1 kΩ/2 kΩ divider (Echo is 5 V, ESP32 pin 3.3 V) |
| HC-SR04 VCC / GND | VIN (5 V) / GND | sensor face 15 cm above tank bottom, pointing down |

## ML model card

| | |
|---|---|
| Model | MLP neural network: 12 engineered features → 32 → 32 (ReLU) → 3-class softmax + minutes-to-critical head |
| Inputs | level (cm), rate of rise (cm/min), rain (mm/hr), drain blockage (%), drain flow (L/min) + derived features (ETA proxy, headroom, net flow, …) |
| Outputs | P(SAFE), P(WATCH), P(DANGER), confidence, minutes to critical (0–60) |
| Training data | **100,000,000 physics-based synthetic samples**, streamed in batches (never stored), seed 20261217 |
| Validation | 200,000 held-out synthetic samples (separate stream): **accuracy 98.31%**, minutes MAE 1.89 min (under-30-min MAE 0.61 min) |
| Runtime | Pure C weight arrays in `esp32_model.h`, inference on ESP32 in microseconds |

**Honest data note:** the training data is *synthetic* — generated from the
scale model's physics (tank area, inflow/drain formulas) with sensor noise
and site variation, using the same generator as `ml/train_model.py`. It is
**not field/real flood data**, and the accuracy above is on held-out
*synthetic* data only — it is not a real-world accuracy claim. The next step
is retraining with real ultrasonic readings logged to Supabase
(`ml/train_from_supabase.py`), weighted above synthetic rows.

Label rules (configurable demo thresholds): DANGER if level ≥ 8.5 cm or
≤ 2 min to critical; WATCH if level ≥ 5 cm or ≤ 10 min; else SAFE.
Barrier reopens below 6 cm (hysteresis).

## Repository layout

```
index.html                            GitHub Pages live simulator (Supabase-synced)
firmware/FloodGuard-AI-ESP32-Dashboard/
  FloodGuard-AI-ESP32-Dashboard.ino   ESP32 sketch (dashboard + ML + cloud)
  esp32_model.h                       trained MLP weights + inference (C)
  config.example.h                    copy to config.h, fill your values
ml/
  train_mlp_100m.py                   train MLP on 100M streamed samples
  train_model.py                      original dataset + tree/RF trainer
  metrics_mlp.json                    validation metrics of shipped model
  train_from_supabase.py              retrain with real logged readings
supabase/
  supabase_schema.sql                 tables + RLS + grants
```

## Run it

### 1. Train the model (optional — trained header already included)

```bash
cd ml
pip install numpy          # only dependency for the MLP trainer
python3 train_mlp_100m.py  # 100M samples, ~8 min, writes esp32_model_candidate.h
```

### 2. Flash the ESP32

1. Arduino IDE + ESP32 board package; board **ESP32 Dev Module**.
2. Open `firmware/FloodGuard-AI-ESP32-Dashboard/`.
3. Copy `config.example.h` → `config.h` in the same folder and fill in
   your 2.4 GHz Wi-Fi + Supabase publishable key. **Never commit config.h**
   (it is gitignored). Without config.h the dashboard runs fully offline.
4. Upload. Dashboard: join hotspot **Tanish-ESP32** → `http://192.168.4.1`,
   or on the same Wi-Fi as the ESP32 → `http://floodguard.local`
   (Serial Monitor at 115200 baud prints the exact IP every 15 s).

### 3. Supabase (optional cloud logging)

Create a free Supabase project, paste `supabase/supabase_schema.sql` into
the SQL Editor and run it, then put the project URL + **publishable** key
in `config.h`. The ESP32 can only INSERT readings (insert-only RLS); the
secret/service-role key stays on your laptop, never on the ESP32.

## Safety behaviour

- Level ≥ 10 cm (ultrasonic) → DANGER regardless of ML output.
- No HC-SR04 echo → FAULT, barrier closes (fail-safe),
  both LEDs double-blink.
- Cloud/Wi-Fi down → dashboard, LEDs, barrier and ML keep working offline.
- Simulation-mode rows logged to Supabase are labelled `simulation` and
  never counted as real readings for retraining.
