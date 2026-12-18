# FloodGuard AI — Wokwi Simulation

All components on breadboard with jumper wires: ESP32 beside breadboard, 3 LEDs, OLED, HC-SR04 ultrasonic, buzzer, water pump (DC motor), servo, external 5V rail, resistors, transistor/MOSFET + diode + capacitor annotations.

> Wokwi does not simulate discrete BC547/MOSFET/1N4007/capacitor/external supply as analog parts, so those are labelled text blocks in the diagram at their correct positions, and the buzzer/pump are wired so they actually run in simulation. Build the real circuit exactly as the labels say.

## Run it
1. Go to wokwi.com → New Project → ESP32 (Arduino).
2. Replace `diagram.json` tab content with this folder's `diagram.json`.
3. Replace `sketch.ino` with this folder's `sketch-full.ino` (full ML version; in the GitHub `wokwi/` folder it is already named `sketch.ino`).
4. Library Manager: add libraries from `libraries.txt` (Adafruit SSD1306, Adafruit GFX Library, ESP32Servo).
5. Press ▶ Play. Click the HC-SR04 sensor and move its distance slider:
   - Distance 13 cm → level ~2 cm → SAFE, green LED, barrier OPEN (90°), pump 0% (blue PUMP LED off)
   - Distance 9 cm → level ~6 cm → WATCH, amber LED, short beeps, pump 50% dispatching water out
   - Distance 5 cm → level ~10 cm → DANGER, red LED, barrier CLOSED (0°), fast beeps, pump 100% dispatching water out (blue PUMP LED on)

Level = 15 − distance (sensor face 15 cm above tank bottom). Thresholds are demo values.

## Pin table
| Part | Connection |
|---|---|
| HC-SR04 | VCC→VIN, GND→GND, Trig→D25, Echo→1kΩ→D26, 2kΩ D26→GND |
| OLED SSD1306 | VCC→3V3, GND→GND, SDA→D21, SCL→D22 |
| Green LED | long→330Ω→D18, short→GND |
| Amber LED | long→330Ω→D2, short→GND |
| Red LED | long→330Ω→D19, short→GND |
| Servo | orange→D13, red→external 5V rail, brown→GND, 1000µF across 5V/GND |
| Buzzer | +→5V, −→BC547 Collector, Emitter→GND, Base←1kΩ←D4 |
| Water pump | +→external 5V, −→MOSFET Drain, Source→GND, Gate←220Ω←D23, 1N4007 across pump (stripe→+5V) |
| External 5V | +→red rail, −→GND rail, GND common with ESP32 |

## Real hardware warnings
- Echo divider 1kΩ/2kΩ compulsory (Echo is 5V, ESP32 pin is 3.3V).
- Never power servo or pump from an ESP32 pin. External 5V + common GND; pump only via MOSFET/transistor driver + flyback diode.
- LEDs always with 330Ω resistor.
- USB unplugged while wiring; photo check before powering.

## Layout v2 (18 Dec 2026)
Neat compact layout: ESP32 left, HC-SR04 + OLED top, breadboard centre-bottom, 3 LEDs + 330Ω resistors on/near breadboard rows, Echo divider + buzzer/pump resistors near breadboard, servo/buzzer/pump right with external 5V, BC547, MOSFET+1N4007 and 1000µF labels. Same part ids, pins and electrical connections as v1 (backup: `diagram-v1.json`); only positions and breadboard rail jumpers changed.

Pump dispatch update (18 Dec 2026 evening): pump dispatches water **out** — SAFE 0%, WATCH 50%, DANGER 100%, FAULT off — same as the real ESP32 firmware. The Wokwi DC-motor body did not render visibly, so the pump sits far right below the buzzer labelled “WATER PUMP (dispatch out)” with a blue PUMP ON LED (on at 100%, off at 0%); verified live in Wokwi at 13/9/5 cm. Live project: https://wokwi.com/projects/483741330966508545
