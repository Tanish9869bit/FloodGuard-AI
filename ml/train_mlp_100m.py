"""
FloodGuard AI - MLP trainer on 100,000,000 streamed synthetic samples.

Data: same physics-based SYNTHETIC generation as train_model.py
(30x20 cm tank, 10 cm critical level, same distributions, noise and
label rules). This is scale-model simulation data, NOT field/real
flood data. Thresholds are configurable demo values.

Samples are generated in batches and trained on immediately
(streaming SGD/Adam), so no 100M-row dataset file is ever stored.
Seed is fixed and documented below for reproducibility.

Model: MLP 12 -> 32 -> 32 -> (3-class softmax + minutes head),
pure numpy. Exported to esp32_model.h as C weight arrays with
backward-compatible predictFloodRiskClass / predictMinutesToCritical
/ floodRiskName, plus predictFloodRiskProbabilities (confidence).
"""
import argparse, json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261217
CRITICAL = 10.0
TANK_AREA = 600.0
LABELS = ["SAFE", "WATCH", "DANGER"]
H1, H2 = 32, 32
N_FEAT = 12


def generate_batch(rng, n):
    """Identical distributions/formulas/labels to train_model.py."""
    level = rng.beta(2.0, 2.0, n) * 11.5
    rain = np.empty(n); r = rng.random(n)
    m = r < 0.25;            rain[m] = rng.uniform(0, 5, m.sum())
    m = (r >= .25) & (r < .60); rain[m] = rng.uniform(5, 30, m.sum())
    m = (r >= .60) & (r < .85); rain[m] = rng.uniform(30, 65, m.sum())
    m = r >= .85;            rain[m] = rng.uniform(65, 110, m.sum())
    blockage = np.empty(n); b = rng.random(n)
    m = b < 0.30;            blockage[m] = rng.uniform(0, 20, m.sum())
    m = (b >= .30) & (b < .70); blockage[m] = rng.uniform(20, 60, m.sum())
    m = b >= .70;            blockage[m] = rng.uniform(60, 100, m.sum())
    catchment = rng.uniform(0.028, 0.034, n)
    max_drain = rng.uniform(2.0, 2.4, n)
    inflow = rain * catchment
    drain_true = max_drain * (1 - blockage / 100) * np.sqrt(np.clip(level / CRITICAL, 0, 1))
    rate_true = (inflow - drain_true) * 1000 / TANK_AREA
    level_o = np.clip(level + rng.normal(0, 0.08, n), 0, 12)
    rain_o = np.clip(rain + rng.normal(0, np.maximum(0.5, rain * 0.03)), 0, 120)
    block_o = np.clip(blockage + rng.normal(0, 2.0, n), 0, 100)
    drain_o = np.clip(drain_true * (1 + rng.normal(0, 0.05, n)) + rng.normal(0, 0.02, n), 0, None)
    rate_o = rate_true + rng.normal(0, 0.05, n)
    minutes = np.where(level >= CRITICAL, 0.0,
              np.where(rate_true <= 0.03, 60.0,
              np.minimum(60.0, (CRITICAL - level) / np.maximum(rate_true, 1e-9))))
    risk = np.where((level >= 8.5) | (minutes <= 2), 2,
           np.where((level >= 5.0) | (minutes <= 10), 1, 0)).astype(np.int64)
    X = np.column_stack([level_o, rate_o, rain_o, block_o, drain_o]).astype(np.float64)
    return X, risk, minutes


def featurize(X):
    """5 raw inputs -> 12 engineered features. Mirrored exactly in C."""
    level, rate, rain, block, drain = X[:,0], X[:,1], X[:,2], X[:,3], X[:,4]
    eta = np.where(rate > 0.01, np.clip((CRITICAL - level) / np.maximum(rate, 0.01), 0, 60), 60.0)
    inflow = rain * 0.031
    return np.column_stack([
        level / 12.0,
        np.clip(rate, -2, 5) / 5.0,
        rain / 110.0,
        block / 100.0,
        drain / 2.5,
        (level / 12.0) ** 2,
        np.clip((CRITICAL - level) / CRITICAL, -0.2, 1.0),
        eta / 60.0,
        np.log1p(eta) / np.log1p(60.0),
        inflow / 3.5,
        np.clip(inflow - drain, -2.5, 3.5) / 3.5,
        np.sqrt(np.clip(level / CRITICAL, 0, 1)),
    ])


class MLP:
    def __init__(self, rng):
        def w(a, b): return rng.normal(0, np.sqrt(2.0 / a), (a, b))
        self.P = [w(N_FEAT, H1), np.zeros(H1), w(H1, H2), np.zeros(H2),
                  w(H2, 3), np.zeros(3), w(H2, 1), np.zeros(1)]
        self.m = [np.zeros_like(p) for p in self.P]
        self.v = [np.zeros_like(p) for p in self.P]
        self.t = 0

    def forward(self, F):
        W1,b1,W2,b2,Wc,bc,Wm,bm = self.P
        h1 = np.maximum(F @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        logits = h2 @ Wc + bc
        logits -= logits.max(1, keepdims=True)
        e = np.exp(logits); prob = e / e.sum(1, keepdims=True)
        mins_t = (h2 @ Wm + bm)[:, 0]          # predicts log1p(minutes)/log1p(60)
        return F, h1, h2, prob, mins_t

    def predict(self, X):
        _, _, _, prob, mins_t = self.forward(featurize(X))
        minutes = np.clip(np.expm1(np.clip(mins_t, 0, 1.2) * np.log1p(60.0)), 0, 60)
        return prob, minutes

    def train_batch(self, X, y, minutes, lr):
        F = featurize(X); n = len(X)
        _, h1, h2, prob, mins_t = self.forward(F)
        target_t = np.log1p(minutes) / np.log1p(60.0)
        dlogits = prob.copy(); dlogits[np.arange(n), y] -= 1; dlogits /= n
        dmins = (2.0 * (mins_t - target_t) / n) * 2.0   # regression loss weight
        W1,b1,W2,b2,Wc,bc,Wm,bm = self.P
        gWc, gbc = h2.T @ dlogits, dlogits.sum(0)
        gWm, gbm = h2.T @ dmins[:, None], np.array([dmins.sum()])
        dh2 = (dlogits @ Wc.T + dmins[:, None] @ Wm.T) * (h2 > 0)
        gW2, gb2 = h1.T @ dh2, dh2.sum(0)
        dh1 = (dh2 @ W2.T) * (h1 > 0)
        gW1, gb1 = F.T @ dh1, dh1.sum(0)
        grads = [gW1, gb1, gW2, gb2, gWc, gbc, gWm, gbm]
        self.t += 1
        for i in range(len(self.P)):
            g = grads[i] + 1e-5 * self.P[i]           # tiny weight decay
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            self.P[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
        loss = -np.log(np.maximum(prob[np.arange(n), y], 1e-12)).mean()
        acc = (prob.argmax(1) == y).mean()
        return float(loss), float(acc)


def evaluate(model, rng, n=200_000, batch=20_000):
    conf = np.zeros((3, 3), dtype=np.int64); mae = mae30 = 0.0; cnt30 = 0; seen = 0
    while seen < n:
        X, y, minutes = generate_batch(rng, min(batch, n - seen))
        prob, pred_min = model.predict(X)
        pred = prob.argmax(1)
        for a in range(3):
            for b_ in range(3):
                conf[a, b_] += int(((y == a) & (pred == b_)).sum())
        mae += np.abs(pred_min - minutes).sum()
        near = minutes < 30
        mae30 += np.abs(pred_min[near] - minutes[near]).sum(); cnt30 += int(near.sum())
        seen += len(X)
    return {
        "held_out_samples": int(seen),
        "accuracy": round(float(np.trace(conf) / conf.sum()), 4),
        "confusion_matrix_rows_true_cols_pred_SAFE_WATCH_DANGER": conf.tolist(),
        "per_class_recall": {LABELS[i]: round(float(conf[i, i] / max(conf[i].sum(), 1)), 4) for i in range(3)},
        "minutes_mae_all": round(float(mae / seen), 3),
        "minutes_mae_under_30min": round(float(mae30 / max(cnt30, 1)), 3),
    }


def c_array(name, arr):
    flat = ", ".join(f"{v:.6f}f" for v in arr.ravel())
    return f"static const float {name}[{arr.size}] = {{{flat}}};\n"


def export_header(model, path, metrics):
    W1,b1,W2,b2,Wc,bc,Wm,bm = [p.astype(np.float64) for p in model.P]
    acc = metrics["validation"]["accuracy"]
    n_train = metrics["samples_trained"]
    hdr = f"""#pragma once
// FloodGuard AI - ML model exported for ESP32 (MLP neural network).
// Architecture: 12 engineered features -> 32 -> 32 (ReLU) ->
//   3-class softmax (SAFE/WATCH/DANGER) + minutes-to-critical head.
// Trained on {n_train:,} physics-based SYNTHETIC samples (streamed,
// seed {SEED}) for the 30x20 cm scale model. This is simulation data,
// NOT field/real flood data. Held-out synthetic accuracy: {acc:.4f}.
// Thresholds are configurable demo values, not certified safety limits.
// Risk classes: 0 = SAFE, 1 = WATCH, 2 = DANGER.
#include <math.h>

#define FLOODGUARD_ML_SAMPLES_TRAINED {n_train}LL
#define FLOODGUARD_ML_SYNTHETIC_ACCURACY {acc:.4f}f
static const char* FLOODGUARD_ML_MODEL_NAME = "MLP 12-32-32 (ReLU, softmax)";

"""
    hdr += c_array("FG_W1", W1) + c_array("FG_B1", b1)
    hdr += c_array("FG_W2", W2) + c_array("FG_B2", b2)
    hdr += c_array("FG_WC", Wc) + c_array("FG_BC", bc)
    hdr += c_array("FG_WM", Wm) + c_array("FG_BM", bm)
    hdr += r'''
// Core inference: fills prob[3] (SAFE/WATCH/DANGER, sums to 1)
// and returns predicted minutes to critical level (0..60).
inline float floodGuardMlInfer(float level, float rate, float rain,
                               float block, float drain, float prob[3]) {
  float eta = (rate > 0.01f) ? (10.0f - level) / (rate > 0.01f ? rate : 0.01f) : 60.0f;
  if (eta < 0.0f) eta = 0.0f; if (eta > 60.0f) eta = 60.0f;
  float inflow = rain * 0.031f;
  float rc = rate; if (rc < -2.0f) rc = -2.0f; if (rc > 5.0f) rc = 5.0f;
  float head = (10.0f - level) / 10.0f;
  if (head < -0.2f) head = -0.2f; if (head > 1.0f) head = 1.0f;
  float net = inflow - drain;
  if (net < -2.5f) net = -2.5f; if (net > 3.5f) net = 3.5f;
  float lvlFrac = level / 10.0f;
  if (lvlFrac < 0.0f) lvlFrac = 0.0f; if (lvlFrac > 1.0f) lvlFrac = 1.0f;
  float f[12] = {level / 12.0f, rc / 5.0f, rain / 110.0f, block / 100.0f,
                 drain / 2.5f, (level / 12.0f) * (level / 12.0f), head,
                 eta / 60.0f, logf(1.0f + eta) / logf(61.0f), inflow / 3.5f,
                 net / 3.5f, sqrtf(lvlFrac)};
  float h1[32], h2[32];
  for (int j = 0; j < 32; j++) {
    float s = FG_B1[j];
    for (int i = 0; i < 12; i++) s += f[i] * FG_W1[i * 32 + j];
    h1[j] = s > 0.0f ? s : 0.0f;
  }
  for (int j = 0; j < 32; j++) {
    float s = FG_B2[j];
    for (int i = 0; i < 32; i++) s += h1[i] * FG_W2[i * 32 + j];
    h2[j] = s > 0.0f ? s : 0.0f;
  }
  float logits[3], mx = -1e30f;
  for (int c = 0; c < 3; c++) {
    float s = FG_BC[c];
    for (int i = 0; i < 32; i++) s += h2[i] * FG_WC[i * 3 + c];
    logits[c] = s; if (s > mx) mx = s;
  }
  float sum = 0.0f;
  for (int c = 0; c < 3; c++) { prob[c] = expf(logits[c] - mx); sum += prob[c]; }
  for (int c = 0; c < 3; c++) prob[c] /= sum;
  float mt = FG_BM[0];
  for (int i = 0; i < 32; i++) mt += h2[i] * FG_WM[i];
  if (mt < 0.0f) mt = 0.0f; if (mt > 1.2f) mt = 1.2f;
  float minutes = expf(mt * logf(61.0f)) - 1.0f;
  if (minutes < 0.0f) minutes = 0.0f; if (minutes > 60.0f) minutes = 60.0f;
  return minutes;
}

inline int predictFloodRiskClass(float waterLevelCm, float rateOfRiseCmMin,
                                 float rainIntensityMmHr, float drainBlockagePct,
                                 float drainFlowLMin) {
  float prob[3];
  floodGuardMlInfer(waterLevelCm, rateOfRiseCmMin, rainIntensityMmHr,
                    drainBlockagePct, drainFlowLMin, prob);
  int best = 0;
  if (prob[1] > prob[best]) best = 1;
  if (prob[2] > prob[best]) best = 2;
  return best;
}

inline float predictMinutesToCritical(float waterLevelCm, float rateOfRiseCmMin,
                                      float rainIntensityMmHr, float drainBlockagePct,
                                      float drainFlowLMin) {
  float prob[3];
  return floodGuardMlInfer(waterLevelCm, rateOfRiseCmMin, rainIntensityMmHr,
                           drainBlockagePct, drainFlowLMin, prob);
}

// New: class probabilities + confidence (probability of predicted class).
inline float predictFloodRiskProbabilities(float waterLevelCm, float rateOfRiseCmMin,
                                           float rainIntensityMmHr, float drainBlockagePct,
                                           float drainFlowLMin, float probOut[3]) {
  floodGuardMlInfer(waterLevelCm, rateOfRiseCmMin, rainIntensityMmHr,
                    drainBlockagePct, drainFlowLMin, probOut);
  float conf = probOut[0];
  if (probOut[1] > conf) conf = probOut[1];
  if (probOut[2] > conf) conf = probOut[2];
  return conf;
}

inline const char* floodRiskName(int riskClass) {
  if (riskClass == 2) return "DANGER";
  if (riskClass == 1) return "WATCH";
  return "SAFE";
}
'''
    path.write_text(hdr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=100_000_000)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--out-header", default=str(HERE / "esp32_model_candidate.h"))
    ap.add_argument("--out-metrics", default=str(HERE / "metrics_mlp.json"))
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    model = MLP(np.random.default_rng(SEED + 1))
    trained = 0; t0 = time.time(); last_log = 0
    while trained < args.samples:
        n = min(args.batch, args.samples - trained)
        X, y, minutes = generate_batch(rng, n)
        frac = trained / args.samples
        lr = 0.01 * (0.15 + 0.85 * 0.5 * (1 + np.cos(np.pi * frac)))  # cosine decay
        loss, acc = model.train_batch(X, y, minutes, lr)
        trained += n
        if trained - last_log >= 5_000_000 or trained == args.samples:
            last_log = trained
            print(f"trained {trained:,}/{args.samples:,} loss={loss:.4f} "
                  f"batch_acc={acc:.4f} elapsed={time.time()-t0:.0f}s", flush=True)

    val_rng = np.random.default_rng(SEED + 999)   # separate held-out stream
    validation = evaluate(model, val_rng, n=200_000)
    metrics = {
        "model": "MLP 12-32-32 ReLU, softmax 3-class + minutes head (pure numpy, Adam)",
        "samples_trained": int(trained),
        "training_mode": "streamed batches, dataset never stored",
        "batch_size": args.batch,
        "seed": SEED,
        "training_seconds": round(time.time() - t0, 1),
        "data_note": "Physics-based SYNTHETIC scale-model data (same generator as "
                     "train_model.py). Not field/real flood data; accuracy below is "
                     "on held-out synthetic data only, not real-world accuracy.",
        "validation": validation,
    }
    Path(args.out_metrics).write_text(json.dumps(metrics, indent=2))
    np.savez(HERE / "mlp_weights.npz", *[p for p in model.P])
    export_header(model, Path(args.out_header), metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
