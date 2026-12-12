# MATLAB + Python Time-Series Condition Monitoring Lab

Sensor time-series condition monitoring for engine-adjacent equipment:
synthetic exhaust-temperature / intake-pressure / vibration signals with
injected, labelled fault patterns, windowed feature extraction, and
baseline anomaly detection with rule-based fault classification.

## Problem

Condition monitoring of emissions-reduction and rotating equipment needs
analytical functions that turn raw sensor streams into a fault call:
healthy, thermal drift (fouling/cooling degradation), pressure spikes
(valve sticking), bearing wear (rising vibration energy + tonal
component), or a stuck sensor. This lab builds that pipeline end to end
on synthetic data with known ground truth, so detection quality is
measurable.

## Approach

1. **Signal generation** (`generate_segment`) — healthy operating point
   (420 °C, 210 kPa, 2.2 mm/s) with a slow load cycle and sensor noise;
   faults injected as a +38 °C ramp, Gaussian pressure transients, a
   vibration energy ramp with a 3 Hz tone, or a frozen channel.
2. **Feature extraction** (`window_features`) — per 10 s window (100
   samples @ 10 Hz): mean, std, RMS, peak-to-peak, least-squares slope,
   dominant FFT frequency.
3. **Detection + classification** (`classify_segment`) — baseline
   z-scores fitted on healthy windows only; anomaly at |z| > 6, fault
   type from the signature (which channel, drift vs spike vs energy
   rise vs frozen).

## Implementations

- `matlab/` — `generate_segment.m`, `window_features.m`,
  `classify_segment.m`, `run_demo.m`, written in MATLAB syntax.
- `python/condition_monitor.py` — executable mirror of the same
  algorithms and thresholds, with hold-out evaluation.
- `tests/` — 10 unit tests (generation, feature correctness incl.
  slope/FFT recovery, per-fault classification, hold-out accuracy).

## Results (Python mirror, synthetic hold-out)

40 fresh windows per class, baseline fitted on separate healthy seeds:
**100% accuracy, 100% recall on every class** (`results/evaluation.json`).
The injected faults are well separated by construction, so this verifies
the pipeline and signatures — it is not a claim about real plant data.

Run: `python3 -m unittest discover -s tests` and
`python3 python/condition_monitor.py`.

## Honest scope

- Synthetic data only; no real engine/plant data, no production use.
- The `.m` files are authored in MATLAB syntax and mirror the tested
  Python logic, but were **not executed in MATLAB** (no MATLAB/Octave in
  the build environment) — logic verified via the Python mirror, 10/10
  tests passing.
- Thresholds are hand-set from the baseline distribution, not learned;
  a production version would need real labelled failures and drift
  handling.
