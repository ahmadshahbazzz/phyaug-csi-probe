# Can a PhyAug-style physics model close the cross-user gap in Wi-Fi CSI activity recognition?

Small probe (3 Dec 2026) on CSI-HAR (7 activities, 3 users, 420 recordings, 52 subcarriers),
using the same loader, leave-one-user-out protocol, TinyCNN32 and Random Forest as the
IEEE Access 2026 ESP32 study (github.com/ahmadshahbazzz/esp32-csi-har-frontier).
3 held-out users x 3 seeds; every method is tested on the same 100 windows per user/seed.

PhyAug (Luo, Yan, Song, Tan, IPSN 2021) fits a first-principles model of the domain shift
(e.g. a microphone's frequency response) from a few unlabeled target samples and uses it to
transform source training data. Two analogues for a new person in Wi-Fi CSI were tried, each
fitted from k UNLABELED windows of the held-out user:

1. **Channel response:** per-subcarrier multiplicative gain g(f) = target / source mean amplitude.
2. **Motion tempo:** time-scaling by the ratio of dominant motion frequencies.

## Results (accuracy on the held-out user, mean +/- std over 9 runs)

| Method | TinyCNN32 | Random Forest |
|---|---|---|
| Leave-one-user-out baseline | 60.3 +/- 5.3 | 58.6 +/- 6.1 |
| Random smooth gains (control, no target info) | 62.6 +/- 3.4 | 56.7 +/- 7.3 |
| Channel-response model, k = 5 / 10 / 40 unlabeled | 61.8 / 62.8 / 63.1 | 59.4 / 57.4 / 58.6 |
| Per-subcarrier alignment, no retraining, k = 5 / 10 / 40 | 55.6 / 56.1 / 60.2 | 46.1 / 46.1 / 48.0 |
| Random time warps (control) | 61.9 +/- 4.7 | 58.7 +/- 6.5 |
| Motion-tempo model, k = 5 / 10 / 40 unlabeled | 61.6 / 62.0 / 61.6 | 57.2 / 56.3 / 58.4 |
| k = 5 / 10 / 40 **labeled** windows (reference) | 62.6 / 65.7 / **82.2** | 60.4 / 64.3 / **74.7** |

Diagnostics (5-fold CV, RF, chance: user 33.3%, activity 14.3%):
- Which user? from static per-subcarrier profile: 40.2%; from motion dynamics: 48.8%.
- Which activity? from static per-subcarrier profile: 86.4%; from motion dynamics: 86.0%.
- Estimated tempo ratios between users: 0.955 to 1.047.

## Observations (facts only)
- Neither unlabeled, domain-level physics model beats its random control by more than noise.
- 40 labeled windows recover about 22 points (TinyCNN32).
- Users are hard to tell apart from either global statistic; tempo differs by under 5%.
- The static per-subcarrier profile carries activity information (86%), and removing it
  (alignment) lowers accuracy.

Limits: 3 users, one dataset (Raspberry Pi + Nexmon CSI), amplitude only, simple shift models.

Data: CSI-HAR (Kaggle `sayakghorai34/csi-har-dataset`, Fard Moshiri et al. 2021).
Requirements: numpy<2, scikit-learn, torch (CPU is fine, ~6 + 4 min).
Run: `python probe.py <CSI-HAR-Dataset dir> out` then `python probe2.py <dir> out`.
Raw numbers: `out/results.json`, `out/results2.json`.
