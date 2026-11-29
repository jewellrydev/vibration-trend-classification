# Vibration Trend Classification and Onset Estimation

Reads an irregularly sampled vibration series and classifies its trend —
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data` — estimating the onset time of any change.

The program separates low inactive (floor) readings from active readings,
applies the brief's data-sufficiency rules (fewer than 15 active readings,
an active span under 14 days, or a short unconfirmed departure at the very
end), then detects the change point on the log-amplitudes with a cumulative
mean-shift scan and a binned-median spike scan, ignoring isolated glitches,
restart transients, and recurring cycles or operating levels.

## Run

```
python3 main.py
```

`main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`).
Each file holds one JSON object with equal-length `timestamps` and
`values` arrays. For each case it writes the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`) with one JSON line:
`{"label": ..., "onset_time": ...}` — `onset_time` is a number of elapsed
days for a change, otherwise `null`.

Python 3.13, standard library only, deterministic.
