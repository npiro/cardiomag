# cardiomag

**Live viewer:** https://npiro.github.io/cardiomag/ (interactive, runs in the browser; ~12 MB)

Cardiac magnetic-field modelling and anomaly detection:

- **Physics**: primary cardiac current `J = −σᵢ∇Vₘ` on tetrahedral heart meshes and the magnetic field at
  any sensor array (exact element-wise Biot–Savart, assembled as a linear map `B = W·Vₘ`).
- **Simulated hearts**: an anisotropic eikonal solver on the tetrahedra (exact local updates; matches the
  reference atrial simulations to 0.01-0.23 ms) generating healthy and abnormal activation on real
  anatomies: four atrial patient models and the Strocchi healthy / heart-failure ventricle cohorts. It
  compiles a small C kernel on first use (about 12 s per whole-heart beat). The earlier solver, shortest
  paths on the mesh edges, is ~3x faster but ~20 % slow in strongly anisotropic ventricular muscle; it
  remains available with `CARDIOMAG_EIKONAL=graph` (or `eikonal="graph"` on a simulator).
  `scripts/validate_eikonal.py` compares the two solvers.
- **Measured data**: PTB 49-channel SQUID and Kiel 36-position OPM recordings (healthy volunteers).
- **Viewer**: a single self-contained HTML file showing currents, simulated and measured fields, with a
  movable virtual sensor array whose signals you can export. Anomalies are pinned where they are (3D heart,
  field map, reconstructed currents), and any abnormal beat can be shown side by side with its healthy
  counterpart.
- **ML**: dataset generation, PyTorch datasets, pluggable models, a trainer that runs on CUDA, MPS or CPU,
  and recipes for remote GPUs.

```
raw datasets ──► io/ (meshes, MCG recordings) ──► sim/ (eikonal + scenarios) ──► physics/ (B = W·Vm)
                                                                                   │
           viewer/cardiomag_viewer.html ◄── viz/ ◄────────────────────────────────┤
                                                                                   ▼
     runs/<name>/ ◄── ml/train.py ◄── data/dataset.py (noise, augment) ◄── data/generate.py (shards)
```

## Quick start

```bash
environment/setup_env.sh                 # .venv with PyTorch (MPS on Apple silicon, CPU otherwise)
source .venv/bin/activate
pytest -q                                # physics, simulator, ML smoke tests
cardiomag-generate --config configs/datasets/atrial_ptb49.yaml       # -> data/atrial_ptb49
cardiomag-train --config configs/train/atrial_cnn.yaml               # -> runs/atrial_cnn
cardiomag-viewer --out viewer/cardiomag_viewer.html                  # standalone HTML
```

Raw data are looked up in `$CARDIOMAG_DATA` (default: `../cardiac-mcg-data`, the folder created by the
download step). Parsed meshes are cached in `.cache/`.

| Dataset | Used for | Folder under `$CARDIOMAG_DATA` |
|---|---|---|
| Biatrial ECG-calibrated models, Zenodo 17143584 (S1–S4) | atrial simulations, torso/chest | `zenodo_17143584_biatrial/` |
| Strocchi healthy four-chamber meshes, Zenodo 4590294 (01–20) | healthy ventricles | `zenodo_4590294_strocchi_healthy/` |
| Strocchi heart-failure meshes, Zenodo 3890034 (01–24; 01–02 downloaded) | heart-failure ventricles | `zenodo_3890034_strocchi_hf/` |
| PTB reference dataset (Koch et al. 2011) | measured healthy MCG, calibration | `ptb_koch2011/` |
| Kiel Cardio OPM database (PhysioNet) | measured healthy MCG | `kiel_cardio/` |

## Simulated conditions

| Kind | Class | What is simulated |
|---|---|---|
| atria | `healthy` | sinus-node activation; CV, timing and placement jitter |
| atria | `slow_patch` | fibrotic patch (r 10–20 mm) with conduction velocity × 0.2–0.4 |
| atria | `ia_block` | interatrial block: Bachmann's bundle connections removed |
| atria | `ectopic` | ectopic focus in the LA or RA instead of the sinus node |
| ventricles | `normal` | calibrated rule-based Purkinje system: Durrer LV breakthrough sites + RV site, fast endocardial layer to near the base |
| ventricles | `lbbb` / `rbbb` | left / right bundle branch block |
| ventricles | `scar` | non-conducting, non-current-generating LV region (r 15–25 mm) |
| ventricles | heart-failure anatomy | Strocchi HF meshes with normal or LBBB conduction (anomalous by anatomy) |

The binary target `anomaly` is 1 for every non-healthy class and for heart-failure anatomies. Splits are by
heart, so no anatomy appears in two splits. Signals are stored noise-free; sensor noise (white + 1/f,
fT/√Hz) is added on the fly by the dataset.

Physics and calibration notes:
- **Conductivity.** σᵢ is uniform with fibre anisotropy from the conduction velocities. The effective
  scale K_cal = 0.33 is calibrated against the measured PTB P-wave over four patient models (see
  `cardiomag/physics/leadfield.py`).
- **Field component.** Every component is exact for a flat (half-space) chest, volume currents
  included (`leadfield.dipole_kernel`); currents pointing straight out of the chest are silent.
- **Ventricles.** The Strocchi meshes have no torso, so the chest is a flat half-space 2 cm in front of
  the heart, in a canonical anatomical orientation with ±6° jitter. The conduction system
  (`cardiomag/sim/purkinje.py`) was calibrated automatically against 12-lead ECG norms, Durrer's
  activation timing and the measured PTB maps (`sim/calibrate_conduction.py`, checked with
  `sim/conduction_check.py`; recalibrated on the tetrahedral solver in 2026-12): on 20 healthy hearts the
  normal QRS (median 67 ms) is in range in 18, the QRS axis and the upright T wave in all, V1 rS in 19 and
  V6 R-dominant in all; the precordial transition is late (V5). LBBB / RBBB QRS is ≈140 / ≈132 ms.
- **Repolarisation.** It is not modelled. Windows are 170 ms (P-wave) and 210 ms (QRS) from onset.
- **Torso and double-layer source (2026-12).** `physics/bem.py` is a boundary-element volume conductor
  (vertex collocation, linear potentials, analytic solid angles; magnetic field by the Geselowitz formula)
  that returns lead fields for magnetometers along any direction and for ECG electrodes; it matches the
  analytic sphere solutions to ~0.1 % (potential) and 0.1-0.4 % (B, Sarvas, also for nested shells)
  (`tests/test_bem.py`). `physics/thorax.py` builds a synthetic torso (super-ellipsoid) with two lungs
  around a heart (0.2 / 0.04 S/m; no blood cavities yet). `physics/edl.py` adds ECGSIM's equivalent double
  layer source (strength k·σ·Vm on the closed myocardial surfaces, k = 0.4 i.e. 40 mV), exactly equivalent to
  `-σ grad Vm` with isotropic σ; with fibre anisotropy the two differ, which is what an EDL model cannot
  represent. `scripts/edl_compare.py` compares half-space vs torso and EDL vs volumetric anisotropic sources
  on one simulated beat (outputs in `runs/edl_compare/`). On healthy hearts 01-03 (and 01 with LBBB) the
  torso barely changes the Bz maps (correlation 0.96-0.99 with the half-space; T peak 16-29 % lower), but the
  source model does: the EDL and cardiomag's anisotropic source correlate 0.71-0.93 (R peak) and 0.75-0.90
  (T peak), and the EDL T wave is about half as large. The best isotropic (EDL-representable) fit leaves
  65-80 % of the Bz and 50-76 % of the ECG signal unexplained. cardiomag treats the heart's bulk conductivity as
  isotropic with a 6:1 anisotropic intracellular current, i.e. very unequal intra-/extracellular anisotropy
  ratios; the EDL assumes equal ratios; real myocardium lies in between, so this is a bound, not a measurement.
  The synthetic torso is the weak point: V1-V3 come out 4-10 mV (no blood cavities, chest wall 2 cm).
  Against the measured healthy MCG (`scripts/edl_vs_measured.py`, hearts 01-04, each model registered on its
  own with axis flips and polarity free) the map correlations do not separate the models (R+T+P sum: PTB
  2.00 / 2.04 / 2.02 for flat chest / torso / EDL; Kiel 1.26 / 1.30 / 1.13, the EDL only with inverted
  polarity). The amplitude ratios do: measured T/R is 0.26 (PTB) and 0.07-0.43 (Kiel, median 0.34); the
  flat-chest model gives 0.54-0.86, the torso 0.32-0.70, the EDL 0.18-0.35. Measured P/R is 0.049 (PTB) and
  0.017-0.164 (Kiel); the EDL gives 0.08-0.17, cardiomag 0.014-0.043. The uncalibrated EDL R peak on PTB is
  47-62 pT (measured 94 pT). Caveat: the conduction and repolarisation parameters, and the Kiel sign
  conventions, were fitted with cardiomag's source, which favours it.

## Publishing the viewer

The viewer is one self-contained HTML file. GitHub Pages serves the latest build from the `gh-pages`
branch. CI cannot build it, because the build needs the raw datasets, so publish a local build:

```bash
cardiomag-viewer --out viewer/cardiomag_viewer.html
scripts/publish_pages.sh viewer/cardiomag_viewer.html
```

## Signal spectra, your sensor noise and averaging time

The viewer's **Spectral density and SNR** card plots the amplitude spectral density of the simulated
signals (fT/√Hz, as a continuous recording at a chosen heart rate) against the white noise of the noise
slider or a **measured noise spectrum** loaded from a CSV (`frequency_Hz, asd_fT_per_rtHz`, one or more
ASD columns; read in the browser only). For the P wave, QRS, T wave and whole beat it gives the
single-beat peak and matched-filter SNR and the number of beats (and minutes) to average for a target
SNR, for the highlighted sensor and the best sensor. The same formulas are in `cardiomag.physics.snr`:

```python
from cardiomag.physics import snr
f, X = snr.beat_spectrum(x_fT, dt_s)                         # one beat -> one-sided transform
r = snr.feature_snr(x_fT, dt_s, (i0, i1), snr.FEATURE_BANDS["QRS"], lambda f: asd_noise(f))
n = snr.beats_needed(r["snr_mf"], target=5); minutes = snr.averaging_time_s(n, hr_bpm=60) / 60
```

## Sensor noise: manual or measured, in every algorithm

`cardiomag/physics/noise.py` gives the ML anomaly detectors, the inverse solvers and the viewer the same sensor
noise in physical units: a manual white level or a **measured noise spectrum** (CSV `frequency_Hz,
asd_fT_per_rtHz`, as in the viewer), optionally averaged over N beats (`@N`). It is independent per sensor and
coloured in time like the real noise.

```bash
cardiomag-train --config configs/train/whole_cnn.yaml --noise data/rb87_opm_ms1l_asd.csv@100   # train under it
cardiomag-eval  --run runs/whole_cnn --noise data/rb87_opm_ms1l_asd.csv@100                     # re-test a trained detector
cardiomag-inverse-bench --noise 0.005,15fT,data/rb87_opm_ms1l_asd.csv@100 ...                  # reconstructions
```

In a config, `data.noise:` takes `20` (fT/sqrt(Hz)), `noise.csv`, `noise.csv@16` or
`{csv: noise.csv, column: median, beats: 16}`; it replaces `noise_fT_rtHz` and the acquisition model's
SNR-matched noise, and is never added to measured recordings. `cardiomag-eval --noise` writes
`results_<tag>.json` / `scores_<split>_<tag>.csv` next to the originals. In the viewer, the Inverse tab's
*Sensor array* panel offers relative, white (fT/sqrt(Hz)) or measured noise for the in-browser
reconstructions, and the anomaly note reports how many beats the anomaly's field change needs to be detected
under the Spectral density card's noise.

## Training on your own model

Any `torch.nn.Module` with the constructor `Model(n_sensors, n_times, n_outputs, **kwargs)` plugs in:

```yaml
model:
  target: "my_package.models:MyTransformer"   # importable path
  kwargs: {depth: 4}
```

Set the class attribute `task = "reconstruct"` for unsupervised models: they train on healthy samples
only, and the anomaly score is the reconstruction error. Classifiers use `task = "classify"` (the
default). Override any config value from the command line, e.g.
`cardiomag-train --config ... --set optim.epochs=10 data.noise_fT_rtHz=50 device=cpu`.

Each run writes `runs/<name>/` containing `config.yaml`, `metrics.csv`, `best.pt`, `results.json` and
per-sample `scores_*.csv`. `results.json` reports on the test split (held-out hearts) and the **real**
split, which holds measured healthy recordings on the same layout and checks for false positives:
- AUROC;
- the detection rate per class at a threshold of the 95th percentile of healthy validation scores;
- for classifiers, the confusion matrix.

## Inverse problem: reconstructing the currents

`cardiomag.inverse` reconstructs the cardiac current field from the array's field and scores the result
against the simulated currents.

```bash
cardiomag-inverse-data --out data/inverse/whole_grid64 --hearts 01-20 --beats 2   # ~10 min, 4 workers
cardiomag-inverse-bench --data data/inverse/whole_grid64 --out runs/inverse/bench  # trains + evaluates
cardiomag-inverse-bench --out runs/inverse/bench --figures-only                    # redraw tables/figures
cardiomag-inverse-arrays --bench runs/inverse/bench --out runs/inverse/arrays    # array-agnostic nets + array sweep
cardiomag-inverse-export --bench runs/inverse/bench --out viewer/inv                # reconstructions for the viewer
cardiomag-inverse-export --anomaly-only --out viewer/inv                            # only (re)write the anomaly pins
python -m cardiomag.inverse.onnx_export --bench runs/inverse/bench --out viewer/inv/nets   # nets for the browser
```

**Setup:**
- **Sources:** current dipoles on a fixed 10 mm grid in the body frame, restricted to the heart's voxels.
- **Ground truth:** the simulation's element dipoles, summed per voxel.
- **Sensor data:** computed from the full tetrahedral model, not from the grid, so no method is tested
  on its own forward model.
- **Split:** hearts 01–12 train, 13–16 validation, 17–20 test.

**Methods:**
- **Physics-based** (`inverse/solvers.py`, `inverse/modelfit.py`):
  - MNE, depth-weighted MNE, LORETA and sLORETA;
  - LCMV beamformer;
  - group-sparse L21 (FISTA) and a moving equivalent current dipole;
  - model-based inversion, which fits the electrophysiological simulator itself to the data and also
    returns a posterior over scenarios.
- **ML** (`inverse/nets.py`, PyTorch):
  - a direct MLP;
  - the same MLP with a physics-informed data-consistency loss;
  - wMNE followed by a 3D U-Net (learned post-processing);
  - an unrolled learned proximal-gradient network that applies each heart's forward operator at every step.

**Metrics** (`inverse/metrics.py`):
- field error and correlation on the chest-parallel components, including at 20 mm and 40 mm scales;
- energy-centroid and peak localisation error, and spatial dispersion;
- heart-vector angle and per-chamber energy correlation;
- activation-time mapping error;
- per-phase (P, QRS, T) errors.

The equations and the results are in the viewer's **Model & methods** tab. The **Inverse** tab plays back
the true and reconstructed currents for every test heart, scenario and method side by side; its data
(`viewer/inv/`, about 75 MB, 2.4 MB per beat) is loaded on demand, so it works on GitHub Pages or any web
server but not in the single-file claude.ai artifact. Its *Sensor array* panel recomputes the inverse for
an array you choose, in the browser: MNE, wMNE, LORETA and sLORETA are ported to JavaScript, and the
physics-informed networks run as ONNX graphs (ONNX Runtime Web, WebGPU or WebAssembly). `mne_unet_ra` and
`unrolled_ra` are the same networks trained on random arrays (4-12 x 4-12 sensors, 10-40 mm pitch,
5-40 mm standoff), which is what makes them usable on other arrays; `onnx` and `onnxruntime` are only
needed for the export.

## Where the anomaly is: pins and side-by-side comparison

Each simulated beat carries its anomaly's ground truth from the simulator (`cardiomag/sim/anomaly.py`): the
scar or slow-conduction sphere, the ectopic focus, the Bachmann's bundle sites (interatrial block), the
bundle-branch breakthrough that a block removes, the AV node (AV block), or the whole ventricles (long QT),
with the time window in which it acts. The viewer pins it on the 3D heart (voltage and current views), on the
field map (projected onto the sensor plane, with its depth), and on the true and reconstructed currents of
the Inverse tab, and shades the window on the charts. **side by side with** (header) shows another beat of the
same kind, by default the healthy beat of the same anatomy, next to the selected one with one camera and one
colour scale; the field map can also show the difference between the two, and the sensor that changes most
is ringed. In the Inverse tab, **compare with the normal beat** adds the same heart's normal beat (true and
reconstructed) underneath.

Inverse datasets made before the descriptors were stored get them with `--anomaly-only`, which replays the
simulator's random draws (they do not depend on the eikonal solution) and checks the result against the stored
activation times (scar voxels never activate; the ectopic focus is the earliest atrial voxel).

## 12-lead ECG

`cardiomag.physics.ecg` turns the same current dipoles into a standard 12-lead pseudo-ECG: potentials
in a homogeneous medium (sigma 0.2 S/m) at 3D torso positions (V1-V4 on the chest, V5/V6 on the
anterior / mid-axillary lines, limb electrodes at the shoulders and left hip), V1-V6 against Wilson's
central terminal. The viewer shows it for every simulated source. A single dipole's frontal axis is
recovered within ~17 deg (tests/test_ecg.py).

```python
from cardiomag.physics import ecg
L = ecg.ecg12(m, centres, heart.skin_fn)      # m (T, V, 3) dipoles in A m -> {"I": ..., "V6": ...} in mV
```

With the calibrated conduction system the normal ECG has a physiological axis, an upright T wave and
the normal V1/V6 pattern; the remaining deviations are listed in the viewer's Model & methods tab
(sections 4 and 14).

## Remote GPUs

- **SkyPilot** (RunPod, Lambda, AWS, GCP, Azure…): `sky launch -c cardiomag remote/skypilot.yaml --env CONFIG=configs/train/ventricular_cnn.yaml`.
- **Any SSH box**: `remote/run_ssh.sh user@host configs/train/ventricular_cnn.yaml`, then `remote/run_ssh.sh user@host --fetch`.
- **Docker**: `docker build -f environment/Dockerfile -t cardiomag .` and `docker run --gpus all -v $PWD/data:/work/data -v $PWD/runs:/work/runs cardiomag cardiomag-train --config ...`.

Generated datasets (`data/`, tens of MB) are uploaded. The raw downloads are not; generate locally first.

## Troubleshooting

`ModuleNotFoundError: No module named 'cardiomag'` on macOS: when the repo is in an iCloud-synced folder,
macOS can mark the venv's `.pth` files as hidden, and Python ≥ 3.12 then ignores them. Run
`chflags nohidden .venv/lib/python*/site-packages/*.pth`, or create the venv outside the synced folder
(`UV_PROJECT_ENVIRONMENT=~/venvs/cardiomag`). Running from the repo root with `python -m cardiomag...`
always works.

## Layout

```
cardiomag/io        meshes (openCARP, VTK, EnSight), heart loaders + body frames, PTB/Kiel MCG
cardiomag/physics   conductivity, lead fields (B = W·Vm), sensor arrays, noise
cardiomag/sim       eikonal solver, action-potential template, healthy/abnormal scenarios
cardiomag/data      dataset generation (shards), PyTorch dataset
cardiomag/ml        model registry + built-ins (cnn1d, resnet1d, conv_ae), trainer, metrics
cardiomag/inverse   source grid, physics + learned inverse solvers, model-based inversion, metrics, benchmark
cardiomag/viz       standalone HTML viewer builder + template
configs/            datasets/*.yaml, train/*.yaml
environment/        setup_env.sh, Dockerfile
remote/             skypilot.yaml, run_ssh.sh
tests/              pytest + headless viewer check (tests/js)
```

## License

The code is released under the [MIT License](LICENSE). The datasets it reads are **not** part of this
repository and keep their own licences: the Zenodo heart models are CC BY 4.0, the PTB reference
dataset is CC BY 2.0 and the Kiel Cardio Database is CC BY-SA 4.0. Material derived from them, such as
the built viewer, must credit those sources; the viewer's credits section does this.
