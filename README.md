# bioacoustic-synthesis

Builds synthetic soundscapes by mixing isolated vocalisations into field-recorded
backgrounds at controlled signal-to-noise ratios. Because every source signal is
known before it is mixed, each placement carries an analytically derived label —
presence, time span, time-frequency box, and time-frequency mask — with no hand
annotation.

## Install

```bash
pip install bioacoustic-synthesis
```

## Models

Trained models are listed in `src/bioacoustic_synthesis/models.toml`, which will
pin the exact Hugging Face revision each package release uses. No model is
publicly released yet, so the list is empty; you can still run a model you have
been given as a local folder.

```bash
pip install "bioacoustic-synthesis[models]"
```

```python
from bioacoustic_synthesis.models import Isolator

iso = Isolator.load("/path/to/bioacoustic-isolator-v1")
for det in iso.detect("recording.wav"):      # det.mask, det.box, det.score, det.t0_s, det.t1_s
    ...
```

Once models are published, `Isolator.load()` with no path will download and
cache the pinned one, `available_models()` lists what the installed release
knows about, and `download_model(name, revision=...)` fetches weights without
loading them.

## Quick start

```bash
bioacoustic-synthesis -c config.yaml
```

Useful flags: `-i` reviews each generated soundscape interactively, `-n` caps the
number of source files used per class, and `-s` fixes the RNG seed. Omit `-s` and
a seed is drawn at random and written into the output's `generation_config.yaml`,
so any run can be reproduced after the fact.

## Input

Three folders of audio, all pointed at from the config. Formats: `.wav`, `.flac`,
`.mp3`.

**Positives** — *isolated* vocalisations, one subfolder per class. The subfolder
name becomes the class label. Each clip should contain the target call and as
little else as possible, since everything in the clip is placed into the mix and
counted as signal when the SNR is set.

```
vocalisations/
├── petroica_australis/
│   ├── clip_001.wav
│   └── clip_002.wav
└── prosthemadera_novaeseelandiae/
    └── clip_003.wav
```

**Negatives** — isolated contaminants: rain, wind gusts, machinery, handling
noise, anything that a detector should learn to reject. These are placed like
vocalisations, at a comparable SNR, and generate no labels.

**Backgrounds** — clean ambience carrying none of the positive classes, since any
call present here becomes an unlabelled positive in the output. Each file must be
**longer than `length_seconds`** so a window can be cropped from it; shorter files
are reassigned to the negatives pool. Background diversity is the single largest
influence on how well a detector trained on the result generalises, so favour many
distinct recordings over long ones.

**Short or uneven backgrounds.** Verified noise is often only a second or two
between calls. Set `synthesis.background_mixing.enabled: true` and every
background file is kept whatever its length (down to `min_clip_s`). Each
soundscape's background is then composed: a uniformly random seed clip, plus its
nearest neighbours in spectral-profile space (mean and spread of log band
energies, compared by cosine similarity) until their combined duration reaches
`min_total_s` (default: `length_seconds`). The clips are looped or cropped to the
window and summed with power weights, an interpolation between neighbouring
noises. `provenance.csv` lists every clip mixed into each background.

Optionally, a `tags.csv` in a positives or negatives folder with a `filename`
column attaches arbitrary metadata to each record.

## Configuration

Everything is driven by one YAML file. See `config.example.yaml`:

## Output

Written to `<output>/artificial_dataset/`:

| Path | Contents |
| --- | --- |
| `sound_files/` | the mixed soundscape, 16-bit PCM WAV |
| `images/` | the rendered spectrogram, 640×640 JPEG, PCEN-normalised, log-frequency |
| `labels/` | class ids present in the soundscape, space separated |
| `presence/` | 1000-bin boolean array over the window, `.npy` |
| `box_labels/` | time-frequency boxes in YOLO format |
| `unetplusplus_masks/` | paired PNGs — image, per-instance mask, per-class mask |
| `provenance.csv` | every placement: source file, species, sample range, SNR |
| `species_value_map.csv` | class id to label |
| `dataset.yaml` | class map for YOLO training |
| `generation_config.yaml` | the config used, plus the seeds and limits the run applied |
| `example/` | the first three soundscapes as audio and annotated figures |

Each placement is labelled at four levels of detail, all derived from the same
source signal:

| | | | |
| :---: | :---: | :---: | :---: |
| ![Presence](https://raw.githubusercontent.com/KasparSoltero/bioacoustic-synthesis/main/docs/images/01_presence.png) | ![Time span](https://raw.githubusercontent.com/KasparSoltero/bioacoustic-synthesis/main/docs/images/02_timespan.png) | ![Time-frequency box](https://raw.githubusercontent.com/KasparSoltero/bioacoustic-synthesis/main/docs/images/03_tf_box.png) | ![Time-frequency mask](https://raw.githubusercontent.com/KasparSoltero/bioacoustic-synthesis/main/docs/images/04_tf_mask.png) |
| Presence | Time span | Time-frequency box | Time-frequency mask |

The mask is the primary label. It marks every spectrogram pixel where the
isolated source sits at least `mask_threshold_db` above the noise floor measured
at that placement, so it follows the call's actual structure rather than a
rectangle around it. The box is the mask's extent, and the time span and presence
labels are progressive reductions of the same measurement. A placement whose mask
is smaller than `minimum_mask_area_px` is discarded and redrawn, which keeps the
faintest events out of the labels rather than labelling something invisible. (With
several microphones the rule applies at the nearest one; see below.)

Setting `generate_raw_dataset: true` produces a second, parallel dataset from
unisolated source clips, for comparing what the isolation contributes.

## Multiple microphones

Adding a `localisation` block to the config simulates a source heard by several
microphones, for training localisation or multi-stream models. It is off when the
block is absent, or lists one microphone with neither source motion nor an
atmosphere (see below; with either, one microphone simulates a single recording
of a moving or distant source).

```yaml
localisation:
  mics: [[0, 0, 0], [30, 0, 0], [0, 40, 0]]   # metres; z = 0 if you are working in 2D
  source:
    mode: random          # or fixed, with position: [x, y, z]
    max_radius_m: 50      # disc around the microphones' centroid
    z: [0, 30]            # required: one height or a [min, max] range, any sign
  source_snr_db_range: [20, 90]
```

Each vocalisation is placed once, at a random position, and every microphone
hears it:

* **Arrival time.** The event is placed on the nearest microphone's timeline and
  the others receive it `(distance difference) / speed_of_sound` later. A source
  far from the array can push an event past a stream's window edge; that stream
  simply doesn't contain it.
* **Level.** `source_snr_db_range` is the SNR of a source **1 m** from a
  microphone, measured against that stream's own background in the same way as
  `snr_db_range`. Spherical spreading then subtracts `20·log10(distance in m)` at
  each microphone (distances under 1 m count as 1 m). Because of that loss the
  range needs to be much higher than `snr_db_range`: 20 to 90 dB is reasonable
  for birds, where 50 m costs 34 dB. A source's position and level are held
  across its repetitions.
* **Air absorption (optional).** Add an `atmosphere` block and the air also
  absorbs sound along each path beyond 1 m, by the ISO 9613-1 coefficient for
  the given temperature, relative humidity and pressure (defaults 20 °C, 70 %,
  101.325 kPa; `atmosphere: true` uses them). It is a zero-phase filter, so it
  changes the call's spectrum and level but not its arrival time. It matters
  little for most bird calls (0.02–0.05 dB/m at 4 kHz) and a lot for
  ultrasound: at 40 kHz it is 0.6–1.3 dB/m depending on the weather, so a bat
  call 20 m away loses another 11–21 dB. Each stream's `snr_db` is then
  measured after absorption, and `scene_events.csv` gains an `absorption_db`
  column.

  ```yaml
  localisation:
    atmosphere:
      temperature_c: 12
      relative_humidity: 85    # percent
      pressure_kpa: 101.325
  ```

  The speed of sound stays at `speed_of_sound` (343 m/s by default) unless you
  set `speed_of_sound: atmosphere`, which derives it from the same temperature,
  humidity and pressure (Cramer 1993: 331.5 m/s in dry air at 0 °C, 343.4 m/s at
  20 °C, about 0.6 m/s more per degree and up to 1 m/s more in humid air).
* **Moving sources (optional).** Add `motion` under `source` and the source flies
  in a straight line at constant velocity, through all its repetitions. Its
  `position` (or random draw) is where it is when its first call starts. Each
  microphone's copy is rendered sample by sample from the moving path: the delay
  changes during the call, the pitch shifts by Doppler (a 4 kHz call at 20 m/s
  is heard at 4242 Hz approaching and 3784 Hz receding), and spreading and
  absorption follow the distance at each moment. Delays are exact rather than
  rounded to whole samples. This also works with a single microphone. Off, it
  costs nothing; on, generation takes about 10 % longer.

  ```yaml
  localisation:
    source:
      mode: random
      max_radius_m: 30
      z: [2, 15]
      motion:
        speed_m_s: [3, 10]     # horizontal; number or [min, max]
        heading_deg: 45        # counter-clockwise from +x; omit for random
        climb_m_s: [-1, 1]     # vertical; number or [min, max]
        # velocity: [5, 0, 0]  # an explicit vector instead
  ```

  `scene_events.csv` then gains `vel_x`, `vel_y`, `vel_z`, `emit_start_s` and
  `arrival_s`: the source was at `src_x/y/z` when the call started at
  `emit_start_s` (scene seconds), and each microphone heard its first sample at
  `arrival_s`. Its position at any time is `src + vel * (t - emit_start_s)`.
  With one microphone the dataset keeps the ordinary single-stream layout, with
  `scene_events.csv` and `localisation.yaml` beside it.
* **Backgrounds.** Each microphone has its own background and its own negatives,
  but the backgrounds are similar: the first is a random clip, and each other
  seed is drawn from the `background_spread` clips nearest it in spectral-profile
  space (this uses the same profile as `background_mixing`, which is optional).
* **Labels are per stream.** A placement is accepted or rejected where it is
  loudest (the nearest microphone). Every other microphone then gets the audio
  regardless, but only gets a label if its mask reaches `minimum_mask_area_px`
  there, so a faint far-away stream can hold an audible, unlabelled call.

Output is one ordinary dataset per microphone, `mic_0/`, `mic_1/`, ... each laid out
as above, where the same soundscape index is the same scene at every microphone.
Alongside them, `localisation.yaml` records the geometry and `scene_events.csv`
holds the ground truth: for every event and microphone the source position,
distance, delay in samples, SNR, start sample, and whether the call is `present`,
`weak` (audible but unlabelled) or `absent` (outside that window, or outside that
background's band).

### Rendering one scene directly

`generate_dataset` draws many random scenes. To hear one scene you have fully
specified (for an interactive tool, a test, or a figure), describe it in YAML
or JSON and render it with no catalog, backgrounds or SNR placement:

```yaml
duration_s: 10
sample_rate: 48000              # default for every microphone
atmosphere: {temperature_c: 12, relative_humidity: 85}   # optional
# speed_of_sound: 343           # optional; default from the atmosphere, else 343
seed: 0                         # self-noise
mics:
  - {name: A, position: [0, 0, 1]}
  - {name: B, position: [30, 0, 1], sample_rate: 16000, gain_db: -6, noise_db: -70}
sources:
  - name: sweep
    position: [10, 15, 3]       # at t = 0
    velocity: [2, 0, 0]         # m/s, optional
    level_db: 0                 # peak 1 m from the source, dB re full scale
    start_s: 0.5
    repeat_s: 2.5               # optional; count: limits the repetitions
    signal: {type: sweep, f0_hz: 6000, f1_hz: 1500, duration_s: 2}
```

```bash
bioacoustic-synthesis render-scene scene.yaml -o out/
```

This writes `mic_<i>.wav` (32-bit float, at each microphone's own rate) and
`truth.json`: the speed of sound used, and for every emission the source
position when it started, its start and end times, and per microphone when its
first and last samples arrive and the path length. From Python:
`render_scene(Scene.from_dict(raw))` in `bioacoustic_synthesis.scene` returns the
arrays and the same ground truth.

Rendering is the moving-source path above for every source (exact fractional
delays, Doppler, spreading and absorption at the distance at emission). Signals
(`bioacoustic_synthesis.signals`) are generated at each microphone's rate with
peak 1:

* `{type: sweep, f0_hz, f1_hz, duration_s, shape: linear | log}`
* `{type: tone, freq_hz, duration_s}`
* `{type: click, duration_ms}`: a short broadband click
* `{type: noise, duration_s, low_hz, high_hz}`: white or band-limited noise
* `{type: file, path, normalise: true}`: an isolated call, mixed to mono and
  resampled (relative paths are relative to the scene file)

### Localisation demo

An interactive page for getting a feel for the multi-microphone simulation:
drag a source and two to four microphones around a map, set the source level,
height and call, and hear and see what each microphone records. Every change
runs the real pipeline for one call.

```bash
git clone https://github.com/KasparSoltero/bioacoustic-synthesis
cd bioacoustic-synthesis
pip install -e .
python demos/localisation/server.py        # opens http://127.0.0.1:8765
```

The demos live in `demos/` in the repository and are not part of the installed
package. With no arguments the localisation demo generates a few synthetic calls and backgrounds, so
it runs without any data. Pass `-c config.yaml` to use the vocalisations and
backgrounds from your own config instead (its `localisation` block is replaced by
the positions on the page). You can also upload your own clips (wav, flac, ogg or
mp3) from the page; they should be isolated calls, since anything else in the file
is mixed in with the call. Uploads last until the demo stops. `-p` sets the port and `--no-browser` skips opening
a tab.

## Licence

GNU GPLv3