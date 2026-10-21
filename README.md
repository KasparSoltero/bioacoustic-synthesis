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

Trained models are published on Hugging Face and listed in
`src/bioacoustic_synthesis/models.toml`, which pins the exact revision each
package release uses.

```bash
pip install "bioacoustic-synthesis[models]"
```

```python
from bioacoustic_synthesis.models import Isolator, available_models

iso = Isolator.load()                        # downloads and caches the pinned isolator
for det in iso.detect("recording.wav"):      # det.mask, det.box, det.score, det.t0_s, det.t1_s
    ...
```

`available_models()` lists what the installed release knows about;
`download_model(name, revision=...)` fetches weights without loading them. Model
licences are listed in `models.toml` and on each model card; the isolator is
under an interim draft licence (CC BY 4.0 plus a commitment to honour
Ngāi Tahu withdrawal requests; see its `LICENSE.md`).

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
block is absent or lists fewer than two microphones.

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

## Licence

GNU GPLv3