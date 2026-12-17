import os
import sys
import csv
import random
import shutil
import yaml
import copy
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

from bioacoustic_synthesis.config import load_config
from bioacoustic_synthesis.io import save_audio
from bioacoustic_synthesis.catalog import Catalog
from bioacoustic_synthesis.synthesis import SoundscapeSynthesiser
from bioacoustic_synthesis.spectrogram import Spectrogram
from bioacoustic_synthesis.spectrogram import spec_to_pil
from bioacoustic_synthesis.annotations import merge_boxes_by_class
from bioacoustic_synthesis.visualisation import plot_spectrogram
from bioacoustic_synthesis.interactive import review_sample

def _resize_id_map(arr, size):
    """
    Downsamples an integer id map so thin structures survive.

    NEAREST drops rows outright: a 1-2 bin harmonic ridge in a 1025-row
    spectrogram becomes dashed or vanishes at 640, while the paired image is
    resized with Lanczos and keeps its energy. That target is unlearnable, and
    it caps mask IoU at values no model can exceed. Each id is instead resized
    as its own binary layer with BOX (area) averaging and kept wherever any
    source pixel contributed, composited in ascending id order to preserve the
    later-overwrites-earlier semantics of the native-resolution mask.

    COVERAGE is the tunable: 0 keeps any partial pixel (recall-preserving, and
    slightly dilates thin structures); 128 keeps majority-covered pixels only.
    """
    COVERAGE = 0
    arr = np.ascontiguousarray(arr)
    out = np.zeros((size, size), dtype=np.uint8)
    for value in np.unique(arr):
        if value == 0:
            continue
        layer = Image.fromarray((arr == value).astype(np.uint8) * 255, 'L')
        layer = layer.resize((size, size), Image.Resampling.BOX)
        out[np.asarray(layer) > COVERAGE] = int(value)
    return Image.fromarray(out, 'L')

def generate_dataset(config_path='config.yaml', limit_per_class=None,
                     interactive=False, sample_seed=None, seed=None, progress=None):
    """`progress(done, total)`, if given, is called after each soundscape."""
    print("=== Soundscape Dataset Generation ===")
    
    # 1. Load Configuration
    try:
        config = load_config(config_path)
    except Exception as e:
        print(f"[Error] Failed to load config: {e}")
        sys.exit(1)

    runs = [("artificial_dataset", False)]
    if getattr(config.output, 'generate_raw_dataset', False):
        runs.append(("artificial_dataset_raw", True))

    for out_dir_name, is_raw in runs:
        print(f"\n=== Starting Run: {out_dir_name} ===")
        _generate_single_run(config, config_path, out_dir_name, is_raw,
                             limit_per_class, interactive, sample_seed, seed, progress)

class _StreamWriter:
    """Writes one microphone's dataset: audio, spectrogram, labels, provenance."""

    def __init__(self, out_dir: Path, config, config_path):
        self.out_dir, self.config, self.config_path = out_dir, config, config_path
        self.example_dir = out_dir / "example"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.example_dir.mkdir(parents=True, exist_ok=True)
        out_dir = self.out_dir

        # No train/val split: source clips recur across soundscapes, so a
        # soundscape-level split cannot produce held-out independence. Independence
        # is a property of the source partition (two configs over disjoint source
        # folders), and downstream training picks whatever split it wants.
        if config.output.include_audio:
            (out_dir / "sound_files").mkdir(parents=True, exist_ok=True)
        if config.output.include_spectrogram:
            (out_dir / "images").mkdir(parents=True, exist_ok=True)
        if config.output.include_boxes:
            (out_dir / "box_labels").mkdir(parents=True, exist_ok=True)
        if config.output.include_presence:
            (out_dir / "presence").mkdir(parents=True, exist_ok=True)
        if config.output.include_simple_labels:
            (out_dir / "labels").mkdir(parents=True, exist_ok=True)
        if config.output.include_masks:
            (out_dir / "unetplusplus_masks/images").mkdir(parents=True, exist_ok=True)
            (out_dir / "unetplusplus_masks/masks").mkdir(parents=True, exist_ok=True)
            (out_dir / "unetplusplus_masks/labels").mkdir(parents=True, exist_ok=True)


        # Per-placement provenance. Makes any post-hoc source split independently
        # verifiable rather than merely asserted, and is flushed each iteration so a
        # crashed run still leaves a usable record.
        self.prov_file = open(out_dir / "provenance.csv", 'w', newline='')
        self.prov = csv.writer(self.prov_file)
        self.prov.writerow(['soundscape', 'kind', 'instance_id', 'source', 'species',
                       'start_sample', 'end_sample', 'snr_db'])

    def write(self, idx, n_soundscapes, mixed_waveform, annotations, bg_record, negatives, review=False):
        """Save one soundscape. Returns 'quit' if an interactive review asked to stop."""
        config, config_path = self.config, self.config_path
        out_dir, example_dir = self.out_dir, self.example_dir

        # A composed background lists every clip mixed into it.
        for comp, _ in getattr(bg_record, 'components', None) or [(bg_record, 1.0)]:
            self.prov.writerow([idx, 'background', '', comp.path, '', '', '', ''])
        for neg in negatives:
            self.prov.writerow([idx, 'negative', '', neg.path, '', '', '', ''])

        # 5. Save Outputs

        # Audio
        if config.output.include_audio:
            wav_path = out_dir / f"sound_files/{idx}.wav"
            save_audio(wav_path, mixed_waveform.tensor, mixed_waveform.sample_rate)

        # Spectrogram Processing
        spec = Spectrogram(mixed_waveform.tensor, mixed_waveform.sample_rate,
                           n_fft=config.spectrogram.n_fft,
                           hop_length=config.spectrogram.hop_length,
                           win_length=config.spectrogram.win_length,
                           log_base=config.spectrogram.log_base)
        spec.to_real(power=2.0)
        spec.to_logscale()

        if review:
            action = review_sample(mixed_waveform, spec, annotations, idx, n_soundscapes)
            if action == 'quit':
                print("[Interactive] Quit requested — stopping pipeline.")
                return 'quit'

        if idx < 3:
            # Save example audio
            save_audio(example_dir / f"example_{idx}.wav", mixed_waveform.tensor, mixed_waveform.sample_rate)

            # Save raw spectrogram
            fig, ax = plt.subplots(figsize=(10, 4))
            plot_spectrogram(spec, ax=ax, show=False, db_scale=True, cmap='dusk')
            fig.savefig(example_dir / f"example_{idx}_raw.png", bbox_inches='tight', dpi=150)
            plt.close(fig)

            # Save labeled spectrogram
            fig, ax = plt.subplots(figsize=(10, 4))
            plot_spectrogram(spec, ax=ax, show=False, db_scale=True, cmap='dusk', annotations=annotations)
            fig.savefig(example_dir / f"example_{idx}_labels.png", bbox_inches='tight', dpi=150)
            plt.close(fig)

        img = None
        if config.output.include_spectrogram or config.output.include_masks:
            img = spec_to_pil(spec.values.cpu(), resize=(640, 640), iscomplex=False, 
                              normalise='power_to_PCEN', color_mode=config.output.color_mode)

            if config.output.include_spectrogram:
                img_path = out_dir / f"images/{idx}.jpg"
                img.save(str(img_path), quality=95)

        # Boxes, Masks, Presence, and Simple Labels Processing
        if config.output.include_boxes or config.output.include_masks or config.output.include_presence or config.output.include_simple_labels:
            original_height = spec.n_fft // 2 + 1
            height = spec.values.shape[1]
            width = spec.values.shape[2]

            total_samples = mixed_waveform.tensor.shape[1]
            instance_mask = np.zeros((height, width), dtype=np.uint8)
            species_mask = np.zeros((height, width), dtype=np.uint8)
            presence_array = np.zeros(1000, dtype=np.bool_) if config.output.include_presence else None

            def mark_presence(start_samp, end_samp):
                if start_samp >= total_samples: return
                end_samp = min(end_samp, total_samples)
                if end_samp > start_samp:
                    c_start = min(999, int((start_samp / total_samples) * 1000))
                    c_end = min(999, int(((end_samp - 1) / total_samples) * 1000))
                    presence_array[c_start:c_end + 1] = True

            boxes = []
            classes = []

            log_base = config.spectrogram.log_base
            log_scale = np.logspace(0, 1, num=height, base=log_base) - 1
            log_scale_indices = np.clip(log_scale * (original_height - 1) / (log_base - 1), 0, original_height - 1).astype(int)

            instance_id = 1
            for ann in annotations:
                record = ann.get('record')
                if not record: continue
                class_id = record.class_id

                t_min = ann.get('start_sample', 0) // spec.hop_length
                ann_mask = ann.get('mask')
                ann_box = ann.get('box')

                if ann_mask is not None:
                    warped_mask = ann_mask[log_scale_indices, :]
                    t_max = min(t_min + warped_mask.shape[1], width)
                    w_len = t_max - t_min

                    active_pixels = warped_mask[:, :w_len] > 0

                    instance_mask[:, t_min:t_max][active_pixels] = instance_id
                    species_mask[:, t_min:t_max][active_pixels] = class_id + 1
                    ann['instance_id'] = instance_id
                    instance_id += 1

                if presence_array is not None:
                    if ann_mask is not None:
                        active_frames = ann_mask.max(axis=0) > 0
                        active_indices = np.where(active_frames)[0]
                        for frame_idx in active_indices:
                            s_start = ann['start_sample'] + frame_idx * spec.hop_length
                            s_end = s_start + spec.hop_length
                            mark_presence(s_start, s_end)
                    else:
                        s_start = ann.get('start_sample', 0)
                        s_end = ann.get('end_sample', s_start)
                        mark_presence(s_start, s_end)

                if ann_box:
                    _, _, f_min_linear, f_max_linear = ann_box

                    rel_f_min = f_min_linear / (original_height - 1)
                    rel_f_max = f_max_linear / (original_height - 1)

                    log_f_min = np.log(rel_f_min * (log_base - 1) + 1) / np.log(log_base)
                    log_f_max = np.log(rel_f_max * (log_base - 1) + 1) / np.log(log_base)

                    x_min = np.clip(ann_box[0] / width, 0, 1)
                    x_max = np.clip(ann_box[1] / width, 0, 1)
                    y_min = np.clip(log_f_min, 0, 1)
                    y_max = np.clip(log_f_max, 0, 1)

                    boxes.append([x_min, x_max, y_min, y_max])
                    classes.append(class_id)

            # Save Bounding Boxes (YOLO Format)
            if config.output.include_boxes:
                yolo_boxes = []
                if boxes:
                    merged_boxes, merged_classes = merge_boxes_by_class(boxes, classes, iou_threshold=0.1, ios_threshold=0.4, format='xxyy')
                    for box, cls in zip(merged_boxes, merged_classes):
                        x_min, x_max, y_min, y_max = box

                        x_c = np.clip((x_min + x_max) / 2, 0, 1)
                        w = np.clip(x_max - x_min, 0, 1)
                        y_c = np.clip(1.0 - (y_min + y_max) / 2, 0, 1) # YOLO reverses y
                        h = np.clip(y_max - y_min, 0, 1)

                        yolo_boxes.append(f"{cls} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")

                box_path = out_dir / f"box_labels/{idx}.txt"
                with open(box_path, 'w') as f:
                    f.write("\n".join(yolo_boxes) + "\n")

            # Save 1D Presence Array (.npy)
            if config.output.include_presence and presence_array is not None:
                presence_path = out_dir / f"presence/{idx}.npy"
                np.save(str(presence_path), presence_array)

            # Save Simple Labels
            if config.output.include_simple_labels:
                simple_classes = set()
                for ann in annotations:
                    rec = ann.get('record')
                    if rec and rec.class_id is not None:
                        simple_classes.add(rec.class_id)
                labels_path = out_dir / f"labels/{idx}.txt"
                with open(labels_path, 'w') as f:
                    f.write(" ".join(str(c) for c in sorted(simple_classes)) + "\n")

            # Save U-Net++ Masks
            if config.output.include_masks and img is not None:
                i_img = _resize_id_map(np.flipud(instance_mask), 640)
                s_img = _resize_id_map(np.flipud(species_mask), 640)

                unet_root = out_dir / "unetplusplus_masks"
                img.save(unet_root / f"images/{idx}.png", format='PNG')
                i_img.save(unet_root / f"masks/{idx}.png", format='PNG')
                s_img.save(unet_root / f"labels/{idx}.png", format='PNG')

                if not (unet_root / "generation_params.yaml").exists():
                    shutil.copy(config_path, unet_root / "generation_params.yaml")

        # Written after compositing so instance_id is known — this is the
        # join key the COCO exporter uses to attach SNR to each annotation.
        for ann in annotations:
            rec = ann['record']
            self.prov.writerow([idx, 'positive', ann.get('instance_id', ''),
                           rec.path, rec.label,
                           ann.get('start_sample', ''), ann.get('end_sample', ''),
                           f"{ann.get('snr_db', float('nan')):.2f}"])
        self.prov_file.flush()

    def close(self, catalog):
        self.prov_file.close()
        # species_value_map.csv
        with open(self.out_dir / 'species_value_map.csv', 'w') as f:
            for key, value in catalog.species_map.items():
                f.write(f"{value},{key}\n")

        # dataset.yaml for YOLO training
        names_map = {str(v): k for k, v in catalog.species_map.items()}
        yaml_data = {
            'path': '.',
            'nc': len(names_map),
            'names': names_map,
            # Both point at the full set — the synthesiser writes no split. Override
            # these downstream, partitioning by source clip via provenance.csv.
            'train': 'images',
            'val': 'images'
        }
        with open(self.out_dir / 'dataset.yaml', 'w') as f:
            yaml.dump(yaml_data, f, sort_keys=False)





def _generate_single_run(base_config, config_path, out_dir_name, is_raw,
                         limit_per_class, interactive=False, sample_seed=None, seed=None,
                         progress=None):
    config = copy.deepcopy(base_config)
    
    if is_raw:
        config.output.include_boxes = False
        config.output.include_masks = False
        config.output.include_presence = False

    # 2. Init Catalog
    try:
        catalog = Catalog(config, limit_per_class=limit_per_class, use_raw_vocalisations=is_raw, sample_seed=sample_seed)
    except Exception as e:
        print(f"[Error] Failed to load catalog: {e}")
        return
        
    if config.output.include_classes:
        missing = [cls for cls in config.output.include_classes if cls not in catalog.species_map]
        if missing:
            print(f"[Warning] Requested species in include_classes not found in catalog: {', '.join(missing)}")
        
    if not catalog.positives:
        print(f"[Warning] No positives found for {out_dir_name}. Skipping.")
        return

    # 3. Init Synthesiser
    bioacoustic_synthesis = SoundscapeSynthesiser(config)

    # 4. Prepare Directories
    out_dir = Path(config.paths.output) / out_dir_name
    if config.output.overwrite and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy(config_path, out_dir / "generation_config.yaml")
    # Provenance for the run, appended rather than merged so the copied config
    # stays byte-identical to the one that was passed in.
    with open(out_dir / "generation_config.yaml", 'a') as f:
        f.write(f"\n# --- run provenance (appended by dataset.py) ---\n")
        f.write(f"seed: {seed}\n")
        f.write(f"sample_seed: {sample_seed}\n")
        f.write(f"limit_per_class: {limit_per_class}\n")
    
    # One dataset per microphone: with localisation each lives in its own
    # mic_<k> folder and looks like an ordinary single-stream dataset; the same
    # soundscape index is the same scene heard at every microphone.
    multi = config.multi_stream
    n_streams = len(config.localisation.mics) if multi else 1
    writers = [_StreamWriter(out_dir / f"mic_{k}" if multi else out_dir, config, config_path)
               for k in range(n_streams)]
    events_file = events = None
    # Ground truth whenever a geometry is simulated, including one microphone
    # with source motion or an atmosphere (written beside the plain layout).
    geometry = config.localisation is not None
    if geometry:
        _write_localisation_manifest(out_dir, config)
        events_file = open(out_dir / "scene_events.csv", 'w', newline='')
        events = csv.writer(events_file)
        atmosphere = config.localisation.atmosphere is not None
        motion = config.localisation.source.motion is not None
        events.writerow(['soundscape', 'event', 'source', 'species', 'src_x', 'src_y', 'src_z',
                         'mic', 'status', 'note', 'distance_m', 'delay_samples', 'snr_db', 'start_sample']
                        + (['absorption_db'] if atmosphere else [])
                        + (['vel_x', 'vel_y', 'vel_z', 'emit_start_s', 'arrival_s'] if motion else []))

    n_soundscapes = config.synthesis.n_soundscapes

    print(f"\n[Dataset] Beginning synthesis loop ({n_soundscapes} iterations, {n_streams} stream(s))...")

    for idx in range(n_soundscapes):
        try:
            # Backgrounds: similar across microphones, independent negatives.
            if multi:
                bg_records = catalog.sample_backgrounds(n_streams, config.localisation.background_spread)
            else:
                bg_records = [catalog.sample_background()]

            negatives = []
            for _ in bg_records:
                n_negatives = random.randint(
                    config.synthesis.negative_overlay_range[0],
                    config.synthesis.negative_overlay_range[1],
                ) if catalog.negatives else 0
                negatives.append([catalog.sample_negative() for _ in range(n_negatives)])

            # Pass the full positives pool; synthesis.py manages sampling and retry logic
            scene = bioacoustic_synthesis.generate_streams(bg_records, negatives, catalog.positives, catalog)

            quit_requested = False
            for k, (stream, bg_record, negs, writer) in enumerate(zip(scene.streams, bg_records, negatives, writers)):
                print(f"[{idx+1}/{n_soundscapes}] Stream {k} complete for {bg_record.path.name} with "
                      f"{len(negs)} negatives and {len(stream.annotations)} positive annotations.")
                action = writer.write(idx, n_soundscapes, stream.waveform, stream.annotations,
                                      bg_record, negs, review=interactive and k == 0)
                if action == 'quit':
                    quit_requested = True
                    break
            if quit_requested:
                break

            if geometry:
                for e, event in enumerate(scene.events):
                    rec = event['record']
                    x, y, z = event['source_pos']
                    for m, info in enumerate(event['streams']):
                        events.writerow([idx, e, rec.path, rec.label, f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", m,
                                         info['status'], info['note'], f"{info['distance_m']:.3f}", info['delay_samples'],
                                         '' if info['snr_db'] is None else f"{info['snr_db']:.2f}",
                                         '' if info['start_sample'] is None else info['start_sample']]
                                        + ([('' if info.get('absorption_db') is None else f"{info['absorption_db']:.2f}")]
                                           if atmosphere else [])
                                        + ([f"{v:.3f}" for v in event['source_velocity']]
                                           + [f"{event['emit_start_s']:.6f}", f"{info['arrival_s']:.6f}"]
                                           if motion else []))
                events_file.flush()
            if progress:
                progress(idx + 1, n_soundscapes)

        except Exception as e:
            print(f"[Error] Synthesis failed on iteration {idx}: {e}")
            import traceback
            traceback.print_exc()
            break

    # 6. Post-Loop Manifest Writes
    print("\n[Dataset] Writing manifests...")
    for writer in writers:
        writer.close(catalog)
    if events_file:
        events_file.close()

    _print_dataset_summary(catalog, n_soundscapes)


def _write_localisation_manifest(out_dir: Path, config):
    loc = config.localisation
    manifest = {
        'streams': [f"mic_{k}" for k in range(len(loc.mics))],
        'mics_m': [list(m) for m in loc.mics],
        'speed_of_sound_m_s': loc.speed_of_sound,
        'sample_rate': config.synthesis.sample_rate,
        'source_snr_db_range_at_1m': list(loc.source_snr_db_range),
    }
    if loc.source.motion is not None:
        mo = loc.source.motion
        manifest['motion'] = ({'velocity_m_s': list(mo.velocity)} if mo.velocity is not None else
                              {'speed_m_s': list(mo.speed_m_s), 'heading_deg': mo.heading_deg,
                               'climb_m_s': list(mo.climb_m_s)})
        manifest['motion']['model'] = 'straight line at constant velocity, from src_x/y/z at emit_start_s'
    if loc.atmosphere is not None:
        manifest['atmosphere'] = {'model': 'ISO 9613-1', 'temperature_c': loc.atmosphere.temperature_c,
                                  'relative_humidity': loc.atmosphere.relative_humidity,
                                  'pressure_kpa': loc.atmosphere.pressure_kpa}
    with open(out_dir / 'localisation.yaml', 'w') as f:
        yaml.dump(manifest, f, sort_keys=False)


def _print_dataset_summary(catalog: 'Catalog', n_soundscapes: int):
    """Prints a terminal summary with ASCII bar chart of species proportions."""
    BAR_WIDTH = 40

    # class_counts starts at 1 per species (prior), so subtract to get actual plays
    plays = {s: max(0, count - 1) for s, count in catalog.class_counts.items()}
    total_plays = sum(plays.values())

    print("\n" + "=" * 60)
    print("  DATASET SUMMARY")
    print("=" * 60)
    print(f"  Soundscapes generated : {n_soundscapes}")
    print(f"  Total positive plays  : {total_plays}")
    print(f"  Species               : {len(plays)}")
    print("-" * 60)

    if total_plays > 0:
        sorted_plays = sorted(plays.items(), key=lambda x: x[1], reverse=True)
        label_w = max(len(s) for s in plays) + 2

        for species, count in sorted_plays:
            pct = count / total_plays
            filled = round(pct * BAR_WIDTH)
            bar = "█" * filled + "░" * (BAR_WIDTH - filled)
            print(f"  {species:<{label_w}} {bar}  {count:>5} ({pct * 100:5.1f}%)")
    else:
        print("  (no positive annotations recorded)")

    print("=" * 60 + "\n")

if __name__ == "__main__":
    generate_dataset()