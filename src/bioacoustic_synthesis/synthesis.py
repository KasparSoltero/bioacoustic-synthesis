import math
import random
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
from bioacoustic_synthesis.config import Config
from bioacoustic_synthesis.catalog import AudioRecord
from bioacoustic_synthesis.catalog import Catalog
from bioacoustic_synthesis.localisation import REFERENCE_DISTANCE_M, Geometry, Trajectory, absorb_varying
from bioacoustic_synthesis.waveform import Waveform
from bioacoustic_synthesis.spectrogram import Spectrogram
from bioacoustic_synthesis.visualisation import plot_spectrogram
from PIL import Image


@dataclass
class _Stream:
    """One microphone's mix while a scene is being built."""
    wf: Waveform
    bg_record: AudioRecord
    hp_hz: Optional[int]
    lp_hz: Optional[int]
    bp_hp_bin: int
    bp_lp_bin: int
    annotations: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class StreamResult:
    waveform: Waveform
    annotations: List[Dict[str, Any]]


@dataclass
class Scene:
    """Every microphone's finished stream, plus the ground truth of each event.

    events[k]['streams'][m] holds, for event k at microphone m: status
    ('present', 'weak' = audible but unlabelled, 'absent' = not rendered there:
    off the window, or out of that background's band), note, distance_m,
    delay_samples, snr_db, start_sample, absorption_db (atmospheric
    absorption in dB, None without an atmosphere) and arrival_s (moving
    sources: when the call's first sample reaches that microphone, in scene
    seconds; else None). A moving source's event also has source_velocity
    and emit_start_s, and its source_pos is where it was when that call
    started. Without a localisation config the geometry fields are None."""
    streams: List[StreamResult]
    events: List[Dict[str, Any]]


class SoundscapeSynthesiser:
    """Core logic for constructing the synthetic soundscape from waveforms."""

    def __init__(self, config: Config):
        self.config = config
        self.geometry = Geometry(config.localisation, config.synthesis.sample_rate) if config.localisation else None
        self.nyquist = config.synthesis.sample_rate // 2
        self.n_bins = config.spectrogram.n_fft // 2 + 1
        self.hz_per_bin = self.nyquist / (self.n_bins - 1)

    def _weighted_snr_gain(self, overlay_wf, mix_wf, start_sample,
                           hp_bin, lp_bin, snr_db):
        """
        Gain placing `overlay_wf` at `snr_db` against `mix_wf`, measured where the
        overlay actually has energy.

        Both powers are spectrogram powers under the same overlay-power weighting,
        so the ratio is dimensionless — invariant to n_fft, window length and
        window normalisation. An amplitude dBFS target is not, which is why the
        previous formulation could not be reported in dB.

        Returns (gain, weighted_noise_power, n_frames). gain is 0.0 when the
        overlay has no in-band energy.
        """
        kw = dict(n_fft=self.config.spectrogram.n_fft,
                  hop_length=self.config.spectrogram.hop_length,
                  win_length=self.config.spectrogram.win_length)
        o = Spectrogram(overlay_wf.tensor, overlay_wf.sample_rate, **kw).to_real(power=2.0).values
        m = Spectrogram(mix_wf.tensor, mix_wf.sample_rate, **kw).to_real(power=2.0).values

        start_frame = start_sample // self.config.spectrogram.hop_length
        n_frames = min(o.shape[-1], m.shape[-1] - start_frame)
        if n_frames <= 0:
            return 0.0, 1e-10, 0

        bins = slice(hp_bin, lp_bin + 1)
        o_bp = o[:, bins, :n_frames]
        m_bp = m[:, bins, start_frame:start_frame + n_frames]

        total = torch.sum(o_bp)
        if total <= 0:
            return 0.0, 1e-10, n_frames

        w_noise = (torch.sum(o_bp * m_bp) / total).item()
        w_sig = (torch.sum(o_bp * o_bp) / total).item()
        gain = math.sqrt((10 ** (snr_db / 10.0)) * w_noise / max(w_sig, 1e-20))
        return gain, w_noise, n_frames

    # --- Phase 1: background -------------------------------------------------

    def _make_stream(self, bg_record: AudioRecord) -> _Stream:
        """Background, synthetic noise and bandpass for one stream."""
        print(f"\n[Synthesis] Background: {bg_record.path.name}")

        # 1. Load and crop the background (or compose it from a noise pool)
        if hasattr(bg_record, 'render'):
            wf = bg_record.render(self.config.synthesis.sample_rate, self.config.synthesis.length_seconds)
            print(f"            Composed from {len(bg_record.components)} clip(s): "
                  + ", ".join(f"{r.path.name} ({w:.2f})" for r, w in bg_record.components))
        else:
            wf = Waveform.load(str(bg_record.path), target_sr=self.config.synthesis.sample_rate)
            wf.crop(self.config.synthesis.length_seconds)

        # 2. Pre-normalise to 0 dBFS to establish relative baseline
        wf.set_db(0.0)

        # 3. Add synthetic noise (before bandpass so noise outside the band is removed too)
        sn_config = self.config.synthesis.synthetic_noise
        added_noises = []
        for n_type, is_enabled in [('white', sn_config.white), ('pink', sn_config.pink), ('brown', sn_config.brown)]:
            if is_enabled and random.random() < sn_config.probability:
                db_target = random.uniform(sn_config.db_range[0], sn_config.db_range[1])
                wf.add_noise(n_type, 10 ** (db_target / 20.0))
                added_noises.append(f"{n_type} ({db_target:.1f} dB)")
        if added_noises:
            print(f"            Added synthetic noise: {', '.join(added_noises)}")

        # 4. Apply bandpass
        hp_hz = bg_record.highpass_hz if bg_record.highpass_hz > 0 else None
        lp_hz = bg_record.lowpass_hz or None
        if hp_hz or lp_hz:
            wf.bandpass(highpass_hz=hp_hz, lowpass_hz=lp_hz)
            print(f"Applied detected bandpass: HP={hp_hz}Hz LP={lp_hz}Hz")

        # STFT bin indices of the background's bandpass region, used when
        # placing positives to confine noise-power estimates and validate masks.
        bp_hp_bin = int(math.ceil((hp_hz or 0) / self.hz_per_bin))
        bp_lp_bin = min(int(math.floor((lp_hz or self.nyquist) / self.hz_per_bin)), self.n_bins - 1)

        # 5. Final normalisation
        wf.set_db(0.0)
        return _Stream(wf, bg_record, hp_hz, lp_hz, bp_hp_bin, bp_lp_bin)

    # --- Phase 2: negative/adversarial overlays -------------------------------

    def _add_negatives(self, st: _Stream, negatives: List[AudioRecord]):
        wf = st.wf
        for neg_record in negatives:
            neg_wf = Waveform.load(str(neg_record.path), target_sr=self.config.synthesis.sample_rate)
            bg_samples = wf.tensor.shape[1]
            neg_samples = neg_wf.tensor.shape[1]

            # Require at least 1 second of overlap, or the full file if it's shorter than 1 sec
            min_overlap = min(self.config.synthesis.sample_rate, neg_samples)

            # Calculate offset boundaries ensuring min_overlap logic applies whether longer or shorter than bg
            min_offset = min_overlap - neg_samples
            max_offset = bg_samples - min_overlap
            start_offset = random.randint(min_offset, max_offset)
            
            # Trim the overlay so any overhangs are sliced off, returns corrected >= 0 start sample
            actual_start_sample = neg_wf.trim_to_mix(start_offset, bg_samples)
            
            # Apply slow 0.5s sinusoidal smoothing on-off for negatives (treating them as transients)
            sine_fade_samples = int(0.5 * self.config.synthesis.sample_rate)
            neg_wf.sine_fade(sine_fade_samples)
            
            # Fade the negative overlay to avoid harsh cut-ins
            fade_samples = int((self.config.synthesis.edge_fade_ms / 1000.0) * self.config.synthesis.sample_rate)
            neg_wf.fade(fade_samples)

            # Same weighted-SNR definition as the positives, so a negative at a
            # given dB is as prominent as a positive at that dB — a fair adversary.
            snr_db = random.uniform(*self.config.synthesis.negative_snr_db_range)
            neg_lp_bin = min(st.bp_lp_bin, int(math.floor(neg_wf.original_nyquist / self.hz_per_bin)))
            gain, _, _ = self._weighted_snr_gain(
                neg_wf, wf, actual_start_sample, st.bp_hp_bin, neg_lp_bin, snr_db
            )
            if gain <= 0.0:
                print(f"            [Skip] negative {neg_record.path.name}: no in-band energy")
                continue
            neg_wf.tensor = neg_wf.tensor * gain
            wf.mix_with(neg_wf, start_sample=actual_start_sample)

            print(f"            Added negative: {neg_record.path.name} "
                  f"(SNR: {snr_db:+.1f} dB, gain {20 * math.log10(gain):+.1f} dB, "
                  f"Offset: {start_offset / self.config.synthesis.sample_rate:.2f}s)")

    # --- Phase 3: one positive placement at one stream ------------------------

    def _place(self, st: _Stream, orig_wf: Waveform, start_offset: int, snr_db: float,
               pos_record: AudioRecord, distance_m: Optional[float] = None) -> Dict[str, Any]:
        """Scale, filter and label `orig_wf` placed at `start_offset` in stream
        `st`, without mixing it in. status is 'ok', 'weak' (the mask is too small
        or there is no valid label geometry) or 'skip' (nothing usable lands in
        the window).

        distance_m (multi-microphone scenes) applies atmospheric absorption
        when the localisation config has an atmosphere: snr_db is then the level
        before absorption, and the returned snr_db the level after it."""
        cfg = self.config
        pos_wf = Waveform(orig_wf.tensor.clone(), orig_wf.sample_rate)
        pos_wf.original_nyquist = orig_wf.original_nyquist
        bg_samples = st.wf.tensor.shape[1]

        # 1. Trim to the window. Offsets are arbitrary at a stream that hears the
        #    source later than the nearest microphone, so this can come to nothing.
        if start_offset >= bg_samples or start_offset + pos_wf.tensor.shape[1] <= 0:
            return {'status': 'skip', 'reason': 'falls outside the window'}
        actual_start_sample = pos_wf.trim_to_mix(start_offset, bg_samples)
        if pos_wf.tensor.shape[1] < cfg.spectrogram.hop_length:
            return {'status': 'skip', 'reason': 'overlaps the window by less than one STFT hop'}

        # 2. Normalise positive to 0 dBFS to use as a spectral weighting mask. Doing this before BP so to not amplify an empty background region if BP cuts out the vocalisation.
        pos_wf.set_db(0.0)

        # 3. Apply background bandpass to the positive waveform BEFORE scaling.
        # Field recordings often have massive out-of-band energy (like low wind rumble).
        # If not removed here, the later in-band SNR scaling amplifies this invisible rumble.
        if st.hp_hz or st.lp_hz:
            pos_wf.bandpass(highpass_hz=st.hp_hz, lowpass_hz=st.lp_hz)

            # Check if the bandpass removed almost all energy (i.e. vocalisation was out of band)
            bp_rms = pos_wf._get_rms()
            if bp_rms == 0 or 20 * math.log10(bp_rms) < -15.0:
                bp_db = 20 * math.log10(bp_rms) if bp_rms > 0 else -float('inf')
                return {'status': 'skip', 'reason': f'energy dropped to {bp_db:.1f}dB after bandpass (out-of-band)'}

        # 4. Confine the SNR estimate to the background's bandpass region,
        #    capped at this source file's own original nyquist so upsampling
        #    aliases are not counted as signal.
        eff_lp_bin = min(st.bp_lp_bin, int(math.floor(pos_wf.original_nyquist / self.hz_per_bin)))

        # 5. Scale to the target SNR against the mix as it currently stands.
        gain, weighted_noise_power, min_f = self._weighted_snr_gain(
            pos_wf, st.wf, actual_start_sample, st.bp_hp_bin, eff_lp_bin, snr_db
        )
        if gain <= 0.0:
            return {'status': 'skip', 'reason': 'no in-band energy'}
        pos_wf.tensor = pos_wf.tensor * gain

        # 5b. Atmospheric absorption over this path (multi-microphone scenes
        #     with an atmosphere configured). Scaling came first, so snr_db stays
        #     the spreading-only level; the SNR is then re-measured after it.
        absorption_db = None
        if distance_m is not None and self.geometry is not None and self.geometry.cfg.atmosphere is not None:
            pos_wf.tensor = self.geometry.absorb(pos_wf.tensor, distance_m)
            g0, _, _ = self._weighted_snr_gain(pos_wf, st.wf, actual_start_sample, st.bp_hp_bin, eff_lp_bin, 0.0)
            new_snr = -20.0 * math.log10(g0) if g0 > 0.0 else -float('inf')
            absorption_db = snr_db - new_snr
            snr_db = new_snr

        return self._finish_placement(st, pos_wf, actual_start_sample, eff_lp_bin, weighted_noise_power, min_f,
                                      gain, snr_db, absorption_db, pos_record)

    def _place_moving(self, st: _Stream, orig_wf: Waveform, traj: Trajectory, mic_index: int, t_emit: float,
                      snr_1m_db: float, pos_record: AudioRecord) -> Dict[str, Any]:
        """As _place, for a moving source heard at microphone `mic_index`:
        the call, emitted from `traj` from scene time `t_emit`, is rendered
        with its changing delay and Doppler shift (localisation.render_moving),
        scaled to `snr_1m_db` as if 1 m away, then given spherical spreading
        and (with an atmosphere) absorption at each moment's distance. The
        returned snr_db is measured on the final copy; absorption_db is what
        absorption took off it."""
        cfg = self.config
        geo = self.geometry
        bg_samples = st.wf.tensor.shape[1]
        pos_wf = Waveform(orig_wf.tensor.clone(), orig_wf.sample_rate)
        pos_wf.original_nyquist = orig_wf.original_nyquist

        # 1. Normalise and bandpass the whole call (as _place does after trimming).
        pos_wf.set_db(0.0)
        if st.hp_hz or st.lp_hz:
            pos_wf.bandpass(highpass_hz=st.hp_hz, lowpass_hz=st.lp_hz)
            bp_rms = pos_wf._get_rms()
            if bp_rms == 0 or 20 * math.log10(bp_rms) < -15.0:
                bp_db = 20 * math.log10(bp_rms) if bp_rms > 0 else -float('inf')
                return {'status': 'skip', 'reason': f'energy dropped to {bp_db:.1f}dB after bandpass (out-of-band)'}

        # 2. Render what this microphone hears, then trim it to the window.
        y, n0, dist = geo.render_moving(pos_wf.tensor[0].double().numpy(), traj, mic_index, t_emit)
        if n0 >= bg_samples or n0 + len(y) <= 0:
            return {'status': 'skip', 'reason': 'falls outside the window'}
        unit = Waveform(torch.from_numpy(y[None]).to(orig_wf.tensor.dtype), orig_wf.sample_rate)
        unit.original_nyquist = orig_wf.original_nyquist
        trim_start = max(0, -n0)
        actual_start_sample = unit.trim_to_mix(n0, bg_samples)
        dist = dist[trim_start:trim_start + unit.tensor.shape[1]]
        if unit.tensor.shape[1] < cfg.spectrogram.hop_length:
            return {'status': 'skip', 'reason': 'overlaps the window by less than one STFT hop'}

        # 3. Scale as if 1 m away, then apply spreading per sample.
        eff_lp_bin = min(st.bp_lp_bin, int(math.floor(unit.original_nyquist / self.hz_per_bin)))
        gain, weighted_noise_power, min_f = self._weighted_snr_gain(
            unit, st.wf, actual_start_sample, st.bp_hp_bin, eff_lp_bin, snr_1m_db)
        if gain <= 0.0:
            return {'status': 'skip', 'reason': 'no in-band energy'}
        spread = REFERENCE_DISTANCE_M / np.maximum(dist, REFERENCE_DISTANCE_M)
        y = unit.tensor[0].double().numpy() * gain * spread

        def measured_snr(arr):
            w = Waveform(torch.from_numpy(arr[None]).to(orig_wf.tensor.dtype), orig_wf.sample_rate)
            g0, _, _ = self._weighted_snr_gain(w, st.wf, actual_start_sample, st.bp_hp_bin, eff_lp_bin, 0.0)
            return -20.0 * math.log10(g0) if g0 > 0.0 else -float('inf')

        # 4. Absorption at each moment's distance.
        snr_db, absorption_db = measured_snr(y), None
        if geo.cfg.atmosphere is not None:
            y = absorb_varying(y, cfg.synthesis.sample_rate, dist, geo.cfg.atmosphere)
            snr_abs = measured_snr(y)
            absorption_db, snr_db = snr_db - snr_abs, snr_abs
        pos_wf = Waveform(torch.from_numpy(y[None]).to(orig_wf.tensor.dtype), orig_wf.sample_rate)
        pos_wf.original_nyquist = orig_wf.original_nyquist
        return self._finish_placement(st, pos_wf, actual_start_sample, eff_lp_bin, weighted_noise_power, min_f,
                                      gain, snr_db, absorption_db, pos_record)

    def _finish_placement(self, st: _Stream, pos_wf: Waveform, actual_start_sample: int, eff_lp_bin: int,
                          weighted_noise_power: float, min_f: int, gain: float, snr_db: float,
                          absorption_db: Optional[float], pos_record: AudioRecord) -> Dict[str, Any]:
        """Edge fades, mask, box and the acceptance test for a scaled placement."""
        cfg = self.config
        start_frame = actual_start_sample // cfg.spectrogram.hop_length

        # Fade clip edges AFTER scaling to ensure any brickwall FFT ringing
        # from the earlier bandpass is cleanly tapered to exactly 0.0 at the boundaries.
        fade_samples = int((cfg.synthesis.edge_fade_ms / 1000.0) * cfg.synthesis.sample_rate)
        pos_wf.sine_fade(fade_samples)

        # 6. Compute mask and bounding box from the scaled and faded positive spectrogram
        final_pos_spec = Spectrogram(
            pos_wf.tensor, pos_wf.sample_rate,
            n_fft=cfg.spectrogram.n_fft,
            hop_length=cfg.spectrogram.hop_length,
            win_length=cfg.spectrogram.win_length,
        ).to_real(power=2.0).values

        threshold_power = weighted_noise_power * (10 ** (cfg.synthesis.mask_threshold_db / 10))

        box = None
        if cfg.output.include_boxes:
            freq_profile = final_pos_spec[0].max(dim=-1).values
            active_bins = torch.where(freq_profile > threshold_power)[0]
            active_bins = active_bins[(active_bins >= st.bp_hp_bin) & (active_bins <= eff_lp_bin)]
            if len(active_bins) > 0:
                box = [start_frame, start_frame + min_f, active_bins[0].item(), active_bins[-1].item()]

        # Computed unconditionally. The area test below is a PLACEMENT
        # ACCEPTANCE rule, not an output format: gating it on include_masks
        # meant the raw arm (which forces masks off) kept placements the
        # masked arm discarded — a confound sitting directly on R3's
        # masked-vs-raw comparison. Behaviour is unchanged wherever
        # include_masks is true, so R1's datasets remain reproducible.
        mask = (final_pos_spec[0] > threshold_power).byte().cpu().numpy()

        # Bandpass-simulate the mask: zero rows outside [bp_hp_bin, eff_lp_bin],
        # then resize to 640x640 and check surviving area against threshold.
        bp_mask = mask.copy()
        if st.bp_hp_bin > 0:
            bp_mask[:st.bp_hp_bin, :] = 0
        if eff_lp_bin < self.n_bins - 1:
            bp_mask[eff_lp_bin + 1:, :] = 0
        bp_mask_img = Image.fromarray(bp_mask, mode='L').resize((640, 640), Image.Resampling.NEAREST)
        surviving_px = np.count_nonzero(np.array(bp_mask_img))

        out = {'status': 'ok', 'reason': '', 'pos_wf': pos_wf, 'start': actual_start_sample,
               'gain': gain, 'snr_db': snr_db, 'absorption_db': absorption_db, 'box': box,
               'mask': bp_mask if cfg.output.include_masks else None}
        min_px = cfg.synthesis.minimum_mask_area_px
        is_ignored = pos_record.label in cfg.output.ignore_classes
        has_label = (box is not None) or (out['mask'] is not None) or \
            (not cfg.output.include_boxes and not cfg.output.include_masks)
        if surviving_px < min_px:
            out.update(status='weak', reason=f'mask area {surviving_px}px < {min_px}px after bandpass simulation')
        elif not has_label and not is_ignored:
            out.update(status='weak', reason='failed to generate valid label geometry')
        return out

    # --- Scene generation ------------------------------------------------------

    def generate(self, bg_record: AudioRecord, negatives: List[AudioRecord], positives: List[AudioRecord], catalog: Catalog) -> Tuple[Waveform, List[Dict[str, Any]]]:
        """Constructs one soundscape (a single microphone) containing a background, noise, negatives, and positives."""
        scene = self.generate_streams([bg_record], [negatives], positives, catalog)
        return scene.streams[0].waveform, scene.streams[0].annotations

    def generate_streams(self, bg_records: List[AudioRecord], negatives: List[List[AudioRecord]],
                         positives: List[AudioRecord], catalog: Catalog,
                         first_start: Optional[int] = None) -> Scene:
        """One soundscape heard by several microphones.

        Each stream gets its own background and negatives. Every positive is a
        single event: it is accepted or rejected where the signal is strongest (the
        nearest microphone), then committed to all streams, delayed by the
        difference in travel time and attenuated by spherical spreading. With no
        localisation geometry there is one stream and this is the plain pipeline.

        first_start, if given, fixes where each source's first call starts on
        the nearest microphone's timeline (in samples, clamped to the range a
        random placement could take) instead of drawing it at random."""
        cfg = self.config
        sr = cfg.synthesis.sample_rate
        geo = self.geometry
        if geo and len(bg_records) != len(geo.mics):
            raise ValueError(f"{len(bg_records)} backgrounds for {len(geo.mics)} microphones")

        streams = [self._make_stream(bg) for bg in bg_records]
        for st, negs in zip(streams, negatives):
            self._add_negatives(st, negs)

        events: List[Dict[str, Any]] = []

        # Total successful plays to reach (across all positives and repetitions).
        total_target = random.randint(*cfg.synthesis.positive_overlay_range)
        max_attempts = total_target * 10
        successful_plays = 0
        attempt = 0
        print(f"            Adding positives: target={total_target} plays (max attempts={max_attempts})...")

        # Cache loaded waveforms within this soundscape to avoid redundant disk reads
        _wf_cache: Dict[str, Waveform] = {}

        current_pos_record = None
        current_reps_target = 0
        current_reps_successful = 0
        current_last_end_sample = 0
        prop = None          # propagation of the current source to every microphone
        group_snr = None     # per-stream SNR of the current source
        source_snr = None
        ref = 0              # stream where the current event is judged
        moving = geo is not None and geo.moving
        velocity = None      # moving source: its velocity, and its path once its first call is placed
        traj = None
        t_emit = None

        bg_samples = streams[0].wf.tensor.shape[1]
        while successful_plays < total_target and attempt < max_attempts:
            attempt += 1

            if current_pos_record is None or current_reps_successful >= current_reps_target:
                species = catalog.sample_species()
                current_pos_record = catalog.sample_positive(species=species) if positives else None
                if current_pos_record is None:
                    break
                current_reps_target = max(1, random.randint(*cfg.synthesis.repetitions))
                current_reps_target = min(current_reps_target, total_target - successful_plays)
                current_reps_successful = 0
                current_last_end_sample = 0
                if geo:
                    # One bird: its position and level hold across repetitions.
                    prop = geo.propagate(geo.sample_source())
                    ref = prop.ref
                    source_snr = random.uniform(*cfg.localisation.source_snr_db_range)
                    group_snr = [source_snr - loss for loss in prop.loss_db]
                    if moving:
                        velocity = geo.sample_velocity()
                        traj = None

            pos_record = current_pos_record

            # Load (or reuse cached) source waveform
            cache_key = str(pos_record.path)
            if cache_key not in _wf_cache:
                _wf_cache[cache_key] = Waveform.load(cache_key, target_sr=sr)
            original_pos_wf = _wf_cache[cache_key]
            pos_samples = original_pos_wf.tensor.shape[1]

            # Place at an offset on the reference stream's timeline
            min_overlap = min(sr, pos_samples)
            if current_reps_successful == 0:
                lo, hi = min_overlap - pos_samples, bg_samples - min_overlap
                start_offset = random.randint(lo, hi) if first_start is None else min(max(first_start, lo), hi)
            else:
                spacing_s = random.uniform(*cfg.synthesis.repetitions_spacing_s)
                start_offset = current_last_end_sample + int(spacing_s * sr)

            # If the repetition falls outside the background (or doesn't meet min overlap),
            # abandon the remaining repetitions for this record.
            if start_offset > bg_samples - min_overlap:
                current_pos_record = None  # Force new record on next iteration
                continue

            if moving:
                # The call reaches the reference microphone at start_offset. The
                # path is anchored at the source's position when its first call
                # starts; later calls are emitted from wherever it has got to.
                if current_reps_successful == 0:
                    t_emit = start_offset / sr - float(prop.distances[ref]) / geo.cfg.speed_of_sound
                    traj = Trajectory(prop.position, velocity, t_emit)
                else:
                    t_emit = geo.emission_start(traj, ref, start_offset / sr)
                # level at 1 m per stream (group_snr carries spreading at the start position)
                snr_1m = [g + 20.0 * math.log10(max(float(d), REFERENCE_DISTANCE_M))
                          for g, d in zip(group_snr, prop.distances)]
                snr_ref = snr_1m[ref]     # for the log line: level at 1 m
                res_ref = self._place_moving(streams[ref], original_pos_wf, traj, ref, t_emit, snr_ref, pos_record)
            else:
                snr_ref = group_snr[ref] if geo else random.uniform(*cfg.synthesis.snr_db_range)
                res_ref = self._place(streams[ref], original_pos_wf, start_offset, snr_ref, pos_record,
                                      distance_m=float(prop.distances[ref]) if geo else None)
            if res_ref['status'] != 'ok':
                print(f"            [Skip] {pos_record.path.name}: {res_ref['reason']} (attempt {attempt})")
                current_pos_record = None
                continue

            # Accepted: every other stream hears the same event, later and quieter.
            results = {ref: res_ref}
            for m, st in enumerate(streams):
                if m != ref and moving:
                    results[m] = self._place_moving(st, original_pos_wf, traj, m, t_emit, snr_1m[m], pos_record)
                elif m != ref:
                    results[m] = self._place(st, original_pos_wf, start_offset + prop.delays[m],
                                             group_snr[m], pos_record, distance_m=float(prop.distances[m]))

            is_ignored = pos_record.label in cfg.output.ignore_classes
            event = {'play_idx': successful_plays, 'record': pos_record, 'source_pos': None,
                     'source_snr_db': source_snr, 'streams': []}
            arrival = None
            if moving:
                # Where the source is when this call starts, and when each
                # microphone hears its first sample (scene seconds).
                pos_now = traj.position(t_emit)
                dists = np.linalg.norm(geo.mics - pos_now, axis=1)
                arrival = t_emit + dists / geo.cfg.speed_of_sound
                delays = [int(round((a - arrival.min()) * sr)) for a in arrival]
                event['source_pos'] = tuple(float(v) for v in pos_now)
                event['source_velocity'] = tuple(float(v) for v in velocity)
                event['emit_start_s'] = float(t_emit)
            elif geo:
                dists, delays = prop.distances, prop.delays
                event['source_pos'] = tuple(float(v) for v in prop.position)
            for m, st in enumerate(streams):
                res = results[m]
                info = {'status': 'absent' if res['status'] == 'skip' else 'present' if res['status'] == 'ok' else 'weak',
                        'note': res['reason'],
                        'distance_m': float(dists[m]) if geo else None,
                        'delay_samples': int(delays[m]) if geo else None,
                        'snr_db': res.get('snr_db'), 'start_sample': res.get('start'),
                        'absorption_db': res.get('absorption_db'),
                        'arrival_s': float(arrival[m]) if moving else None}
                event['streams'].append(info)
                if res['status'] == 'skip':
                    print(f"            [Mic {m}] {pos_record.path.name}: {res['reason']}")
                    continue
                pos_wf, start = res['pos_wf'], res['start']
                if res['status'] == 'ok' and not is_ignored:
                    ann = {
                        'record': pos_record,
                        'box': res['box'],
                        'mask': res['mask'],
                        'start_sample': start,
                        'end_sample': start + pos_wf.tensor.shape[1],
                        'start_offset_samples': (int(round(arrival[m] * sr)) if moving else
                                                 start_offset + (prop.delays[m] if geo else 0)),
                        'snr_db': res['snr_db'],
                        'play_idx': successful_plays,
                    }
                    if geo:
                        ann.update(mic=m, source_pos=event['source_pos'],
                                   distance_m=info['distance_m'], delay_samples=info['delay_samples'])
                    st.annotations.append(ann)
                elif res['status'] == 'weak':
                    print(f"            [Mic {m}] {pos_record.path.name}: audible but unlabelled ({res['reason']})")
                st.wf.mix_with(pos_wf, start_sample=start)
            events.append(event)

            current_last_end_sample = res_ref['start'] + res_ref['pos_wf'].tensor.shape[1]
            successful_plays += 1
            current_reps_successful += 1
            catalog.record_play(pos_record.label)
            lbl_note = " (label ignored)" if is_ignored else ""
            where = f" at {tuple(round(float(v), 1) for v in prop.position)}, nearest mic {ref}" if geo else ""
            print(
                f"            Added positive{lbl_note}: {pos_record.path.name} "
                f"[{successful_plays}/{total_target}]{where} "
                f"(SNR: {snr_ref:+.1f} dB, gain {20 * math.log10(res_ref['gain']):+.1f} dB)"
            )

        if successful_plays < total_target:
            print(
                f"            [Warning] Only placed {successful_plays}/{total_target} positives "
                f"after {attempt} attempts — remaining attempts exhausted."
            )

        for st in streams:
            if st.hp_hz or st.lp_hz:
                st.wf.bandpass(highpass_hz=st.hp_hz, lowpass_hz=st.lp_hz)
                print(f"            Re-applied bandpass {st.hp_hz} - {st.lp_hz} to final mix for consistency")
            st.wf.set_db(cfg.output.target_db)
        print(f"            Final mix set to target dB: {cfg.output.target_db}")

        return Scene([StreamResult(st.wf, st.annotations) for st in streams], events)
