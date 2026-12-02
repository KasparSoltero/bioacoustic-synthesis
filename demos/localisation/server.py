"""
Interactive localisation demo: drag a source and up to four microphones on a
map, and hear and see what each microphone records. Every change runs the real
multi-stream pipeline (SoundscapeSynthesiser.generate_streams) for one call.

    python demos/localisation/server.py                    # built-in example calls and backgrounds
    python demos/localisation/server.py -c config.yaml     # your own vocalisations and backgrounds

Needs the bioacoustic_synthesis package installed (pip install -e . from the
repo root); the demo itself is not part of the package.
"""

import argparse
import base64
import contextlib
import copy
import io
import json
import random
import re
import tempfile
import threading
import traceback
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import soundfile as sf
import torch

from bioacoustic_synthesis.catalog import AudioRecord, Catalog
from bioacoustic_synthesis.config import Config, _parse_localisation, load_config
from bioacoustic_synthesis.synthesis import SoundscapeSynthesiser

HERE = Path(__file__).resolve().parent
MAX_MICS = 4
CALLS_PER_CLASS = 8
UPLOAD_EXTENSIONS = {'.wav', '.flac', '.ogg', '.mp3'}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


class _OneCall:
    """The catalog as generate_streams sees it, narrowed to one chosen recording."""

    def __init__(self, record: AudioRecord):
        self.record = record

    def sample_species(self) -> str:
        return self.record.label

    def sample_positive(self, species=None) -> AudioRecord:
        return self.record

    def record_play(self, species: str):
        pass


def _spectrograms(waves, n_fft=1024, hop=512, range_db=60):
    """Linear-frequency spectrograms on one shared dB scale, so levels compare
    across microphones; uint8, top row = Nyquist."""
    win = np.hanning(n_fft)
    dbs = []
    for x in waves:
        frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * win
        dbs.append((10 * np.log10(np.abs(np.fft.rfft(frames, axis=-1)) ** 2 + 1e-12).T)[::-1])
    top = max(np.percentile(d, 99.5) for d in dbs)
    out = [base64.b64encode((np.clip((d - (top - range_db)) / range_db, 0, 1) * 255).astype(np.uint8).tobytes()).decode()
           for d in dbs]
    return out, dbs[0].shape[1], dbs[0].shape[0], hop


def _wav_b64(x: np.ndarray, sr: int, peak: float) -> str:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(x / peak * 0.9, -1, 1) * 32767).astype(np.int16).tobytes())
    return base64.b64encode(buf.getvalue()).decode()


class LocalisationDemo:
    def __init__(self, config: Config, upload_dir: Path):
        self.upload_dir = Path(upload_dir)
        cfg = copy.deepcopy(config)
        s = cfg.synthesis
        s.positive_overlay_range = (1, 1)   # one source, one call, no distractors
        s.repetitions = (1, 1)
        s.negative_overlay_range = (0, 0)
        s.synthetic_noise.probability = 0.0
        cfg.proportions.species = {}
        old = cfg.localisation
        self.speed_of_sound = old.speed_of_sound if old else 343.0
        self.background_spread = old.background_spread if old else 5
        # A placeholder geometry, so the catalog builds the background similarity
        # pool that multi-microphone scenes draw from.
        cfg.localisation = self._geometry([[0, 0, 0], [1, 0, 0]], [0, 0, 0], 60)
        self.base = cfg

        self.catalog = Catalog(cfg, limit_per_class=CALLS_PER_CLASS)
        if not self.catalog.positives:
            raise SystemExit(f"No vocalisations found under {cfg.paths.vocalisations} "
                             "(expected one folder of audio files per class).")
        if not self.catalog.backgrounds:
            raise SystemExit(f"No usable backgrounds found under {cfg.paths.noise} "
                             f"(each must be at least {s.length_seconds} s long).")
        self.calls = {f"{r.label} / {r.path.name}": r for r in self.catalog.positives}
        self.lock = threading.Lock()

    def _geometry(self, mics, src, snr):
        return _parse_localisation({
            'mics': mics, 'speed_of_sound': self.speed_of_sound,
            'source': {'mode': 'fixed', 'position': src},
            'source_snr_db_range': [snr, snr], 'background_spread': self.background_spread})

    def add_upload(self, filename: str, data: bytes) -> str:
        """Saves an uploaded clip and offers it as a call; returns its name.
        It is used as-is, so it should be an isolated call: any noise in it is
        mixed in along with the call."""
        name = Path(filename).name
        ext = Path(name).suffix.lower()
        if ext not in UPLOAD_EXTENSIONS:
            raise ValueError(f"unsupported file type {ext or '(none)'}; use {', '.join(sorted(UPLOAD_EXTENSIONS))}")
        stem = re.sub(r'[^\w.-]+', '_', Path(name).stem).strip('._') or 'clip'
        with self.lock:
            self.upload_dir.mkdir(parents=True, exist_ok=True)
            path, n = self.upload_dir / f"{stem}{ext}", 2
            while path.exists():
                path, n = self.upload_dir / f"{stem}-{n}{ext}", n + 1
            path.write_bytes(data)
            try:
                info = sf.info(str(path))
                if info.frames == 0:
                    raise ValueError("it contains no audio")
            except Exception:  # noqa: BLE001 - any decode failure is the file's fault
                path.unlink()
                raise ValueError(f"could not read {name} as audio") from None
            key = f"uploaded / {path.name}"
            self.calls = {key: AudioRecord(path=path, label='uploaded'), **self.calls}
        return key

    def info(self) -> dict:
        return {'calls': list(self.calls), 'length_s': self.base.synthesis.length_seconds,
                'max_mics': MAX_MICS}

    def synthesise(self, req: dict) -> dict:
        mics = [[float(x), float(y), 0.0] for x, y in req['mics']]
        if not 2 <= len(mics) <= MAX_MICS:
            raise ValueError(f"need 2 to {MAX_MICS} microphones, got {len(mics)}")
        record = self.calls.get(req['call'])
        if record is None:
            raise ValueError(f"unknown call {req['call']!r}")
        sx, sy = req['src']
        cfg = copy.deepcopy(self.base)
        cfg.localisation = self._geometry(mics, [float(sx), float(sy), float(req.get('z', 1.5))], float(req['snr']))
        sr = cfg.synthesis.sample_rate
        seed = int(req['seed'])

        log = io.StringIO()
        with self.lock, contextlib.redirect_stdout(log):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            # Always draw for the most microphones, so mic k's background stays
            # put when microphones are added or removed.
            bgs = self.catalog.sample_backgrounds(MAX_MICS, self.background_spread)[:len(mics)]
            if req.get('same_bg'):
                bgs = [bgs[0]] * len(mics)
            scene = SoundscapeSynthesiser(cfg).generate_streams(
                bgs, [[] for _ in bgs], [record], _OneCall(record),
                first_start=int(float(req['start']) * sr))

        sr = scene.streams[0].waveform.sample_rate
        waves = [s.waveform.tensor[0].numpy().astype(np.float64) for s in scene.streams]
        peak = max(np.abs(w).max() for w in waves) or 1.0
        specs, frames, rows, hop = _spectrograms(waves)
        streams = []
        for k, w in enumerate(waves):
            info = scene.events[0]['streams'][k] if scene.events else None
            streams.append({
                'wav': _wav_b64(w, sr, peak), 'spec': specs[k],
                'event': info and {key: info[key] for key in
                                   ('status', 'note', 'distance_m', 'delay_samples', 'snr_db', 'start_sample')}})
        return {'sr': sr, 'frames': frames, 'rows': rows, 'hop': hop, 'duration': len(waves[0]) / sr,
                'streams': streams, 'placed': bool(scene.events),
                'log': None if scene.events else [l.strip() for l in log.getvalue().splitlines() if '[Skip]' in l][-1:]}


class _Handler(BaseHTTPRequestHandler):
    server: 'ThreadingHTTPServer'

    def log_message(self, *args):
        pass

    def _send(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path in ('/', '/index.html'):
            self._send(200, (HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        elif path == '/cmap':
            self._send(200, (HERE / 'dusk_reversed.cmap').read_bytes(), 'text/plain')
        elif path == '/info':
            self._send(200, json.dumps(self.server.demo.info()).encode(), 'application/json')
        else:
            self._send(404, b'not found', 'text/plain')

    def do_POST(self):
        if self.path not in ('/synthesise', '/upload'):
            self._send(404, b'not found', 'text/plain')
            return
        try:
            size = int(self.headers['Content-Length'])
            if self.path == '/upload':
                if size > MAX_UPLOAD_BYTES:
                    raise ValueError(f"file is over {MAX_UPLOAD_BYTES // 2 ** 20} MB")
                demo = self.server.demo
                key = demo.add_upload(unquote(self.headers.get('X-Filename', 'clip.wav')), self.rfile.read(size))
                body, code = json.dumps({'call': key, **demo.info()}).encode(), 200
            else:
                req = json.loads(self.rfile.read(size))
                body, code = json.dumps(self.server.demo.synthesise(req)).encode(), 200
        except Exception as e:  # noqa: BLE001 - reported to the page
            traceback.print_exc()
            body, code = json.dumps({'error': str(e)}).encode(), 500
        self._send(code, body, 'application/json')


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog='server.py',
        description="Interactive localisation demo, served on a local web page.")
    ap.add_argument('-c', '--config', default=None,
                    help="Synthesis config whose vocalisations and backgrounds to use. Omitted, "
                         "the demo generates a few synthetic example calls and backgrounds.")
    ap.add_argument('-p', '--port', type=int, default=8765, help="Port to serve on (default 8765; 0 = any free port)")
    ap.add_argument('--host', default='127.0.0.1', help="Interface to bind (default 127.0.0.1, this machine only)")
    ap.add_argument('--no-browser', action='store_true', help="Don't open a browser tab")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix='bioacoustic-demo-') as tmp:
        if args.config:
            config = load_config(args.config)
        else:
            from example_data import write_example_dataset
            print("No --config given: using generated example calls and backgrounds.")
            config = load_config(str(write_example_dataset(Path(tmp))))
        demo = LocalisationDemo(config, upload_dir=Path(tmp) / 'uploads')

        try:
            server = ThreadingHTTPServer((args.host, args.port), _Handler)
        except OSError as e:
            raise SystemExit(f"Could not listen on {args.host}:{args.port} ({e}). Try another --port.")
        server.demo = demo
        url = f"http://{args.host}:{server.server_port}/"
        print(f"\nLocalisation demo running at {url}  (Ctrl+C to stop)")
        if not args.no_browser:
            threading.Timer(0.5, webbrowser.open, (url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
        finally:
            server.server_close()


if __name__ == '__main__':
    main()
