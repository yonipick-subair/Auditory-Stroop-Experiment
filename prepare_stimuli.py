"""
prepare_stimuli.py — turns raw recordings into the 24 experiment .wav files + white_noise.wav

What it does to every recording:
  1. Loads it (wav / flac / ogg directly; m4a / mp3 / etc. via ffmpeg if installed)
  2. Converts to mono, 44.1 kHz
  3. Trims silence at the start and end  -> sound onset = start of file,
     so RT (measured from sound.play()) is not inflated by leading silence
  4. If longer than --max-ms (default 600 ms), speeds it up to that length WITHOUT
     changing pitch (ffmpeg rubberband / atempo)
  5. Adds 5 ms fade-in / fade-out (prevents clicks)
  6. RMS-normalizes all files to the SAME loudness (as required in the design doc)
  7. Writes it with the exact name the experiment expects, into consts.STIM_DIR

Then it generates white_noise.wav whose level gives the requested SNR
(taking TARGET_VOLUME / WHITE_NOISE_VOLUME from consts.py into account).

-------------------------------------------------------------------------------
How to name the raw recordings (put them in a folder, default: ./raw_recordings):

  raw_recordings/
      verbal/
          male_dog_1.m4a     <- male speaker 1 says "כלב"
          male_dog_2.m4a
          male_dog_3.m4a
          male_cat_1.m4a     <- male speaker 1 says "חתול"
          ...
          female_dog_1.m4a
          ...
          female_cat_3.m4a
      non_verbal/
          male_dog_1.m4a     <- male speaker 1 says "הב הב"
          male_cat_1.m4a     <- male speaker 1 says "מיאו"
          ...

  Any audio extension is fine. Speaker numbers should be the same people in
  both folders (male_x_1 = the same man in verbal and non_verbal).
-------------------------------------------------------------------------------

Usage:
    python prepare_stimuli.py                      # defaults
    python prepare_stimuli.py --raw my_folder --snr -5
    python prepare_stimuli.py --check              # only check which final files exist

Requires: numpy, scipy, soundfile (all come with a standard PsychoPy install).
"""

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import consts

SR = consts.SAMPLE_RATE
FADE_SEC = 0.005
PAD_SEC = 0.005            # tiny silence kept before onset / after offset
EXPECTED_MIN_SEC = 0.25    # warn if a trimmed stimulus is shorter than this
EXPECTED_MAX_SEC = 1.0     # warn if longer (design says ~600 ms; window is 2000 ms)


# ------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------

def db_to_lin(db: float) -> float:
    return 10 ** (db / 20)


def lin_to_db(x: float) -> float:
    return 20 * np.log10(max(x, 1e-12))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Returns (mono float32 signal, sample rate). Falls back to ffmpeg for m4a/mp3/etc."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        if shutil.which("ffmpeg") is None:
            sys.exit(
                f"\nCan't read {path.name} directly and ffmpeg is not installed.\n"
                "Either install ffmpeg, or export the recording as .wav first (e.g. in Audacity)."
            )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_wav = Path(tmp) / "conv.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), str(tmp_wav)],
                check=True,
            )
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def trim_silence(x: np.ndarray, threshold_db: float) -> tuple[np.ndarray, float, float]:
    """
    Trims leading/trailing silence. A 10 ms frame counts as sound if its RMS is
    within `threshold_db` of the loudest frame. Returns (trimmed, cut_start_ms, cut_end_ms).
    """
    frame = int(0.010 * SR)
    hop = int(0.002 * SR)
    if len(x) < frame:
        return x, 0.0, 0.0
    n_frames = 1 + (len(x) - frame) // hop
    env = np.array([rms(x[i * hop: i * hop + frame]) for i in range(n_frames)])
    # Threshold: `threshold_db` below the loudest frame, but at least 6 dB above the
    # background noise (estimated from the first 50 ms and the quietest frames), so
    # hiss / breath before the word is not mistaken for sound onset. Capped at 15 dB
    # below the peak so a soft onset of the word itself is never cut.
    nonzero = np.where(env > env.max() * 1e-4)[0]          # skip digital silence (exact zeros)
    first = nonzero[0] if nonzero.size else 0
    lead = env[first: first + max(1, int(0.050 * SR) // hop)]
    noise_floor = max(np.percentile(env[env > env.max() * 1e-4], 10), np.median(lead))
    thr = max(env.max() * db_to_lin(threshold_db), noise_floor * db_to_lin(6))
    thr = min(thr, env.max() * db_to_lin(-15))
    above = env >= thr
    if not above.any():
        return x, 0.0, 0.0

    # Onset/offset = first/last run of >= 30 ms above threshold, so a short click,
    # breath or tap before/after the word is ignored. From there, walk outward while
    # the energy stays within 6 dB of the threshold (max 60 ms) to keep soft
    # consonant onsets/offsets attached to the word (e.g. the /k/ burst or "ח").
    min_run = int(0.030 * SR) // hop
    runs, i = [], 0
    while i < len(above):
        if above[i]:
            j = i
            while j < len(above) and above[j]:
                j += 1
            if j - i >= min_run:
                runs.append((i, j - 1))
            i = j
        else:
            i += 1
    if not runs:                                  # nothing sustained: fall back to any frame
        idx = np.where(above)[0]
        runs = [(idx[0], idx[-1])]
    first, last = runs[0][0], runs[-1][1]
    soft, max_ext = thr * db_to_lin(-6), int(0.060 * SR) // hop
    k = 0
    while first > 0 and k < max_ext and env[first - 1] >= soft:
        first -= 1
        k += 1
    k = 0
    while last < len(env) - 1 and k < max_ext and env[last + 1] >= soft:
        last += 1
        k += 1

    pad = int(PAD_SEC * SR)
    start = max(0, first * hop - pad)
    end = min(len(x), last * hop + frame + pad)
    return x[start:end], 1000 * start / SR, 1000 * (len(x) - end) / SR


def apply_fades(x: np.ndarray) -> np.ndarray:
    n = min(int(FADE_SEC * SR), len(x) // 2)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        x = x.copy()
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def shorten(x: np.ndarray, max_ms: float) -> tuple[np.ndarray, str]:
    """
    If x is longer than max_ms, time-compresses it to max_ms WITHOUT changing pitch.
    Uses ffmpeg's rubberband filter (best quality, preserves formants) if available,
    otherwise ffmpeg's atempo. Returns (signal, method used or "").
    """
    dur_ms = 1000 * len(x) / SR
    if max_ms <= 0 or dur_ms <= max_ms:
        return x, ""
    if shutil.which("ffmpeg") is None:
        print(f"  ! can't shorten ({dur_ms:.0f} ms): ffmpeg not installed")
        return x, ""
    tempo = dur_ms / max_ms
    filters = [
        ("rubberband", f"rubberband=tempo={tempo:.4f}:pitch=1:formant=preserved:window=short"),
        ("atempo", ",".join(["atempo=2.0"] * int(np.log2(tempo)) + [f"atempo={tempo / 2 ** int(np.log2(tempo)):.4f}"])),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        sf.write(str(src), x, SR, subtype="FLOAT")
        for name, af in filters:
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", af, str(dst)],
                               capture_output=True)
            if r.returncode == 0 and dst.exists():
                y, _ = sf.read(str(dst), dtype="float32")
                return y, f"{name} x{tempo:.2f}"
    print("  ! shortening failed")
    return x, ""


def expected_targets() -> list[tuple[str, str, str, int, Path]]:
    """(stim_type, gender, content, speaker_idx, final_path) for all 24 stimuli, from consts."""
    out = []
    for stim_type, genders in consts.AUDIO_PLACEHOLDERS.items():
        for gender, contents in genders.items():
            for content, paths in contents.items():
                for idx, p in enumerate(paths, start=1):
                    out.append((stim_type, gender, content, idx, Path(p)))
    return out


def find_raw(raw_dir: Path, stim_type: str, final_name: str) -> Path | None:
    stem = Path(final_name).stem
    folder = raw_dir / stim_type
    if not folder.is_dir():
        return None
    matches = sorted(p for p in folder.iterdir() if p.is_file() and p.stem.lower() == stem.lower())
    return matches[0] if matches else None


# ------------------------------------------------------------------------------
# main steps
# ------------------------------------------------------------------------------

def check_only() -> None:
    missing = 0
    for stim_type, gender, content, idx, path in expected_targets():
        ok = path.exists()
        missing += not ok
        print(f"  [{'OK' if ok else '--'}] {path.relative_to(consts.BASE_DIR)}")
    wn = Path(consts.WHITE_NOISE_PLACEHOLDER)
    print(f"  [{'OK' if wn.exists() else '--'}] {wn.relative_to(consts.BASE_DIR)}")
    missing += not wn.exists()
    print(f"\n{missing} file(s) missing.")
    if missing and consts.USE_SYNTHETIC_FALLBACK:
        print("NOTE: USE_SYNTHETIC_FALLBACK = True, so missing files will silently become beep tones!")


def process_targets(raw_dir: Path, target_dbfs: float, trim_db: float, max_ms: float) -> tuple[list[dict], float]:
    rows, signals = [], []
    missing = []

    for stim_type, gender, content, idx, final_path in expected_targets():
        raw = find_raw(raw_dir, stim_type, final_path.name)
        if raw is None:
            missing.append(f"{stim_type}/{final_path.stem}.*")
            continue
        x, sr_in = load_audio(raw)
        x = resample(x, sr_in, SR)
        x, cut_start, cut_end = trim_silence(x, trim_db)
        dur_before = 1000 * len(x) / SR
        x, shortened = shorten(x, max_ms)
        x = apply_fades(x)
        signals.append((final_path, x))
        rows.append({
            "file": f"{stim_type}/{final_path.name}",
            "source": raw.name,
            "orig_sr": sr_in,
            "trimmed_start_ms": round(cut_start, 1),
            "trimmed_end_ms": round(cut_end, 1),
            "duration_before_shortening_ms": round(dur_before, 1),
            "shortened": shortened,
            "duration_ms": round(1000 * len(x) / SR, 1),
            "orig_rms_dbfs": round(lin_to_db(rms(x)), 1),
        })

    if missing:
        print(f"\nMissing {len(missing)} raw recording(s) in {raw_dir}:")
        for m in missing:
            print("   ", m)
        if not signals:
            sys.exit("\nNothing to process. Check the folder name / file names (see top of this script).")

    # Same RMS for all files; if that would clip anything, lower ALL files equally
    target_rms = db_to_lin(target_dbfs)
    peaks_after = [np.abs(x).max() * target_rms / rms(x) for _, x in signals]
    worst = max(peaks_after)
    if worst > 0.98:
        scale = 0.98 / worst
        target_rms *= scale
        print(f"\nLowered common loudness to {lin_to_db(target_rms):.1f} dBFS RMS to avoid clipping.")

    for (final_path, x), row in zip(signals, rows):
        y = (x * (target_rms / rms(x))).astype(np.float32)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(final_path), y, SR, subtype="PCM_16")
        row["final_rms_dbfs"] = round(lin_to_db(rms(y)), 1)
        row["final_peak_dbfs"] = round(lin_to_db(np.abs(y).max()), 1)

        warn = []
        if row["duration_ms"] < EXPECTED_MIN_SEC * 1000:
            warn.append("very short")
        if row["duration_ms"] > EXPECTED_MAX_SEC * 1000:
            warn.append("long (>1 s) - check trimming")
        row["warning"] = "; ".join(warn)

    return rows, target_rms


def make_white_noise(target_rms: float, snr_db: float, seconds: float) -> float:
    """
    PsychoPy multiplies each file by its setVolume(), so the effective SNR is
        file_SNR + 20*log10(TARGET_VOLUME / WHITE_NOISE_VOLUME).
    We pick the noise-file level so that the EFFECTIVE SNR equals snr_db.
    """
    vol_ratio_db = lin_to_db(consts.TARGET_VOLUME / consts.WHITE_NOISE_VOLUME)
    noise_rms = target_rms * db_to_lin(-(snr_db - vol_ratio_db))
    rng = np.random.default_rng(42)
    n = rng.standard_normal(int(seconds * SR)).astype(np.float32)
    n *= noise_rms / rms(n)
    clipped = float(np.mean(np.abs(n) > 0.999)) * 100
    if clipped > 0.01:
        print(f"WARNING: {clipped:.2f}% of white-noise samples clip. "
              "Raise WHITE_NOISE_VOLUME in consts.py (or lower --target-dbfs) and re-run.")
    n = np.clip(n, -0.999, 0.999)
    out = Path(consts.WHITE_NOISE_PLACEHOLDER)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), n, SR, subtype="PCM_16")
    return lin_to_db(noise_rms)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(consts.BASE_DIR / "raw_recordings"),
                    help="folder with verbal/ and non_verbal/ subfolders of raw recordings")
    ap.add_argument("--snr", type=float, default=0.0,
                    help="effective speech-to-noise ratio in dB during noise blocks (default 0)")
    ap.add_argument("--target-dbfs", type=float, default=-20.0,
                    help="common RMS loudness of all stimuli files (default -20 dBFS)")
    ap.add_argument("--trim-db", type=float, default=-35.0,
                    help="silence threshold relative to loudest part (default -35 dB)")
    ap.add_argument("--max-ms", type=float, default=600.0,
                    help="stimuli longer than this are time-compressed to it, pitch unchanged (0 = off; default 600)")
    ap.add_argument("--noise-sec", type=float, default=10.0, help="length of white_noise.wav (loops)")
    ap.add_argument("--check", action="store_true", help="only list which final files exist")
    args = ap.parse_args()

    if args.check:
        check_only()
        return

    raw_dir = Path(args.raw)
    print(f"Raw recordings : {raw_dir}")
    print(f"Output folder  : {consts.STIM_DIR}")

    rows, target_rms = process_targets(raw_dir, args.target_dbfs, args.trim_db, args.max_ms)
    noise_dbfs = make_white_noise(target_rms, args.snr, args.noise_sec)

    report = consts.STIM_DIR / "stimuli_report.csv"
    with report.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nProcessed {len(rows)}/24 stimuli -> {consts.STIM_DIR}")
    print(f"Stimuli loudness : {lin_to_db(target_rms):.1f} dBFS RMS (all files equal)")
    print(f"White noise file : {noise_dbfs:.1f} dBFS RMS -> effective SNR {args.snr:+.1f} dB "
          f"(with TARGET_VOLUME={consts.TARGET_VOLUME}, WHITE_NOISE_VOLUME={consts.WHITE_NOISE_VOLUME})")
    print(f"Report           : {report}")
    for r in rows:
        if r["warning"]:
            print(f"  ! {r['file']}: {r['warning']} ({r['duration_ms']} ms)")
    if len(rows) == 24 and consts.USE_SYNTHETIC_FALLBACK:
        print("\nAll 24 files ready. Set USE_SYNTHETIC_FALLBACK = False in consts.py before running real participants.")


if __name__ == "__main__":
    main()
