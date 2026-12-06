"""
Prepare MFCC sequences from the Free Spoken Digit Dataset (FSDD) using NumPy + SciPy.

Extracts 13 MFCCs + 13 delta-MFCCs (26 features/frame) per .wav recording,
applies per-utterance mean/variance normalization, and pads/truncates to T_max=45 frames.
Caches the prepared dataset to ../data/fsdd_mfcc.npz.
"""

import glob
import os

import numpy as np
from scipy.fftpack import dct
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def extract_mfcc(signal, sr=8000, n_mfcc=13, n_filt=26, n_fft=256,
                 win_ms=25.0, hop_ms=10.0):
    """Extract (T, 2*n_mfcc) MFCC + delta features from a 1D audio signal."""
    sig = signal.astype(np.float64)
    if sig.ndim > 1:
        sig = sig.mean(axis=1)
    sig = sig / (np.max(np.abs(sig)) + 1e-8)

    # Pre-emphasis
    sig = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])

    win_len = int(round(sr * win_ms / 1000.0))
    hop_len = int(round(sr * hop_ms / 1000.0))
    if len(sig) < win_len:
        sig = np.pad(sig, (0, win_len - len(sig)))

    n_frames = 1 + (len(sig) - win_len) // hop_len
    idx = np.arange(win_len)[None, :] + np.arange(n_frames)[:, None] * hop_len
    frames = sig[idx] * np.hamming(win_len)[None, :]

    # Power spectrum
    mag = np.abs(np.fft.rfft(frames, n=n_fft))
    pow_spec = (1.0 / n_fft) * (mag ** 2)

    # Mel filterbank
    low_mel, high_mel = _hz_to_mel(0), _hz_to_mel(sr / 2.0)
    mel_pts = np.linspace(low_mel, high_mel, n_filt + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fbank = np.zeros((n_filt, n_fft // 2 + 1))
    for m in range(1, n_filt + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f_l, f_c):
            fbank[m - 1, k] = (k - f_l) / max(1, f_c - f_l)
        for k in range(f_c, f_r):
            fbank[m - 1, k] = (f_r - k) / max(1, f_r - f_c)

    energies = np.dot(pow_spec, fbank.T)
    energies = np.where(energies == 0, np.finfo(float).eps, energies)
    log_e = np.log(energies)

    mfcc = dct(log_e, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    # First-order delta
    padded = np.pad(mfcc, ((1, 1), (0, 0)), mode="edge")
    delta = 0.5 * (padded[2:] - padded[:-2])
    feat = np.concatenate([mfcc, delta], axis=1)
    # Per-utterance normalization
    feat = (feat - feat.mean(axis=0, keepdims=True)) / (feat.std(axis=0, keepdims=True) + 1e-6)
    return feat


def load_fsdd_mfcc(max_frames=45, test_ratio=0.2, seed=42):
    """Load prepared FSDD MFCC sequences: X (N, T, 26), mask (N, T), y (N,)."""
    cache_path = os.path.join(DATA_DIR, "fsdd_mfcc.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    rec_dir = os.path.join(DATA_DIR, "fsdd", "free-spoken-digit-dataset-master", "recordings")
    wavs = sorted(glob.glob(os.path.join(rec_dir, "*.wav")))
    assert len(wavs) > 0, f"No .wav files found in {rec_dir}"

    N = len(wavs)
    X = np.zeros((N, max_frames, 26), dtype=np.float64)
    mask = np.zeros((N, max_frames), dtype=np.float64)
    y = np.zeros(N, dtype=np.int64)
    lengths = np.zeros(N, dtype=np.int64)

    for i, path in enumerate(wavs):
        digit = int(os.path.basename(path).split("_")[0])
        sr, sig = wavfile.read(path)
        feat = extract_mfcc(sig, sr=sr)
        L = min(len(feat), max_frames)
        X[i, :L] = feat[:L]
        mask[i, :L] = 1.0
        y[i] = digit
        lengths[i] = L

    # Stratified train/test split
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for c in range(10):
        c_idx = rng.permutation(np.where(y == c)[0])
        n_te = int(round(len(c_idx) * test_ratio))
        te_idx.extend(c_idx[:n_te])
        tr_idx.extend(c_idx[n_te:])
    tr_idx, te_idx = rng.permutation(tr_idx), rng.permutation(te_idx)

    out = {
        "X_train": X[tr_idx], "mask_train": mask[tr_idx], "y_train": y[tr_idx], "len_train": lengths[tr_idx],
        "X_test": X[te_idx], "mask_test": mask[te_idx], "y_test": y[te_idx], "len_test": lengths[te_idx],
    }
    np.savez(cache_path, **out)
    return out

