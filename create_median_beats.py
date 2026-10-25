from dataclasses import dataclass
import warnings
import h5py
import neurokit2 as nk
import numpy as np
import pandas as pd
import scipy.signal as sgn
warnings.filterwarnings('ignore', category=pd.errors.ChainedAssignmentError, module=r'neurokit2\.epochs\.epochs_create')
INPUT = 'data/demo_data.h5'
OUTPUT = 'data/demo_median_beats.h5'
TARGET_FS = 500
PRE_SAMPLES = 200
POST_SAMPLES = 400
BEAT_SAMPLES = 600
MIN_RPEAKS = 3
N_LEADS = 12
CANONICAL_LEADS = ('I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
DETECTION_LEADS = ('II', 'I', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')

@dataclass
class MedianBeatResult:
    median_beat: np.ndarray
    n_valid_beats: int
    peak_source: str

def highpass_filter(ecg_mv_500_hz):
    ecg = np.asarray(ecg_mv_500_hz, dtype=np.float64)
    order, _ = sgn.ellipord(0.8 / (TARGET_FS / 2), 0.2 / (TARGET_FS / 2), 0.5, 40)
    sos = sgn.iirfilter(order, 0.8 / (TARGET_FS / 2), 0.5, 40, btype='high', ftype='ellip', output='sos')
    ecg = sgn.sosfiltfilt(sos, ecg.T, padtype='constant', axis=-1)
    return np.asarray(ecg, dtype=np.float32).T

def _detect_peaks(signal, lead_index):
    try:
        _, information = nk.ecg_peaks(signal[:, lead_index], sampling_rate=TARGET_FS, method='neurokit')
        return np.asarray(information['ECG_R_Peaks'], dtype=np.int64)
    except Exception:
        return np.empty(0, dtype=np.int64)

def _extract_neurokit_epochs(signal, peaks):
    if len(peaks) == 0:
        return np.empty((0, BEAT_SAMPLES, N_LEADS), dtype=np.float32)
    epochs = nk.epochs_create(pd.DataFrame(signal), events=peaks, sampling_rate=TARGET_FS, epochs_start=-PRE_SAMPLES / TARGET_FS, epochs_end=POST_SAMPLES / TARGET_FS)
    beats = [epoch.iloc[:, :N_LEADS].values.astype(np.float32) for epoch in epochs.values()]
    if not beats:
        return np.empty((0, BEAT_SAMPLES, N_LEADS), dtype=np.float32)
    return np.asarray(beats, dtype=np.float32)

def create_median_beat(signal):
    for lead in DETECTION_LEADS:
        peaks = _detect_peaks(signal, CANONICAL_LEADS.index(lead))
        if len(peaks) < MIN_RPEAKS:
            continue
        beats = _extract_neurokit_epochs(signal, peaks)
        if len(beats) < (1 if lead == 'II' else MIN_RPEAKS):
            continue
        median_beat = np.median(beats, axis=0).astype(np.float32)
        return MedianBeatResult(median_beat, len(beats), lead)
    raise RuntimeError('No lead produced enough R-peaks and valid beats')

FEATURE_NAMES = ('rr_mean_s', 'rr_std_s', 'rr_rmssd_s', 'morph_variability_mean', 'morph_variability_max')

def extra_features(signal, result):
    peaks = _detect_peaks(signal, CANONICAL_LEADS.index(result.peak_source))
    rr = np.diff(peaks) / TARGET_FS
    beats = _extract_neurokit_epochs(signal, peaks)
    error = np.sqrt(np.mean((beats - result.median_beat) ** 2, axis=(1, 2)))
    baseline_rms = np.sqrt(np.mean(result.median_beat ** 2))
    variability = error / baseline_rms
    return np.array([np.mean(rr), np.std(rr, ddof=1), np.sqrt(np.mean(np.diff(rr) ** 2)), np.mean(variability), np.max(variability)], dtype=np.float32)

def main():
    with h5py.File(INPUT, 'r') as src, h5py.File(OUTPUT, 'w') as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        src.copy('metadata', dst)
        src.copy('reference', dst)
        dst.create_group('signals')
        src.copy('signals/lead_names', dst['signals'], name='lead_names')
        medians, features = [], []
        for i, ecg_id in enumerate(src['metadata/ecg_id'][:]):
            signal = highpass_filter(src['signals/ecgs'][i])
            result = create_median_beat(signal)
            medians.append(result.median_beat)
            features.append(extra_features(signal, result))
            #print(f'ECG {ecg_id}: {result.n_valid_beats} beats ({result.peak_source})')
        dst.create_dataset('signals/ecgs', data=np.stack(medians), compression='gzip')
        dst.create_dataset('features/extra', data=np.stack(features))
        dst.create_dataset('features/names', data=FEATURE_NAMES, dtype=h5py.string_dtype('utf-8'))
    print(f'Saved {OUTPUT}')

if __name__ == '__main__':
    main()
