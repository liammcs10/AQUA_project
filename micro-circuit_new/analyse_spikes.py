'''
Analyse the spike trains from the micro-circuit simulations using synchrony, coherence and
frequency metrics defined in alignment_metrics.py.

    python analyse_spikes.py results/synchrony.pickle [--pair E1 E2] [--outfile x.csv]
    python main.py --sim --analyse --config configs/synchrony.ini      # as part of the pipeline
    python analyse_spikes.py                                           # self-check

Outputs: dataframe (one row per simulation, main run + control run if <root>_control.pickle exists)
summarising simulation parameters and summary values from each metric, saved to <root>_metrics.csv.
EMD_ctrl_<neuron>: EMD between each neuron's spectrum and its uncoupled-control spectrum (coupled rows only).
'''

import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.fft import next_fast_len, rfft, rfftfreq

from alignment_metrics import (binarise_spikes, preprocess_fft, FT_distance, get_FT_EMD, control_EMD, peak_alignment,
                               calculate_neuron_phase, calculate_order_parameter,
                               vector_strength_spikes, correlation_index, STTC)
import simulation

# sweep grids and settings (as in alignment_metrics.ipynb)
SIGMAS = np.logspace(-1, 3, 40)         # ms, gaussian widths for the Schreiber sweep
WINDOWS = np.logspace(-1, 2.5, 40)      # ms, coincidence windows for CI and STTC
SCHREIBER_THRESHOLD = 0.8
NUM_PEAKS, TOL = 10, 2.0                # peak alignment: top peaks, Hz tolerance

METRICS = ['FT_distance', 'FT_EMD', 'peak_score', 'peak_n_matched', 'peak_match_fraction', 'peak_mean_offset',
           'R_mean', 'schreiber_sigma_08', 'schreiber_auc', 'VS_BA', 'phase_BA', 'VS_AB', 'phase_AB',
           'CI_peak', 'CI_peak_dt', 'STTC_peak', 'STTC_peak_dt']


def analyse_spikes(pickle_path, pair=('E1', 'E2')):
    '''
    Sweeps over all simulations of a run (and its control, if saved) and all metrics.
    Returns a DataFrame: simulation info columns + one column per summary metric (see METRICS).
    '''
    root, ext = os.path.splitext(pickle_path)
    ctrl_path = f'{root}_control{ext}'
    ctrl = load(ctrl_path) if os.path.exists(ctrl_path) else None
    dfs = [analyse_file(pickle_path, load(pickle_path), pair, False, ctrl)]
    if ctrl is not None:
        dfs.append(analyse_file(ctrl_path, ctrl, pair, True))
    return pd.concat(dfs, ignore_index=True)


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def analyse_file(path, out, pair, control, ctrl_out=None):
    '''Metrics for every simulation in `out`; ctrl_out (uncoupled control) adds EMD_ctrl_<neuron>.'''
    T, dt = out['T'], out['dt']
    N_iter = int(round(T / dt))
    spec, sweep = simulation.parse(out['config'])
    if control:
        spec, sweep = simulation.uncouple(spec, sweep)
    assert len(sweep) == len(out['sweep']), f'{path}: sweep mismatch (old autapse-removed control?), rerun the simulation'

    info = sweep.copy()
    for label, n in spec['neurons'].items():
        for k in ('f', 'I'):
            info[f'{label}.{k}'] = simulation.column(sweep, label, k, n.get(k, 0))
    info.insert(0, 'sim', np.arange(len(sweep)))
    info.insert(1, 'control', control)
    info.insert(2, 'STDP', any(bool(s.get('plastic', False)) for s in spec['syns'].values()))
    info['T'], info['dt'] = T, dt

    A, B = pair
    if ctrl_out is not None:    # control row with the same neuron parameters as each coupled sim
        cols = [c for c in sweep if '->' not in c]
        ctrl_idx = (sweep[cols].merge(ctrl_out['sweep'][cols].reset_index(), how='left', on=cols)['index'].to_numpy()
                    if cols else np.zeros(len(sweep), int))
        assert not np.any(np.isnan(ctrl_idx.astype(float))), f'{path}: no matching control simulation for some rows'
    rows = []
    for i in range(len(sweep)):
        sA, sB = out['spikes'][A][i], out['spikes'][B][i]
        nA, nB = np.sum(~np.isnan(sA)), np.sum(~np.isnan(sB))
        row = {f'n_spikes_{A}': nA, f'n_spikes_{B}': nB}
        with warnings.catch_warnings():     # empty slices / STTC 0/0 just give NaN
            warnings.simplefilter('ignore', RuntimeWarning)
            row.update(pair_metrics(sA, sB, dt, T) if min(nA, nB) >= 2 else dict.fromkeys(METRICS, np.nan))
        for n in pair:
            row[f'EMD_ctrl_{n}'] = (control_EMD(out['spikes'][n][i], ctrl_out['spikes'][n][ctrl_idx[i]], dt, N_iter)
                                    if ctrl_out is not None else np.nan)
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f'{os.path.basename(path)}: {i + 1}/{len(sweep)}')
    return pd.concat([info, pd.DataFrame(rows)], axis=1)


def pair_metrics(sA, sB, dt, T):
    '''Summary value of every metric for spike trains sA, sB (NaN-padded spike times, ms).'''
    N_iter = int(round(T / dt))
    bA, bB = (binarise_spikes(s[None], dt, N_iter)[0] for s in (sA, sB))   # padded widths can differ
    m = {}

    psdA, freqs = preprocess_fft(bA, dt)
    psdB, _ = preprocess_fft(bB, dt)
    m['FT_distance'] = FT_distance(psdA, psdB)
    m['FT_EMD'] = get_FT_EMD(freqs, freqs, psdA, psdB)
    align = peak_alignment(psdA, psdB, freqs, num_peaks=NUM_PEAKS, tol=TOL)
    for k in ('score', 'n_matched', 'match_fraction', 'mean_offset'):
        m[f'peak_{k}'] = align[k]

    m['R_mean'] = np.nanmean(calculate_order_parameter(calculate_neuron_phase([sA, sB], dt, N_iter)))
    for name, obs, ref in (('BA', sB, sA), ('AB', sA, sB)):
        VS, phases = vector_strength_spikes(obs, ref, dt, N_iter)
        m[f'VS_{name}'], m[f'phase_{name}'] = VS, np.angle(np.nanmean(np.exp(1j * phases)))

    S = schreiber_sweep(bA, bB, SIGMAS, dt)
    above = SIGMAS[S > SCHREIBER_THRESHOLD]
    m['schreiber_sigma_08'] = above[0] if len(above) else np.nan
    logs = np.log10(SIGMAS)
    m['schreiber_auc'] = np.trapezoid(S, logs) / (logs[-1] - logs[0])

    # windows past half the faster train's mean ISI tile the whole recording, so STTC -> (1-T)/(1-T) = 1 spuriously
    n_max = max(np.sum(~np.isnan(sA)), np.sum(~np.isnan(sB)))
    windows = WINDOWS[WINDOWS <= 0.5 * T / n_max]
    for name, fn in (('CI', correlation_index), ('STTC', STTC)):
        vals = np.array([fn(sA, sB, w, T) for w in windows])
        k = np.nanargmax(vals) if np.any(np.isfinite(vals)) else None
        m[f'{name}_peak'] = vals[k] if k is not None else np.nan
        m[f"{name}_peak_dt"] = windows[k] if k is not None else np.nan
    return m


def schreiber_sweep(x, y, sigmas, dt):
    '''
    Schreiber similarity of binary trains x, y for every gaussian width in sigmas (ms).
    Same as aqua.utils.schreiber_similarity, but via one FFT per train (Parseval:
    <g*x, g*y> = sum X conj(Y) |G|^2), because gaussian_filter costs O(N sigma) per call.
    Edges are zero-padded rather than reflected, so values differ slightly near the boundaries.
    '''
    s_max = np.max(sigmas) / dt
    M = next_fast_len(len(x) + int(8 * s_max))      # padding stops circular wrap-around
    X, Y = rfft(x, M), rfft(y, M)
    f = rfftfreq(M)                                  # cycles per sample
    w = np.full(len(f), 2.)                          # rfft keeps half the spectrum: double all but DC/Nyquist
    w[0] = 1.
    if M % 2 == 0:
        w[-1] = 1.
    XY, XX, YY = (w * np.real(X * np.conj(Y)), w * np.abs(X) ** 2, w * np.abs(Y) ** 2)
    G2 = np.exp(-4 * np.pi ** 2 * np.outer((np.asarray(sigmas) / dt) ** 2, f ** 2))   # |G(f)|^2 per sigma
    return (G2 @ XY) / np.sqrt((G2 @ XX) * (G2 @ YY))


def main():
    parser = argparse.ArgumentParser(description='Alignment metrics for every simulation of a micro-circuit run.')
    parser.add_argument('pickle', nargs='?', help='simulation output (.pickle); omit to run the self-check')
    parser.add_argument('--pair', nargs=2, default=['E1', 'E2'], help='the two neurons to compare')
    parser.add_argument('--outfile', help='output .csv (default <pickle root>_metrics.csv)')
    args = parser.parse_args()
    if args.pickle is None:
        self_check()
        return
    df = analyse_spikes(args.pickle, tuple(args.pair))
    outfile = args.outfile or f'{os.path.splitext(args.pickle)[0]}_metrics.csv'
    df.to_csv(outfile, index=False)
    print(f'Saved {outfile} ({len(df)} rows)')
    return df


def self_check():
    from aqua.utils import schreiber_similarity
    rng = np.random.default_rng(0)
    dt, T = 0.1, 5000.
    N_iter = int(T / dt)
    sA = np.sort(rng.uniform(0, T, 100))
    sB = np.sort(rng.uniform(0, T, 100))
    bA, bB = (binarise_spikes(s[None], dt, N_iter)[0] for s in (sA, sB))   # padded widths can differ
    sig = np.array([1., 10., 100.])
    ref = [schreiber_similarity(bA, bB, sigma=s, dt=dt) for s in sig]
    assert np.allclose(schreiber_sweep(bA, bB, sig, dt), ref, atol=1e-2), (schreiber_sweep(bA, bB, sig, dt), ref)

    same = pair_metrics(sA, sA, dt, T)
    assert np.isclose(same['FT_distance'], 0) and np.isclose(same['FT_EMD'], 0) and np.isclose(same['peak_score'], 1)
    assert np.isclose(same['STTC_peak'], 1) and same['schreiber_sigma_08'] == SIGMAS[0]
    assert np.isclose(same['R_mean'], 1) and np.isclose(same['VS_AB'], 1)
    diff = pair_metrics(sA, sB, dt, T)
    assert diff['FT_EMD'] > 0 and diff['schreiber_auc'] < same['schreiber_auc'] and abs(diff['STTC_peak']) < 0.5
    print('analyse_spikes self-check passed')


if __name__ == '__main__':
    main()
