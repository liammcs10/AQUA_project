"""
Here we will try to implement a simple change point analysis protocol using the AQUA model.

Injected current will contain 1 change point at a fixed time where the mean of the injected current will change. There will be a super imposed noise.
Alternatively (change = 'variance') the mean stays fixed and the variance of the noise jumps at the change point.

The question: Based on the spiking activity alone, is it possible to estimate the change point? How significant does the change point have to be? 

** Can the autapse help distinguish smaller changes in activity?

- What happens if multiple change points are present? 

ALGORITHMS:
    - OFFLINE:
        - FLUSS, SST, ESST...
    - ONLINE:
        - CUSUM, or neuron-based versions?


PARAMETERS TO VARY:
- The change in the mean (** CAN ALSO ADJUST THE STARTING CURRENT VALUE **)
- Variance of the noise (** WE CAN ALSO VARY THE TYPE OF NOISE **)
- compare across autapse parameters
- window size of the fluss_detector (How does it fare with more or less data to compare...?)

ALT. QUESTIONS:
    - what happens if multiple change points are present?
    - window size of the FLUSS detector

OUTPUTS:

Psychometric curve - does the autapse shift the curve to the left or right?
Distribution of change point times - Does the autapse give a better estimate overall?

"""
import warnings
warnings.filterwarnings("ignore", module = "stumpy")


import aqua

from aqua.batchAQUA_general import batchAQUA
from aqua.utils import *
from aqua.stimulus import *
from CP_functions import *

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from scipy.signal import convolve, windows
from tqdm import tqdm
import pickle
import sys
import os
import glob
import seaborn as sns
sns.set_theme()


from changepoynt.algorithms.fluss import FLUSS
from changepoynt.visualization.score_plotting import plot_data_and_score

import stumpy
from joblib import Parallel, delayed
from brian2 import start_scope, defaultclock, TimedArray, SpikeMonitor, StateMonitor, Network, ms



# neuron model (RS integrator)
RS = {'name': 'RS_ref', 'C': 100, 'k': 0.7, 'v_r': -60, 'v_t': -40, 'v_peak': 35,
     'a': 0.03, 'b': -2, 'c': -50, 'd': 100, 'e': 0., 'f': 0., 'tau': 0.}




def main():
    '''
    Run the estimate on many different parameter combinations.
    
    Parameters to vary : autapse (can make it narrower than that in other sims), height of change point, noise,
    window of the FLUSS analyser.

    We can also compare values for the raw spiking time series and also the ISI distribution.  

    '''

    # for now only vary the peak autapse current? 
    #f_values = np.array([0, 100, 150, 200, 220, 240, 260, 280, 300, 350, 400])
    f_values = np.concatenate([[0], np.arange(100, 410, 10)])      # f = 0 is the no-autapse baseline
    print(f_values)

    # what changes at the CP: 'mean' (step in the input current) or 'variance' (jump in the noise variance)
    CHANGE = os.environ.get('CHANGE', 'mean')
    # autapse model: 'mono' (monoexponential, batchAQUA) or 'biexp' (biexponential, brian2); tags every output file
    AUTAPSE = os.environ.get('AUTAPSE', 'mono')
    if AUTAPSE not in ('mono', 'biexp'):
        raise ValueError(f"AUTAPSE must be 'mono' or 'biexp', not {AUTAPSE!r}")

    if CHANGE == 'mean':
        # height of the change point
        #d_H = np.linspace(0, 50, 10)
        #d_H = np.linspace(0, 5, 10)
        #d_H = np.array([0, 1, 2, 3, 4, 5, 10, 12, 15, 18, 20, 25, 30, 40, 50])
        d_H = np.round(np.concatenate([np.arange(0, 10, 0.5), np.arange(10, 21, 1)]), 1)

        # noise variance (var = 0 dropped: every repeat would be the identical spike train)
        var = np.array([12.5, 25, 37.5, 50])
        #var = np.array([0])
    else:
        # jump in the noise variance at the CP [pA^2]; the mean stays at I_0
        d_H = np.array([0, 5, 10, 25, 50, 100, 150, 200])

        # noise variance before the CP
        var = np.array([0, 12.5, 25, 50])

    # FLUSS window size (in time steps)
    window = 300
    print(f"WINDOW: {window}")

    N_repeats = 250

    # protocol of CPA_population_random_init.ipynb: random initial state + high-noise warm-up (run extended by T_WARMUP)
    RANDOM_INIT, T_WARMUP, VAR_WARMUP = True, 500, 250     # -, ms, pA^2
    warm = dict(random_init = RANDOM_INIT, t_warmup = T_WARMUP, var_warmup = VAR_WARMUP,
                biexponential = AUTAPSE == 'biexp')

    tag = f'N{N_repeats}_{AUTAPSE}'
    #outfile = f'CPA_data_{tag}.pickle'
    #simulate_w_fluss(RS, f_values, d_H, var, window, N_repeats, outfile)

    # ISI / KS changepoint (spike times only)
    n_isi = 5       # ISIs per window (RS neuron fires ~4 Hz at I_0 = 60, so only ~6-12 ISIs before the CP)
    method = 'llr_pair'     # or 'ks', 'llr', 'edivisive_isi', 'edivisive_time', 'npid'
    spike_file = None   # None = simulate; or e.g. 'CPA_cusum_mean_N100_mono_spikes.pickle' to re-analyse saved spikes
    outfile = f'CPA_cusum_{CHANGE}_{tag}_{method}.pickle'
    spike_out = f'CPA_cusum_{CHANGE}_{tag}_spikes.pickle'

    # parallel runs: `python CPA_with_AQUA.py start stop` simulates repeats [start, stop) (spikes only),
    # `python CPA_with_AQUA.py merge` joins the parts into spike_out
    if len(sys.argv) > 1 and sys.argv[1] == 'merge':
        merge_spike_files(sorted(glob.glob(spike_out.replace('.pickle', '_r*.pickle'))), spike_out)
        return
    if len(sys.argv) == 3:
        start, stop = int(sys.argv[1]), int(sys.argv[2])
        simulate_w_cusum(RS, f_values, d_H, var, n_isi, stop, None, repeats_per_batch = 1, change = CHANGE,
                         spike_out = spike_out.replace('.pickle', f'_r{start}-{stop}.pickle'), rep_start = start, **warm)
        return

    simulate_w_cusum(RS, f_values, d_H, var, n_isi, N_repeats, outfile, repeats_per_batch = 1, method = method,
                     spike_file = spike_file, change = CHANGE, spike_out = spike_out, **warm)

    # CUSUM on population PSTHs of k random trials, from a saved spike file
    psth_cusum_analysis(spike_out, f'CPA_psth_{CHANGE}_{tag}_llr.pickle', method = 'llr')



def simulate_runs(model, f_values, d_H, var, N_repeats, T, changepoint, dt = 0.1,
                  I_0 = 60, noise_rate = 50, e = 0.2, tau = 2.0,
                  repeats_per_batch = 1, save_all = True, change = 'mean', rep_start = 0, random_init = False,
                  t_warmup = 0, var_warmup = 0, biexponential = False, t_a1 = 1., t_a2 = 5.):
    """
    Simulates every (repeat, var, H, f) combination with a noisy step current and yields
    the results one batch of repeats at a time (so full V traces never all sit in memory).

    change = 'mean':     the current steps from I_0 to I_0 + h at `changepoint` [ms];
                         noise is Gaussian with variance v throughout.
    change = 'variance': the mean stays at I_0 and the noise variance jumps from v to v + h
                         at `changepoint` (d_H is then the variance jump [pA^2]).
    - Noise is resampled at noise_rate [Hz] and held in between.
    - Within each (repeat, var, H) block every autapse strength f gets the same noisy current.

    Params:
        repeats_per_batch:  repeats stacked into one batchAQUA call (limits I_inj memory)
        save_all:           passed to batchAQUA.update_batch (False = spike times only)
        change:             'mean' or 'variance'
        rep_start:          first repeat index (repeats rep_start .. N_repeats-1 are simulated)
        random_init:        False = every neuron starts at (v, u, w) = (-60, 0, 0); True = each neuron draws
                            v_0 ~ U[-100, 20], u_0 ~ U[-100, 100], w_0 ~ U[-50, 50]
        t_warmup, var_warmup: noise variance is var_warmup [pA^2] for t < t_warmup [ms], then the condition's
                            own variance (mean unchanged). t_warmup should be < changepoint
        biexponential:      False = monoexponential autapse (batchAQUA.update_batch, decay rate e, jump f).
                            True = biexponential autapse via batchAQUA.meetBrian (brian2): f is the peak
                            autapse current I_peak, t_a1/t_a2 the rise/decay times [ms]; e is ignored, tau is still the delay
    Yields:
        reps:   list of repeat indices in this batch
        out:    (X, t, spikes) if save_all, else the NaN-padded spike time array
                Rows are ordered rep -> var -> H -> f (within a repeat, see find_idx).
    """
    if change not in ('mean', 'variance'):
        raise ValueError(f"change must be 'mean' or 'variance', not {change!r}")
    N_iter = int(T/dt)

    # create parameter dictionary
    params = []
    for f in f_values:
        temp_dict = model.copy()
        temp_dict['e'] = e
        temp_dict['tau'] = tau
        temp_dict['f'] = np.round(f, 2)
        params.append(temp_dict)

    N_neurons = len(params)
    N_sims = N_neurons * len(d_H) * len(var)    # rows per repeat, ordered var -> H -> f

    noise_steps = int(1/noise_rate * (1000/dt))
    num_unique = N_iter // noise_steps      # number of random numbers to sample
    post = np.arange(num_unique) * noise_steps * dt >= changepoint     # noise samples held after the CP
    warm = np.arange(num_unique) * noise_steps * dt < t_warmup         # noise samples held in the warm-up
    # biexp: the stimulus is constant over each noise sample, so brian gets one value per sample (200x less memory)
    if biexponential:
        assert N_iter % noise_steps == 0 and all(round(x / dt) % noise_steps == 0 for x in (changepoint, t_warmup)), \
            "biexponential needs T, changepoint and t_warmup on the noise grid (1/noise_rate)"
    width = num_unique if biexponential else N_iter

    # same neuron parameters for every (var, H) block and every repeat
    params_df = pd.DataFrame(params * (len(var) * len(d_H)))

    for r0 in range(rep_start, N_repeats, repeats_per_batch):
        reps = list(range(r0, min(r0 + repeats_per_batch, N_repeats)))
        print(f"Repeats {reps[0]}-{reps[-1]} of {N_repeats}")

        I_inj = np.zeros((width, len(reps) * N_sims)).T    # column-major: I_inj.T is contiguous, so brian's TimedArray needn't copy it
        for j, _ in enumerate(reps):
            for l, v in enumerate(var):
                for m, h in enumerate(d_H):
                    if change == 'mean':
                        step = step_current(N_iter, dt, y_0 = I_0, delay = changepoint, I_h = I_0 + h)
                        sd = np.sqrt(v)
                    else:
                        step = np.full(N_iter, float(I_0))
                        sd = np.where(post, np.sqrt(v + h), np.sqrt(v))
                    sd = np.where(warm, np.sqrt(var_warmup), sd)
                    unique_samples = np.random.normal(size = num_unique) * sd
                    WN = np.repeat(unique_samples, noise_steps)
                    idx = j * N_sims + l * N_neurons * len(d_H) + m * N_neurons
                    I_row = step + WN
                    I_inj[idx:idx+N_neurons, :] = I_row[::noise_steps] if biexponential else I_row     # same noise for all f in this block

        batch_df = pd.concat([params_df] * len(reps), ignore_index = True)
        if random_init:
            x_start = np.random.uniform([-100, -100, -50], [20, 100, 50], size = (len(batch_df), 3))
        else:
            x_start = np.full((len(batch_df), 3), fill_value = np.array([-60, 0, 0]))
        t_start = np.zeros(len(batch_df))

        batch = batchAQUA(batch_df)
        batch.Initialise(x_start, t_start)
        if biexponential:
            start_scope()
            defaultclock.dt = dt*ms
            stim = TimedArray(I_inj.T, dt = noise_steps*dt*ms)
            G, aut = batch.meetBrian(stim, autapse_type = 'biexponential',
                                     t_a1 = t_a1, t_a2 = t_a2, I_peak = batch.f)
            sm = SpikeMonitor(G)
            objs = [G, aut, sm]
            if save_all:
                sv = StateMonitor(G, ['v', 'u', 'w'], record = True)
                objs.append(sv)
            Network(*objs).run(N_iter*dt*ms, namespace = {})     # stimulus lives in the group namespace
            spk = pad_list([list(sm.spike_trains()[i]/ms) for i in range(len(batch_df))])
            out = (np.stack([sv.v, sv.u, sv.w], axis = 1), sv.t/ms, spk) if save_all else spk
        else:
            out = batch.update_batch(dt, N_iter, I_inj, SAVE_ALL = save_all)
        del I_inj

        yield reps, out


def simulate_w_fluss(model, f_values, d_H, var, window, N_repeats, outfile):
    """
    Changepoint detection with FLUSS on the membrane potential of every simulated neuron
    (T = 3000 ms, step at 1500 ms). One batch per repeat. Saves a DataFrame with one row
    per neuron per repeat.
    """
    T = 3000 # ms
    dt = 0.1
    changepoint = 1500 # ms

    cols = ['N', 'variance', 'step_height', 'autapse f', 'FLUSS window', 'CAC', 'change point']
    rows = []

    for reps, (X, t, _) in simulate_runs(model, f_values, d_H, var, N_repeats, T, changepoint, dt = dt):
        # calculate the arc crossings using parallel joblib functionality
        results = Parallel(n_jobs = -1)(
            delayed(process_single_row)(row, X, window, dt) for row in range(X.shape[0])
        )

        row_num = 0
        for rep in reps:
            for v in var:
                for h in d_H:
                    for f in f_values:
                        CAC, CP = results[row_num]
                        rows.append([rep, v, h, f, window, CAC, CP])
                        row_num += 1

    data_df = pd.DataFrame(rows, columns = cols)
    print(data_df.head())

    # save the dataframe
    with open(outfile, 'wb') as file:
        pickle.dump(data_df, file)

    return data_df


def simulate_w_cusum(model, f_values, d_H, var, n_isi, N_repeats, outfile,
                     stride = 1, repeats_per_batch = 5, t_discard = 200, method = 'ks', spike_file = None,
                     change = 'mean', spike_out = None, rep_start = 0, random_init = False, t_warmup = 0, var_warmup = 0,
                     biexponential = False, t_a1 = 1., t_a2 = 5.):
    """
    Changepoint detection for autaptic neurons from the ISI distribution of spikes.
    method = 'ks' (windowed KS test, default), 'llr' (log-likelihood-ratio CUSUM on fitted
    ISI distributions), 'llr_pair' (LLR on consecutive ISI pairs), or the reference-free
    'edivisive_isi', 'edivisive_time', 'npid', see cusum_analysis.
    change = 'mean' (step in the input current) or 'variance' (jump in the noise variance,
    d_H is then the variance jump [pA^2]), see simulate_runs.

    - Only spike times are simulated (SAVE_ALL = False), so much larger runs are possible.
    - For each condition (var, H, f) the ISIs of all repeats are pooled into two reference
      distributions: before and after the (known) changepoint.
    - A window of n_isi consecutive ISIs slides along each spike train. Each window is compared
      to both references with a KS test, d = KS(pre) - KS(post). The changepoint is the best
      single step fit to d (CUSUM argmin), see ks_window_cp in CP_functions.

    Params:
        n_isi:              number of ISIs per window
        stride:             window step (in ISIs)
        repeats_per_batch:  repeats stacked into one batchAQUA call (limits I_inj memory)
        t_discard:          spikes before this time [ms] are ignored (initial transient)
        spike_file:         None = simulate. Otherwise a '_spikes.pickle' from an earlier run, which
                            is re-analysed without simulating; f_values, d_H, var, N_repeats and the
                            changepoint are then taken from the file (model and the passed values are ignored),
                            and so is change (files without it are 'mean')
        spike_out:          where to save the spike times (default: outfile + '_spikes.pickle')
        biexponential, t_a1, t_a2: autapse model, see simulate_runs
        random_init, t_warmup, var_warmup: see simulate_runs; T and the changepoint are extended by t_warmup
        rep_start:          first repeat to simulate (N_repeats is then the stop index), see merge_spike_files.
                            outfile = None skips the CP analysis and returns the spikes dict
    Saves:
        outfile:                    DataFrame with one row per trial
        spike_out:                  raw spike times, to re-run the analysis without re-simulating
                                    (only written when simulating)
    """
    if spike_file is not None:
        with open(spike_file, 'rb') as file:
            saved = pickle.load(file)
        for name, passed in [('f_values', f_values), ('d_H', d_H), ('var', var), ('N_repeats', N_repeats)]:
            if not np.array_equal(np.asarray(passed), np.asarray(saved[name])):
                print(f"Note: using {name} from {spike_file}: {saved[name]}")
        spikes = saved['spikes']
        f_values, d_H, var = saved['f_values'], saved['d_H'], saved['var']
        N_repeats, changepoint = saved['N_repeats'], saved['changepoint']
        change = saved.get('change', 'mean')

    else:
        T = 10000 + t_warmup # ms
        dt = 0.1
        changepoint = 5000 + t_warmup # ms

        # spikes[(repeat, v, h, f)] = 1D array of spike times
        spikes = {}
        for reps, spike_arr in simulate_runs(model, f_values, d_H, var, N_repeats, T, changepoint, dt = dt,
                                             repeats_per_batch = repeats_per_batch, save_all = False,
                                             change = change, rep_start = rep_start, random_init = random_init,
                                             t_warmup = t_warmup, var_warmup = var_warmup,
                                             biexponential = biexponential, t_a1 = t_a1, t_a2 = t_a2):
            row = 0
            for rep in reps:
                for v in var:
                    for h in d_H:
                        for f in f_values:
                            if spike_arr.shape[1] > 0:
                                s = spike_arr[row]
                                spikes[(rep, v, h, f)] = s[~np.isnan(s)]
                            else:
                                spikes[(rep, v, h, f)] = np.array([])
                            row += 1

        if spike_out is None:
            spike_out = outfile.replace('.pickle', '') + '_spikes.pickle'
        with open(spike_out, 'wb') as file:
            pickle.dump({'spikes': spikes, 'f_values': f_values, 'd_H': d_H, 'var': var,
                         'N_repeats': N_repeats, 'changepoint': changepoint, 'dt': dt, 'T': T,
                         'change': change, 'rep_start': rep_start,
                         'random_init': random_init, 't_warmup': t_warmup, 'var_warmup': var_warmup,
                         'biexponential': biexponential, 't_a1': t_a1, 't_a2': t_a2}, file)
        if outfile is None:
            return spikes

    data_df = cusum_analysis(spikes, f_values, d_H, var, N_repeats, n_isi,
                             changepoint, stride = stride, t_discard = t_discard, method = method,
                             change = change)
    print(data_df.head())

    with open(outfile, 'wb') as file:
        pickle.dump(data_df, file)

    return data_df


def merge_spike_files(parts, out):
    """
    Joins '_spikes.pickle' parts from runs over disjoint repeat ranges (simulate_w_cusum with rep_start)
    into one spike file covering repeats 0 .. max stop, in the usual format.
    """
    saved = []
    for p in parts:
        with open(p, 'rb') as file:
            saved.append(pickle.load(file))
    ref = saved[0]
    spikes = {}
    for p, s in zip(parts, saved):
        for k in ('f_values', 'd_H', 'var'):
            assert np.array_equal(s[k], ref[k]), f"{p}: {k} differs from {parts[0]}"
        for k in ('changepoint', 'dt', 'T', 'change', 'random_init', 't_warmup', 'var_warmup', 'biexponential'):
            assert s.get(k) == ref.get(k), f"{p}: {k} differs from {parts[0]}"
        spikes.update(s['spikes'])

    N_repeats = max(s['N_repeats'] for s in saved)
    missing = [(rep, v, h, f) for rep in range(N_repeats) for v in ref['var'] for h in ref['d_H']
               for f in ref['f_values'] if (rep, v, h, f) not in spikes]
    assert not missing, f"{len(missing)} spike trains missing, e.g. {missing[:3]}"

    merged = {**ref, 'spikes': spikes, 'N_repeats': N_repeats, 'rep_start': 0}
    with open(out, 'wb') as file:
        pickle.dump(merged, file)
    print(f"Merged {len(parts)} parts -> {out}: {N_repeats} repeats, {len(spikes)} spike trains")
    return merged


MODEL_FREE_METHODS = ('ks', 'edivisive_isi', 'edivisive_time', 'npid')    # no fitted ISI distributions


def _cusum_condition(trials, h, changepoint, n_isi, stride, t_discard, method = 'ks'):
    """
    Builds the references for one condition (step height h) and finds the CP for each of its repeats.
    Returns (list of (CP, score, score per s), pre family, post family, divergences dict, post fit)
    where post fit = (post distribution, post reference) for the Fisher information across step heights.
    Families, post fit and the per-second / divergence values are None / NaN for MODEL_FREE_METHODS.
    The model-free distances (empirical_distances) between the pooled ISIs are computed for every method.
    """
    isis = [spike_isis(s, t_discard) for s in trials]
    pre_ref, post_ref = reference_isis(isis, changepoint)
    emp = empirical_distances(pre_ref, post_ref)

    # reference-free detectors ('ks' uses the references but fits no distributions)
    detect = {'ks':             lambda i, t: ks_window_cp(i, t, pre_ref, post_ref, n_isi, stride),
              'edivisive_isi':  lambda i, t: edivisive_isi_cp(i, t, 'isi'),
              'edivisive_time': lambda i, t: edivisive_isi_cp(i, t, 'time'),
              'npid':           npid_cp}
    if method in detect:
        res = [detect[method](isi, t_isi) + (np.nan,) for isi, t_isi in isis]
        div = dict.fromkeys(DIVERGENCE_KEYS + ('fisher local', 'fisher local per s'), np.nan)
        return res, None, None, {**div, **emp}, (None, post_ref)

    if method == 'llr':
        dist_pre, name_pre, _ = fit_isi_distribution(pre_ref)
        dist_post, name_post, _ = fit_isi_distribution(post_ref)
        div = distribution_divergences(dist_pre, dist_post, pre_ref, post_ref)
        res = []
        for isi, t_isi in isis:
            CP, score, t, l, _ = llr_cp(isi, t_isi, dist_pre, dist_post, return_trace = True)
            res.append((CP, score, evidence_rate(t, l, isi, CP)))
        post_fit = (dist_post, post_ref)

    elif method == 'llr_pair':
        pre_pairs, post_pairs = reference_pairs(isis, changepoint)
        dist_pre, name_pre, _ = fit_isi_pair_distribution(pre_pairs)
        dist_post, name_post, _ = fit_isi_pair_distribution(post_pairs)
        div = distribution_divergences(dist_pre, dist_post, pre_pairs, post_pairs, pairs = True)
        res = []
        for isi, t_isi in isis:
            CP, score, t, l, _ = llr_pair_cp(isi, t_isi, dist_pre, dist_post, return_trace = True)
            res.append((CP, score, evidence_rate(t, l, isi[1:], CP)))
        post_fit = (dist_post, post_pairs)

    else:
        raise ValueError(f"method must be one of {MODEL_FREE_METHODS + ('llr', 'llr_pair')}, not {method!r}")

    # local Fisher information about the input current, J ~ I h^2 for small h
    div['fisher local'] = div['divergence'] / h**2 if h != 0 else np.nan
    div['fisher local per s'] = div['divergence per s'] / h**2 if h != 0 else np.nan
    return res, name_pre, name_post, {**div, **emp}, post_fit


def _fisher_across_steps(d_H, post_fits, pairs = False):
    """
    Fisher information about the input current at I_0 + h for every step height, from finite
    differences between the post distributions of neighbouring step heights (one autapse f and variance):
        I(h_i) ~ J(post_{i-1}, post_{i+1}) / (h_{i+1} - h_{i-1})^2     (one-sided at the ends)
    IN
        post_fits:  {h: (post distribution, post reference)} from _cusum_condition
    OUT
        {h: (I per ISI, I per s)}, nats / pA^2
    """
    hs = np.sort(np.asarray(d_H))
    out = {}
    for i, h in enumerate(hs):
        lo, hi = hs[max(i - 1, 0)], hs[min(i + 1, len(hs) - 1)]
        if lo == hi:
            out[h] = (np.nan, np.nan)
            continue
        (dist_lo, ref_lo), (dist_hi, ref_hi) = post_fits[lo], post_fits[hi]
        div = distribution_divergences(dist_lo, dist_hi, ref_lo, ref_hi, pairs = pairs)
        out[h] = (div['divergence'] / (hi - lo)**2, div['divergence per s'] / (hi - lo)**2)
    return out


def cusum_analysis(spikes, f_values, d_H, var, N_repeats, n_isi, changepoint, stride = 1, t_discard = 200,
                   method = 'ks', change = 'mean'):
    """
    Runs the ISI changepoint analysis on a dict of spike trains (from simulate_w_cusum,
    or re-loaded from its _spikes.pickle). One parallel job per condition (var, H, f).
    change = 'mean':     H is the step height, saved as 'step_height' ('variance_step' = 0)
    change = 'variance': H is the noise variance jump, saved as 'variance_step' ('step_height' = 0).
                         The Fisher measures are then per unit variance, nats/pA^4
        method = 'ks':  windows of n_isi ISIs compared to the pre/post references with a KS test
        method = 'llr': per-ISI log-likelihood ratio under the best-fitting (BIC) gamma /
                        lognormal / inverse Gaussian / log-ISI mixture fit to each reference
        method = 'llr_pair': first-order Markov version; per-ISI log-likelihood ratio of
                        p(ISI_n | ISI_{n-1}) from 2D log-ISI mixtures (K = 1-3, BIC) fitted to
                        consecutive pairs; captures burst structure. n_isi and stride unused for both LLR methods
        method = 'edivisive_isi':  e-divisive (energy) best single split of each trial's ISI series, one point per ISI
        method = 'edivisive_time': the same on the ISI step function sampled every 10 ms (long ISIs weigh more)
        method = 'npid':           Non-Parametric Isolate-Detect (Anastasiou & Fryzlewicz 2025) on the ISI series;
                                   the strongest detection is the CP, score = its CUSUM / sqrt(log n) (0, CP NaN if none)
        The last three need no references (nor n_isi / stride); see CP_functions.
    """
    conditions = [(v, h, f) for v in var for h in d_H for f in f_values]

    results = Parallel(n_jobs = -1)(
        delayed(_cusum_condition)([spikes[(rep, v, h, f)] for rep in range(N_repeats)],
                                  h, changepoint, n_isi, stride, t_discard, method)
        for v, h, f in tqdm(conditions)
    )

    # Fisher information across step heights, one curve per (var, f)
    fisher = {}
    for v in var:
        for f in f_values:
            if method in MODEL_FREE_METHODS:
                fisher.update({(v, h, f): (np.nan, np.nan) for h in d_H})
                continue
            post_fits = {h: res[4] for (cv, h, cf), res in zip(conditions, results) if cv == v and cf == f}
            for h, I in _fisher_across_steps(d_H, post_fits, pairs = method == 'llr_pair').items():
                fisher[(v, h, f)] = I

    window = n_isi if method == 'ks' else np.nan
    rows = []
    for (v, h, f), (res, name_pre, name_post, div, _) in zip(conditions, results):
        h_mean, h_var = (h, 0.) if change == 'mean' else (0., h)
        for rep, (CP, score, score_s) in enumerate(res):
            rows.append([rep, v, h_mean, h_var, f, window, score, CP, method, name_pre, name_post, score_s,
                         div['divergence'], div['divergence per s'], div['KL post||pre'], div['KL pre||post'],
                         div['JS divergence'], div['fisher local'], div['fisher local per s'], *fisher[(v, h, f)],
                         *[div[k] for k in EMPIRICAL_KEYS]])

    # LLR methods only (NaN for 'ks'), all in nats:
    #   score per s:        evidence rate in this trial, mean(l) x firing rate on each side of the CP
    #   divergence:         Jeffreys divergence of the fitted pre/post distributions, per ISI (unclipped)
    #   divergence per s:   the same weighted by the pre/post firing rates
    #   KL post||pre:       KL(post || pre) per ISI, averaged over the post reference
    #   KL pre||post:       KL(pre || post) per ISI, averaged over the pre reference
    #   JS divergence:      Jensen-Shannon divergence of the pre/post distributions, per ISI (<= ln 2)
    #   fisher local:       Fisher information about the input current, divergence / h^2 [nats/pA^2] (NaN at h = 0)
    #                       (for change = 'variance': about the noise variance, [nats/pA^4])
    #   fisher local per s: the same from divergence per s
    #   fisher:             Fisher information at I_0 + h from the post distributions of neighbouring step heights
    #   fisher per s:       the same from divergence per s
    # All methods (model-free, from the pooled pre/post ISIs):
    #   KS distance:            two-sample KS statistic (0-1)
    #   energy distance:        energy distance of the ISIs [ms]
    #   energy distance (log):  energy distance of log(ISI), scale-free
    # variance is the noise variance before the CP; variance_step its jump at the CP
    cols = ['N', 'variance', 'step_height', 'variance_step', 'autapse f', 'ISI window', 'score', 'change point',
            'method', 'pre dist', 'post dist', 'score per s', 'divergence', 'divergence per s',
            'KL post||pre', 'KL pre||post', 'JS divergence', 'fisher local', 'fisher local per s',
            'fisher', 'fisher per s', *EMPIRICAL_KEYS]
    return pd.DataFrame(rows, columns = cols)


def _psth_condition(trials, changepoint, T, bin_ms, k_values, n_resamples, t_discard, method, n_win, seed):
    """
    PSTH version of _cusum_condition for one condition (var, H, f). For each k, builds n_resamples
    population PSTHs of k random trials, scores x = count + 1 (so empty bins have finite densities),
    pools the bins of all resamples into pre/post references and finds the CP of each resample.
    Returns a list of (k, resample, CP, score, score per s, pre family, post family, divergences dict).
    """
    rng = np.random.default_rng(seed)
    out = []
    for k in k_values:
        X, t_bin = psth_resamples(trials, k, n_resamples, bin_ms, T, t_discard, rng)
        X = X + 1.
        pre_ref, post_ref = reference_bins(X, t_bin, bin_ms, changepoint)
        div = dict.fromkeys(DIVERGENCE_KEYS, np.nan)
        div.update(empirical_distances(pre_ref, post_ref))
        name_pre = name_post = None

        if method == 'llr':
            dist_pre, name_pre, _ = fit_isi_distribution(pre_ref)
            dist_post, name_post, _ = fit_isi_distribution(post_ref)
            div.update(distribution_divergences(dist_pre, dist_post, pre_ref, post_ref, sample_ms = bin_ms))
            for n, x in enumerate(X):
                CP, score, t, l, _ = llr_cp(x, t_bin, dist_pre, dist_post, return_trace = True)
                out.append((k, n, CP, score, evidence_rate(t, l, np.full(len(l), bin_ms), CP), name_pre, name_post, div))
        elif method == 'ks':
            for n, x in enumerate(X):
                CP, score = ks_window_cp(x, t_bin, pre_ref, post_ref, n_win)
                out.append((k, n, CP, score, np.nan, None, None, div))
        elif method == 'fluss':
            for n, x in enumerate(X):
                CAC, t_peak = fluss_cp(x, n_win, bin_ms)
                out.append((k, n, t_discard + t_peak, CAC, np.nan, None, None, div))
        elif method in LIBRARY_METHODS:
            for n, x in enumerate(X):
                CP, score = library_cp(x, t_bin, bin_ms, method)
                out.append((k, n, CP, score, np.nan, None, None, div))
        else:
            raise ValueError(f"method must be 'llr', 'ks', 'fluss' or one of {list(LIBRARY_METHODS)}, not {method!r}")
    return out


def psth_cusum_analysis(spike_file, outfile, method = 'llr', bin_ms = 50, k_values = (5, 10, 25, 50),
                        n_resamples = 100, n_win = 5, t_discard = 200, seed = 0):
    """
    Change point detection on population PSTHs instead of single-trial ISIs, from a saved
    '_spikes.pickle' (simulate_w_cusum). For every condition (var, H, f) and population size k,
    n_resamples PSTHs are built from k random trials (of the N_repeats), binned at bin_ms from
    t_discard to T, and the CP of each is estimated:
        method = 'llr':   per-bin log-likelihood ratio of (count + 1) under the best-fitting (BIC)
                          family from fit_isi_distribution, CUSUM argmin (llr_cp)
        method = 'ks':    windows of n_win bins compared to the pre/post references (ks_window_cp)
        method = 'fluss': FLUSS on the PSTH with a window of n_win bins; score = CAC (fluss_cp)
        method in LIBRARY_METHODS ('sst', 'esst', 'ulsif', 'rulsif', 'edivisive'): library detectors,
                          argmax of the score trace or best energy split (library_cp)
    References pool the bins of all resamples of a condition, so (as in the ISI pipeline) they
    include the PSTH being scored. CP resolution is one bin.
    Saves and returns a DataFrame with one row per resample (N) per k per condition.
    """
    with open(spike_file, 'rb') as file:
        saved = pickle.load(file)
    spikes, f_values, d_H, var = saved['spikes'], saved['f_values'], saved['d_H'], saved['var']
    N_repeats, changepoint, T = saved['N_repeats'], saved['changepoint'], saved['T']
    change = saved.get('change', 'mean')

    conditions = [(v, h, f) for v in var for h in d_H for f in f_values]
    results = Parallel(n_jobs = -1)(
        delayed(_psth_condition)([spikes[(rep, v, h, f)] for rep in range(N_repeats)], changepoint, T, bin_ms,
                                 k_values, n_resamples, t_discard, method, n_win, [seed, i])
        for i, (v, h, f) in enumerate(tqdm(conditions))
    )

    rows = []
    for (v, h, f), res in zip(conditions, results):
        h_mean, h_var = (h, 0.) if change == 'mean' else (0., h)
        for k, n, CP, score, score_s, name_pre, name_post, div in res:
            rows.append([n, k, v, h_mean, h_var, f, bin_ms, score, CP, method, name_pre, name_post, score_s,
                         *[div[c] for c in DIVERGENCE_KEYS], *[div[c] for c in EMPIRICAL_KEYS]])
    # divergences are per bin (divergence per s: per second); NaN for all but 'llr'
    cols = ['N', 'k', 'variance', 'step_height', 'variance_step', 'autapse f', 'bin_ms', 'score', 'change point',
            'method', 'pre dist', 'post dist', 'score per s', *DIVERGENCE_KEYS, *EMPIRICAL_KEYS]
    df = pd.DataFrame(rows, columns = cols)

    with open(outfile, 'wb') as file:
        pickle.dump(df, file)
    return df


if __name__ == "__main__":
    main()
