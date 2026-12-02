"""
Metrics for how well two neurons' activity aligns.

    preprocess_fft / FT_distance   - distance between two normalised power spectra
    get_top_fft_peaks / peak_alignment - how well the top spectral peaks of two neurons line up
    schreiber_similarity           - re-exported from aqua.utils
    calculate_neuron_phase / calculate_order_parameter - Kuramoto phase and order parameter
    vector_strength_spikes / correlation_index / STTC - spike-time synchrony between two trains

Spectral functions copied from micro-circuit/FT_metrics.py, phase functions from micro-circuit/functions.py.
Spike times and dt are in ms.
"""

import numpy as np
from scipy.signal import butter, sosfilt, find_peaks, csd, welch, vectorstrength
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance

from aqua.utils import schreiber_similarity, binarise_spikes   # noqa: F401 (re-exported)


""" ============ POWER SPECTRA =============== """


def preprocess_fft(bin_spikes, dt, max_spike_freq=100, gauss_sigma=2.0, FILTER=True):
    """
    Pre-processing for the fft peak finding and FT_distance: mean removal, low-pass Butterworth,
    power spectrum up to 1.1*max_spike_freq, unit L2 norm, gaussian smoothing.

    Returns (gauss_psd, fft_freqs).
    """
    # subtract the mean to remove 0 peak (not in place, so the caller's spike train is untouched)
    bin_spikes = bin_spikes - np.mean(bin_spikes)

    if FILTER:
        bw_filter = butter(N=10, Wn=max_spike_freq, btype='lowpass', fs=1000/dt, output='sos')
        filtered_spikes = sosfilt(bw_filter, bin_spikes)
    else:
        filtered_spikes = bin_spikes

    fft = np.fft.fft(filtered_spikes)
    freq = np.fft.fftfreq(len(filtered_spikes), d=dt/1000)

    n_freq = len(freq[(freq >= 0.) & (freq <= 1.1*max_spike_freq)])
    fft_freqs = freq[:n_freq]

    psd = np.abs(fft[:n_freq]) ** 2
    psd /= np.linalg.norm(psd)

    gauss_psd = gaussian_filter(psd, sigma=gauss_sigma)

    return gauss_psd, fft_freqs


def FT_distance(psd1, psd2):
    '''
    L1 distance between two power spectra returned by preprocess_fft (same dt, T and max_spike_freq).
    0 = identical spectra; larger = less alike.
    '''
    assert psd1.shape == psd2.shape, "Spectra must come from spike trains of the same length and dt"
    return np.sum(np.abs(psd1 - psd2))

def get_FT_EMD(fft_freqs1, fft_freqs2, psd1, psd2):
    ''' Returns the Earth mover's distance between the two power spectra '''

    return wasserstein_distance(fft_freqs1, fft_freqs2, psd1, psd2)


def control_EMD(spikes, spikes_control, dt, N_iter):
    '''
    Earth mover's distance (Hz) between a neuron's power spectrum in the coupled network and in its
    uncoupled control (same neuron parameters, no synapses): how far coupling shifts its spectrum.
    spikes, spikes_control: NaN-padded spike times (ms). NaN if either train has < 2 spikes.
    '''
    if min(np.sum(~np.isnan(spikes)), np.sum(~np.isnan(spikes_control))) < 2:
        return np.nan
    psd, freqs = preprocess_fft(binarise_spikes(spikes[None], dt, N_iter)[0], dt)
    psd_control, _ = preprocess_fft(binarise_spikes(spikes_control[None], dt, N_iter)[0], dt)
    return get_FT_EMD(freqs, freqs, psd, psd_control)


def get_top_fft_peaks(fft_values, fft_freqs, min_freq=0, num_peaks=1, prominence=0.005):
    """
    Top num_peaks peaks (by height) of a spectrum. Returns (peak_freqs, peak_heights), tallest first.
    """
    positive_mask = fft_freqs >= min_freq
    freqs_filtered = fft_freqs[positive_mask]
    magnitudes = np.abs(fft_values[positive_mask])

    peak_indices, _ = find_peaks(magnitudes, prominence=prominence)

    found_freqs = freqs_filtered[peak_indices]
    found_heights = magnitudes[peak_indices]

    top_indices = np.argsort(found_heights)[::-1][:num_peaks]

    return found_freqs[top_indices], found_heights[top_indices]


def peak_alignment(psd1, psd2, freqs, num_peaks=5, tol=2.0, min_freq=0.5, prominence=0.005):
    '''
    How well the top spectral peaks of two neurons line up.

    Peaks of the two spectra are paired one-to-one so the total frequency offset is minimal
    (Hungarian assignment); a pair counts as aligned only if its offset is <= tol (Hz).
    Unequal peak counts are fine: extra peaks stay unmatched.

    alignment score = sum_matched (1 - |df| / tol)  /  min(n1, n2)

    Peak heights are ignored (they only decide which peaks are the top num_peaks).
    Each matched pair contributes up to 1, discounted linearly by how far apart the peaks are.
    Normalising by the smaller peak count means extra, unmatched peaks are not penalised
    (a subset of the other spectrum's peaks scores 1); match_fraction still reflects them.
    1 = every peak of the sparser spectrum has an exact partner, 0 = no peak within tol of another.

    Returns a dict:
        score          alignment score in [0, 1]
        n_matched      number of aligned pairs
        match_fraction 2*n_matched / (n1 + n2), fraction of all peaks that found a partner
        mean_offset    mean |df| (Hz) over aligned pairs (nan if none) = misalignment of the peaks that do align
        pairs          list of (f1, f2) aligned frequencies
        peaks1, peaks2 (freqs, heights) of each spectrum
    '''
    f1, h1 = get_top_fft_peaks(psd1, freqs, min_freq, num_peaks, prominence)
    f2, h2 = get_top_fft_peaks(psd2, freqs, min_freq, num_peaks, prominence)

    out = dict(score=0., n_matched=0, match_fraction=0., mean_offset=np.nan, pairs=[],
               peaks1=(f1, h1), peaks2=(f2, h2))
    if len(f1) == 0 or len(f2) == 0:
        return out

    cost = np.abs(f1[:, None] - f2[None, :])
    # pairs beyond tol get a huge cost so they never displace a valid match
    rows, cols = linear_sum_assignment(np.where(cost <= tol, cost, 1e9))
    keep = cost[rows, cols] <= tol
    rows, cols = rows[keep], cols[keep]
    if len(rows) == 0:
        return out

    offsets = cost[rows, cols]
    out['score'] = np.sum(1 - offsets / tol) / min(len(f1), len(f2))
    out['n_matched'] = len(rows)
    out['match_fraction'] = 2 * len(rows) / (len(f1) + len(f2))
    out['mean_offset'] = offsets.mean()
    out['pairs'] = list(zip(f1[rows], f2[cols]))
    return out


def coherence(x, y, dt, seg_ms=1000., max_freq=100.):
    '''
    Magnitude coherence of two spike trains (binary, same length and dt in ms):

        k(f) = |S_xy(f)| / sqrt(S_xx(f) * S_yy(f))

    Spectra are Welch estimates over segments of seg_ms (frequency resolution 1000/seg_ms Hz).
    k is in [0, 1]: 1 = a fixed phase/amplitude relation at that frequency, 0 = unrelated.
    Returns (freqs, k) up to max_freq; k is nan where either train has no power.
    '''
    fs, nperseg = 1000 / dt, int(round(seg_ms / dt))
    freqs, Sxy = csd(x, y, fs=fs, nperseg=nperseg)
    _, Sxx = welch(x, fs=fs, nperseg=nperseg)
    _, Syy = welch(y, fs=fs, nperseg=nperseg)
    with np.errstate(divide='ignore', invalid='ignore'):
        k = np.abs(Sxy) / np.sqrt(Sxx * Syy)
    keep = freqs <= max_freq
    return freqs[keep], k[keep]


""" ============ ORDER PARAMETER =============== """


def calculate_neuron_phase(spikes, dt, N_iter):
    '''
    Calculate the 'phase' of each neuron in time.

    phi(t) = 2*pi*m + 2*pi*(t - t_m)/(t_m+1 - t_m)

    spikes: NaN-padded array (neurons x spikes) of spike times, same units as dt.
    Phase is NaN before a neuron's first spike and after its last spike.
    '''
    t = np.arange(N_iter) * dt
    phi = np.full((len(spikes), N_iter), np.nan)

    for n, row in enumerate(spikes):
        spk = np.sort(row[~np.isnan(row)])
        m = np.searchsorted(spk, t, side='right') - 1   # index of last spike <= t
        ok = (m >= 0) & (m < len(spk) - 1)
        phi[n, ok] = 2 * np.pi * m[ok] + 2 * np.pi * (t[ok] - spk[m[ok]]) / (spk[m[ok] + 1] - spk[m[ok]])

    return phi


def calculate_order_parameter(phi):
    '''
    Returns the order parameter R(t) as a measure of synchrony as defined by Kuramoto (1984)

    R(t) = | (1/N) * sum_j exp(i*phi_j(t)) |, between 0 (asynchronous) and 1 (synchronous).
    '''
    return np.abs(np.mean(np.exp(1j * phi), axis=0))


''' ============= PHASE SYNCHRONY ============== '''

def vector_strength_spikes(spikes_obs, spikes_ref, dt, N_iter):
    '''
    Calculate the vector strength between 2 spike trains.

    Params
    ======

    spikes:     the array of spike times for which the vector strength is calculated
    period:     the period extracted from the other neuron's spike train

    '''

    # 1. calculate the phase of the spike relative to the reference spike train
    spikes_obs = spikes_obs[~np.isnan(spikes_obs)]
    spikes_ref = spikes_ref[~np.isnan(spikes_ref)]
    phases = np.full(len(spikes_obs), np.nan)     # NaN for obs spikes outside the reference train
    for n, spk in enumerate(spikes_obs):
        before, after = spikes_ref[spikes_ref <= spk], spikes_ref[spikes_ref > spk]  # strict > so coincident spikes give phase 0, not 0/0
        if len(before) == 0 or len(after) == 0:
            continue
        ref_1, ref_2 = before[-1], after[0]
        phases[n] = 2 * np.pi * (spk - ref_1) / (ref_2 - ref_1)

    # 2 . average the vectors

    VS = np.sqrt( (np.nanmean(np.cos(phases))) ** 2 + (np.nanmean(np.sin(phases))) ** 2)

    return VS, phases


def correlation_index(spikes_A, spikes_B, dt, T):
    '''
    Calculate the correlation index between spike trains A and B defined as 

    I_AB = (N_AB * T) / (N_A * N_B * 2dt)

    dt is the coincidence window (not the simulation step). I_AB = 1 for independent
    trains, > 1 for synchronous firing, < 1 for avoidance.
    '''
    spikes_A = spikes_A[~np.isnan(spikes_A)]
    spikes_B = spikes_B[~np.isnan(spikes_B)]
    N_A = len(spikes_A)
    N_B = len(spikes_B)
    N_AB = sum(np.sum(np.abs(spikes_B - a) <= dt) for a in spikes_A)   # number of A-B pairs within +-dt

    return (N_AB * T) / (N_A * N_B * 2 * dt)


def STTC(spikes_A, spikes_B, dt, T):
    '''
    Calculate the spikes time tiling coefficient between 2 spikes trains defined as 

    STTC = 0.5 * (((P_A - T_B) / (1 - P_A*T_B)) + ((P_B - T_A) / (1 - P_B*T_A)))

    T_A, T_B = the proportion of time in T which falls within +- dt of a spikes from A/B, respectively
    P_A, P_B = the proportion of spikes from A/B which fall within +- dt of a spikes from B/A, respectively

    '''
    spikes_A = np.sort(spikes_A[~np.isnan(spikes_A)])
    spikes_B = np.sort(spikes_B[~np.isnan(spikes_B)])
    if len(spikes_A) == 0 or len(spikes_B) == 0:
        return np.nan

    def tiled_fraction(spk):
        # union of [s-dt, s+dt] clipped to [0, T]: overlapping tiles share their gap
        return (min(spk[0], dt) + np.sum(np.minimum(np.diff(spk), 2 * dt)) + min(T - spk[-1], dt)) / T

    def coincident_fraction(spk, other):
        # fraction of spk with a spike of `other` within +-dt (nearest neighbour via searchsorted)
        idx = np.searchsorted(other, spk)
        left = np.abs(spk - other[np.clip(idx - 1, 0, len(other) - 1)])
        right = np.abs(other[np.clip(idx, 0, len(other) - 1)] - spk)
        return np.mean(np.minimum(left, right) <= dt)

    T_A, T_B = tiled_fraction(spikes_A), tiled_fraction(spikes_B)
    P_A, P_B = coincident_fraction(spikes_A, spikes_B), coincident_fraction(spikes_B, spikes_A)
    # shortcut: 0/0 when a train tiles the whole recording (P=T=1) gives NaN; shrink dt if that happens
    return 0.5 * ((P_A - T_B) / (1 - P_A * T_B) + (P_B - T_A) / (1 - P_B * T_A))


if __name__ == '__main__':
    # self-check of peak_alignment on synthetic spectra
    freqs = np.linspace(0, 100, 2001)
    bump = lambda f0, h=1.: h * np.exp(-(freqs - f0)**2 / 0.5)
    a = bump(10) + bump(20, .5) + bump(30, .3)

    assert np.isclose(peak_alignment(a, a, freqs)['score'], 1.)
    shifted = peak_alignment(a, bump(10.5) + bump(20.5, .5) + bump(30.5, .3), freqs)
    assert shifted['n_matched'] == 3 and np.isclose(shifted['mean_offset'], 0.5) and 0.5 < shifted['score'] < 1
    missing = peak_alignment(a, bump(10), freqs)    # unequal peak counts
    assert missing['n_matched'] == 1 and np.isclose(missing['match_fraction'], 0.5)
    assert np.isclose(missing['score'], 1.)                # subset of peaks: not penalised (min normalisation)
    assert peak_alignment(a, bump(60), freqs)['score'] == 0.
    # far-off peaks must not steal a valid match (regression: 31.8 vs 31.87 Hz went unmatched)
    assert peak_alignment(bump(16) + bump(32) + bump(48), bump(11) + bump(21) + bump(32.1), freqs)['n_matched'] == 1
    assert FT_distance(a / np.linalg.norm(a), a / np.linalg.norm(a)) == 0.
    # control_EMD: same train -> 0, faster train -> spectrum shifted up, too few spikes -> NaN
    reg10, reg20 = np.arange(5., 5000, 100.), np.arange(5., 5000, 50.)    # 10 Hz and 20 Hz, ms
    assert np.isclose(control_EMD(reg10, reg10, 0.1, 50000), 0.) and control_EMD(reg20, reg10, 0.1, 50000) > 1.
    assert np.isnan(control_EMD(np.array([5., np.nan]), reg10, 0.1, 50000))
    # coherence: identical trains -> 1, independent random trains -> well below 1
    rng = np.random.default_rng(0)
    x, y = (rng.random((2, 100000)) < 0.01).astype(float)
    _, k_same = coherence(x, x, dt=0.1)
    _, k_rand = coherence(x, y, dt=0.1)
    assert np.allclose(k_same[1:], 1.) and np.nanmean(k_rand) < 0.5
    # STTC: identical -> 1, independent -> ~0, never coincident (P=0) -> -T (tiles cover 10% here)
    sA = np.sort(rng.uniform(0, 1e5, 1000)); sB = np.sort(rng.uniform(0, 1e5, 1000))
    assert np.isclose(STTC(sA, sA, 5., 1e5), 1.) and abs(STTC(sA, sB, 5., 1e5)) < 0.1
    grid = np.arange(50., 1e5, 100.)
    assert np.isclose(STTC(grid, grid + 50., 5., 1e5), -0.1, atol=1e-3)  # last tile clipped at T
    print('alignment_metrics self-check passed')
