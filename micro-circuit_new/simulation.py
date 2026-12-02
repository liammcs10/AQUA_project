"""
Builds and runs a micro-circuit from a config dictionary (CF.read_conf).

Config sections
---------------
[run]           T, dt, outfile, control (True = also run the uncoupled network as a baseline), save_traces, seed
[neuron.<NAME>] preset + overrides of params.PRESETS, drive I (number or `threshold`),
                noise_sigma, noise_theta, t_exc, t_inh, threshold_offset,
                autapse_type, t_a1, t_a2, I_peak, autapse_mode, p1, p2
[syn.<PRE>-><POST>]  type (exc|inh), plastic (True|False), w (magnitude, pA)
[stdp]          overrides of the STDP defaults in params.py

Any value written as a list/array (e.g. `linspace(20, 100, 10)`) is a sweep axis.
All axes are combined with itertools.product, one circuit copy per combination.
"""

import itertools
import os
import pickle

import numpy as np
import pandas as pd
from brian2 import (Network, SpikeMonitor, StateMonitor, Synapses, TimedArray,
                    defaultclock, ms, seed as brian_seed, start_scope)

from aqua.batchAQUA_general import batchAQUA
from aqua.stimulus import OU_current
from aqua.utils import convert_spikes_to_aqua

import equations
import params


# - - - - - - - - - - - - - - - - config parsing - - - - - - - - - - - - - - - - #

def parse_value(s):
    """Number, bool, list or array via eval; anything that fails to eval stays a string."""
    # shortcut: eval on a trusted local config; replace with a real parser if configs ever come from elsewhere.
    try:
        return eval(s, {'np': np, 'linspace': np.linspace, '__builtins__': {}})
    except Exception:
        return s.strip()


def is_sweep(v):
    return isinstance(v, (list, tuple, np.ndarray))


def parse(conf):
    """
    Split the config into run settings, neurons, synapses and STDP constants, and expand the sweep.

    Returns
    -------
    spec  : dict with keys 'run', 'neurons' {name: dict}, 'syns' {(pre, post): dict}, 'stdp'
    sweep : pd.DataFrame, one row per simulation, one column per swept key ('E1.f', 'E1->E2.w', ...)
    """
    spec = {'run': {}, 'neurons': {}, 'syns': {}, 'stdp': {}}
    axes = {}
    for section, items in conf.items():
        values = {k: parse_value(v) for k, v in items.items()}
        if section in ('run', 'stdp'):
            spec[section] = values
            continue
        kind, _, label = section.partition('.')
        if kind == 'neuron':
            preset = values.pop('preset', None)
            if preset is not None and preset not in params.PRESETS:
                raise ValueError(f"[{section}] unknown preset '{preset}', choose from {list(params.PRESETS)}")
            spec['neurons'][label] = {**params.PRESETS.get(preset, {}), **values}
        elif kind == 'syn':
            pre, post = label.split('->')
            spec['syns'][(pre, post)] = values
        else:
            raise ValueError(f"Unknown config section [{section}]")
        axes.update({f'{label}.{k}': np.asarray(v) for k, v in values.items() if is_sweep(v)})

    for (pre, post), s in spec['syns'].items():
        for n in (pre, post):
            if n not in spec['neurons']:
                raise ValueError(f"[syn.{pre}->{post}] refers to undefined neuron '{n}'")
        if s.get('type') not in ('exc', 'inh'):
            raise ValueError(f"[syn.{pre}->{post}] type must be exc or inh")
    for name, n in spec['neurons'].items():
        missing = [k for k in params.NEURON_KEYS if k not in n]
        if missing:
            raise ValueError(f"[neuron.{name}] missing {missing} (set a preset?)")

    sweep = pd.DataFrame(list(itertools.product(*axes.values())), columns=list(axes))
    if sweep.empty:
        sweep = pd.DataFrame(index=[0])     # no axes: a single simulation
    return spec, sweep


def column(sweep, label, key, value):
    """Per-simulation values of one config key: the sweep column if swept, else the scalar repeated."""
    col = f'{label}.{key}'
    return sweep[col].to_numpy() if col in sweep else np.full(len(sweep), value)


def uncouple(spec, sweep):
    """Copies of spec and sweep with every synapse removed (autapses kept), for the baseline-firing control.
    Only the neuron sweep axes are kept, since weights do nothing without synapses."""
    cols = [c for c in sweep if '->' not in c]
    sweep = sweep[cols].drop_duplicates().reset_index(drop=True) if cols else pd.DataFrame(index=[0])
    return {**spec, 'syns': {}}, sweep


# - - - - - - - - - - - - - - - - building - - - - - - - - - - - - - - - - - - - #

def rheobase(n, batch):
    """params.RHEOBASE of the neuron's preset; recomputed with get_threshold if the config overrides any preset parameter."""
    preset = params.PRESETS.get(n['name'])
    # the autapse (e, f, tau) only acts after the first spike, so it cannot change the rheobase
    if preset and n['name'] in params.RHEOBASE and all(
            np.all(np.asarray(n[k]) == preset[k]) for k in params.NEURON_KEYS if k not in ('e', 'f', 'tau')):
        return params.RHEOBASE[n['name']]
    threshold, _ = batch.get_threshold(idx=0)
    return float(np.squeeze(threshold))


def drive(label, n, sweep, batch, T, dt):
    """Input current TimedArray: constant per simulation, plus shared OU noise if noise_sigma > 0."""
    N = len(sweep)
    I = n.get('I', 0)
    if isinstance(I, str):
        if I != 'threshold':
            raise ValueError(f"[neuron.{label}] I must be a number, list or 'threshold'")
        I = rheobase(n, batch) - n.get('threshold_offset', params.THRESHOLD_OFFSET)
    I = column(sweep, label, 'I', I)
    sigma = column(sweep, label, 'noise_sigma', n.get('noise_sigma', 0))

    if not np.any(sigma):
        # constant drive: a single time step is enough, because TimedArray holds the last value
        return TimedArray(I[None, :], dt=T * ms, name=f'stim_{label}'), I

    theta = n.get('noise_theta', 0.2)
    if is_sweep(theta):
        raise ValueError("noise_theta cannot be swept (one shared noise realisation per neuron)")
    N_iter = int(T / dt)
    # OU is linear in (mu, sigma): I + sigma * unit-noise reproduces OU_current(y_0 = mu = I) for every sim
    unit = OU_current(N_iter, dt, 0., theta, np.zeros(N_iter), 1.)
    values = I[:, None] + sigma[:, None] * unit[None, :]
    return TimedArray(values.T, dt=dt * ms, name=f'stim_{label}'), values


def build(spec, sweep):
    """Create every Brian2 object. Returns (Network, spike monitors, state monitors, drives, synapses)."""
    run = spec['run']
    T, dt = run.get('T', params.T), run.get('dt', params.DT)
    N = len(sweep)
    start_scope()
    defaultclock.dt = dt * ms
    np.random.seed(run.get('seed', params.SEED))
    brian_seed(run.get('seed', params.SEED))

    objects, groups, spikemons, statemons, drives = [], {}, {}, {}, {}
    for label, n in spec['neurons'].items():
        df = pd.DataFrame({k: column(sweep, label, k, n[k]) for k in params.NEURON_KEYS})
        batch = batchAQUA(df)
        x_start = np.tile(n.get('x_start', params.X_START), (N, 1)).astype(float)
        batch.Initialise(x_start, np.zeros(N))

        stim, drives[label] = drive(label, n, sweep, batch, T, dt)
        aut_kwargs = {k: n[k] for k in ('autapse_type', 'autapse_mode') if k in n}
        aut_kwargs.update({k: column(sweep, label, k, n[k]) for k in ('t_a1', 't_a2', 'I_peak') if k in n})
        mode = n.get('autapse_mode', 'standard')
        for p in ('p1', 'p2'):      # delays need Brian units; erlang/poisson p2 is a stage count
            if p in n:
                aut_kwargs[p] = n[p] * ms if (p == 'p1' or mode in ('normal', 'uniform')) else n[p]
        G, *autapse_objs = batch.meetBrian(stimulus_name=stim, synapse_eq=equations.syn_eq, **aut_kwargs)

        G.t_exc = column(sweep, label, 't_exc', n.get('t_exc', params.T_EXC))
        G.t_inh = column(sweep, label, 't_inh', n.get('t_inh', params.T_INH))
        groups[label] = G
        spikemons[label] = SpikeMonitor(G)
        objects += [G, *autapse_objs, spikemons[label]]
        if run.get('save_traces', False):
            statemons[label] = StateMonitor(G, 'v', record=True)
            objects.append(statemons[label])

    stdp = {'TAUPRE': params.TAUPRE, 'TAUPOST': params.TAUPOST, 'DA_PRE': params.DA_PRE,
            'DA_POST_RATIO': params.DA_POST_RATIO, 'W_MAX': params.W_MAX}
    stdp.update({k.upper(): v for k, v in spec['stdp'].items()})
    namespace = {'taupre': stdp['TAUPRE'] * ms, 'taupost': stdp['TAUPOST'] * ms,
                 'dApre': stdp['DA_PRE'],
                 'dApost': -stdp['DA_PRE'] * stdp['TAUPRE'] / stdp['TAUPOST'] * stdp['DA_POST_RATIO'],
                 'w_max': stdp['W_MAX']}

    synapses = {}
    for (pre, post), s in spec['syns'].items():
        model, on_pre, on_post = equations.SYNAPSES[(s['type'], bool(s.get('plastic', False)))]
        S = Synapses(groups[pre], groups[post], model=model, on_pre=on_pre, on_post=on_post,
                     namespace=namespace, name=f'syn_{pre}_{post}')
        S.connect(condition='i == j')       # synapse k links copy k of pre to copy k of post
        sign = 1 if s['type'] == 'exc' else -1
        S.w_syn = sign * np.abs(column(sweep, f'{pre}->{post}', 'w', s.get('w', 0)))
        synapses[(pre, post)] = S
        objects.append(S)

    return Network(*objects), spikemons, statemons, drives, synapses


# - - - - - - - - - - - - - - - - running - - - - - - - - - - - - - - - - - - - - #

def run_one(spec, sweep, conf):
    """Simulate one network and return the output dictionary that gets pickled."""
    T = spec['run'].get('T', params.T)
    net, spikemons, statemons, drives, _ = build(spec, sweep)
    net.run(T * ms, report='text')
    out = {'config': conf, 'sweep': sweep, 'T': T, 'dt': spec['run'].get('dt', params.DT),
           'spikes': {k: convert_spikes_to_aqua(m.spike_trains()) for k, m in spikemons.items()},
           'traces': None}
    if statemons:
        out['traces'] = {'time': next(iter(statemons.values())).t / ms,
                         'v': {k: np.asarray(m.v) for k, m in statemons.items()},
                         'drive': drives}
    return out


def save(out, outfile):
    os.makedirs(os.path.dirname(outfile) or '.', exist_ok=True)
    with open(outfile, 'wb') as file:
        pickle.dump(out, file)
    print(f"Saved {outfile}")


def sim(args, conf):
    """Run the configured network (and its uncoupled control if --control or [run] control = True) and save to pickle."""
    spec, sweep = parse(conf)
    outfile = args.outfile or spec['run'].get('outfile')
    if not outfile:
        raise ValueError("Set [run] outfile in the config or pass --outfile")
    control = args.control or spec['run'].get('control', False)
    print(f"{len(sweep)} simulations, sweeping {list(sweep.columns) or 'nothing'}")

    out = run_one(spec, sweep, conf)
    save(out, outfile)

    if control:
        root, ext = os.path.splitext(outfile)
        cspec, csweep = uncouple(spec, sweep)
        print(f"Running control: uncoupled network (autapses kept), {len(csweep)} simulations")
        save(run_one(cspec, csweep, conf), f'{root}_control{ext}')
    return out
