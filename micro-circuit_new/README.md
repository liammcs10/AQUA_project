## __Micro-circuit *NEW*__

This directory builds and simulates networks of neurons from a user-defined config file.

The aim is to investigate synchrony, coherence, entrainment and shunting in micro-circuits of 2-3 neurons
in which one or more neurons has an autapse.

It mirrors and streamlines "../micro-circuit/", which serves as a testbed. Every old sweep script is now a config in `configs/`.

### __Running__

```bash
conda activate aqua
python main.py --sim --config configs/synchrony.ini                 # outfile taken from [run]
python main.py --sim --config configs/bursting_test200.ini --outfile results/b.pickle
python test_simulation.py                                           # self-checks
```

### __Files__

__main.py__ - entry point: CLI -> config -> `simulation.sim`.

__simulation.py__ - parses the config, expands the sweep, builds the Brian2 network, runs it and saves the output.

__equations.py__ - Brian2 equation strings: synaptic currents and static or STDP synapse rules (exc and inh).

__params.py__ - neuron presets (RS_res, RS_int, RS_mid, FS) and their rheobases, default constants, and the **model assumptions** (in its docstring).

__CF.py, CLI.py__ - read the config file and the command-line arguments.

__configs/__ - one file per experiment: `synchrony`, `shunting`, `bursting_{identical,test200,ou}`.

### __Config schema__

```ini
[run]
T = 5000                  ; ms
dt = 0.1                  ; ms
outfile = results/x.pickle
control = True            ; also run the uncoupled network (no synapses, autapses kept), neuron sweep axes only -> results/x_control.pickle (or pass --control)
save_traces = False       ; record v for all neurons (large)
seed = 0

[neuron.E1]               ; any name; one section per neuron
preset = RS_res           ; params.PRESETS; any neuron key below overrides it
f = 250
I = 200                   ; constant drive [pA], or `threshold`
noise_sigma = 0           ; optional OU noise (noise_theta)
; optional: t_exc, t_inh, threshold_offset, autapse_type, t_a1, t_a2, I_peak, autapse_mode, p1, p2

[syn.E1->E2]              ; one section per connection, pre->post
type = exc                ; exc | inh
plastic = False           ; True = STDP (constants in params.py, override in [stdp])
w = 56                    ; magnitude [pA]; inh is made negative automatically

[stdp]                    ; optional: TAUPRE, TAUPOST, DA_PRE, DA_POST_RATIO, W_MAX
```

**Sweeps:** each value is evaluated with `np` and `linspace` in scope, so you sweep a parameter by writing it as a list or array,
e.g. `I = linspace(120, 280, 20)` or `f = np.r_[0, linspace(10, 450, 100)]`. All axes are combined (Cartesian product),
and each combination is an independent copy of the circuit.

**Output pickle:** a dict with keys
- `config`: the raw config
- `sweep`: a DataFrame with one row per simulation and one column per swept key, e.g. `E1.I` or `E1->E2.w`
- `spikes`: `{neuron: padded spike-time array [ms], one row per simulation}`
- `traces`: `{time, v, drive}`, or None
- `T` and `dt`

### __Metrics__

```bash
python analyse_spikes.py results/synchrony.pickle [--pair E1 E2] [--outfile x.csv]   # standalone
python main.py --sim --analyse --config configs/synchrony.ini                        # after the simulation
python analyse_spikes.py                                                             # self-check
```

`analyse_spikes.analyse_spikes(pickle)` returns a DataFrame with one row per simulation (main run plus the uncoupled `_control` run if saved; control rows have NaN weight columns) and writes `<root>_metrics.csv`.
Info columns: `sim`, `control`, `STDP`, sweep columns, `<neuron>.f` / `<neuron>.I`, `T`, `dt`, `n_spikes_<A/B>`.
Metric columns (pair A, B, from `alignment_metrics.py`; NaN if either neuron fires < 2 spikes):
- `FT_distance`; `FT_EMD` (earth mover's distance between the spectra, Hz); `peak_score` (matched pairs, discounted by offset, / min(n1, n2): extra unmatched peaks are not penalised), `peak_n_matched`, `peak_match_fraction` (2·matched / (n1 + n2), does penalise unmatched peaks), `peak_mean_offset` (top 10 peaks, tol 2 Hz)
- `EMD_ctrl_<A/B>`: earth mover's distance (Hz) between each neuron's spectrum and its spectrum in the uncoupled control with the same neuron parameters (NaN on control rows)
- `R_mean`: time-averaged Kuramoto order parameter of the pair
- `schreiber_sigma_08`: smallest gaussian sigma (ms, logspace(-1, 3, 40)) with Schreiber > 0.8; `schreiber_auc`: area under Schreiber vs log10(sigma), normalised to [0, 1]
- `VS_BA`, `phase_BA` (B's spikes against A's cycle) and `VS_AB`, `phase_AB`
- `CI_peak`, `CI_peak_dt`, `STTC_peak`, `STTC_peak_dt`: maximum over coincidence windows logspace(-1, 2.5, 40) ms, capped at half the faster neuron's mean ISI (beyond that STTC tends to 1 spuriously)

### __Differences from ../micro-circuit (bugs fixed)__

- The E1->I and I->E1 weights were never set (the code assigned `syn_E2_I` / `syn_I_E2` twice), so they stayed at 0.
- I->E synapses used the excitatory rule, so the interneuron *excited* E1 and E2.
- `g_total = Syn_exc + Syn_inh`, so inhibition needs negative weights. Shunting's positive `w_inh` was excitatory.
- The STDP post rule clipped inhibitory weights to [0, w_max]. Excitatory and inhibitory synapses now have separate rules.
- Shunting never set E2's `t_exc` / `t_inh` (default 0), so the synaptic ODE divided by zero.
- The sweep index `l*N_w + m*N_e1 + n` was wrong for weight axes of unequal length. It is replaced by a product.
- When the old metric code is ported, check these: `LV_E2[k]` was indexed by peak instead of simulation, and shunting read `w_exc` for the I->E2 weight.
