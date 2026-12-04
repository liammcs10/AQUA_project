"""
Parameters and model assumptions shared by every micro-circuit simulation.
Any value here can be overridden per run in the config file.

Model assumptions
-----------------
- Neurons: Izhikevich-type AQUA neurons (batchAQUA.meetBrian), integrated with rk2.
  Units are implicit: v [mV], currents [pA], C [pF], time [ms]. All Brian2 variables are unitless.
- Autapse: `standard` type, so a spike gives w += f, delayed by tau, decaying at rate e.
- Control ([run] control / --control): the same neurons with every synapse removed (autapses kept),
  swept over the neuron axes only, giving each neuron's baseline firing for its drive.
- Synapses: instantaneous current jumps (no delay) that decay exponentially with t_exc / t_inh.
  Inhibitory weights are negative internally; configs give magnitudes.
- Connectivity: every sweep combination is an independent copy of the circuit. Each neuron
  population holds one neuron per combination, and synapses are connected `i == j`.
- Drive: constant current per neuron, optionally plus Ornstein-Uhlenbeck noise. One noise
  realisation per neuron (from `seed`) is shared by all sweep combinations, so the swept
  parameter is the only thing that differs between them.
- Initial state: v = X_START[0] mV, u = w = 0 for every neuron.
"""

# - - - neuron presets (config: preset = RS_res) - - -
# RS "resonator" (b > 0), used for E1 and E2 in all of the original ../micro-circuit scripts
RS_res = {'name': 'RS_res', 'C': 100, 'k': 0.7, 'v_r': -60, 'v_t': -40, 'v_peak': 35,
      'a': 0.03, 'b': 5, 'c': -50, 'd': 100, 'e': 0., 'f': 0., 'tau': 0.}

RS_int = {'name': 'RS_int', 'C': 100, 'k': 0.7, 'v_r': -60, 'v_t': -40, 'v_peak': 35,
      'a': 0.03, 'b': -2, 'c': -50, 'd': 100, 'e': 0., 'f': 0., 'tau': 0.}

RS_mid = {'name': 'RS_mid', 'C': 100, 'k': 0.7, 'v_r': -60, 'v_t': -40, 'v_peak': 35,
      'a': 0.03, 'b': 0.5, 'c': -50, 'd': 100, 'e': 0., 'f': 0., 'tau': 0.}

# fast-spiking interneuron; f = 0 so no autapse.
FS = {'name': 'FS', 'C': 20, 'k': 1, 'v_r': -55, 'v_t': -40, 'v_peak': 25,
      'a': 0.2, 'b': -2, 'c': -45, 'd': 0, 'e': 0.2, 'f': 0., 'tau': 0.}

PRESETS = {'RS_res': RS_res, 'RS_int': RS_int, 'RS_mid': RS_mid, 'FS': FS}
NEURON_KEYS = list(FS)      # keys passed to batchAQUA; every other neuron key is run/drive config

# rheobase [pA] of each preset without an autapse, from batchAQUA.get_threshold (highest non-spiking constant current)
RHEOBASE = {'RS_res': 109.7, 'RS_int': 51.4, 'RS_mid': 75.08, 'FS': 71.26}

# - - - simulation - - -
T = 5000                    # ms
DT = 0.1                    # ms
X_START = [-60, 0, 0]       # initial [v, u, w]
SEED = 0                    # numpy seed for OU noise and any random autapse delays

# - - - synapses - - -
T_EXC = 5                   # ms, excitatory decay constant
T_INH = 5                   # ms, inhibitory decay constant
THRESHOLD_OFFSET = 0        # pA, `I = threshold` drives at (rheobase - offset)

# - - - STDP (pair-based, used when plastic = True) - - -
TAUPRE = 20                 # ms
TAUPOST = 20                # ms
DA_PRE = 20                 # pA, max weight change per pairing
DA_POST_RATIO = 1.05        # dApost = -dApre * taupre/taupost * ratio  (slight depression bias)
W_MAX = 100                 # pA, weight magnitude clip
