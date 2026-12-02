"""
Brian2 equation strings shared by every micro-circuit simulation.

Sign convention: batchAQUA.meetBrian adds `g_total = Syn_exc + Syn_inh` to dv/dt,
so excitatory weights are >= 0 and inhibitory weights are <= 0. simulation.py sets the
sign from the synapse `type`; configs always give weight magnitudes.

Synaptic weights are called `w_syn` because the neuron already has a variable `w`
(the autaptic current).
"""

# appended to each NeuronGroup by batchAQUA.meetBrian(synapse_eq = syn_eq)
# exponentially decaying synaptic currents [pA], time constants in ms (unitless)
syn_eq = """
    dSyn_exc/dt = -(Syn_exc/t_exc)/ms : 1
    t_exc : 1
    dSyn_inh/dt = -(Syn_inh/t_inh)/ms : 1
    t_inh : 1
    g_total = Syn_exc + Syn_inh : 1
"""

# - - - static synapses (instantaneous jump, no delay) - - -
model_static = '''w_syn : 1'''
on_pre_exc = '''Syn_exc += w_syn'''
on_pre_inh = '''Syn_inh += w_syn'''

# - - - pair-based STDP - - -
# taupre, taupost, dApre, dApost, w_max come from the Synapses namespace (params.py / [stdp]).
model_stdp = '''
w_syn : 1
dApre/dt = -Apre / taupre : 1 (event-driven)
dApost/dt = -Apost / taupost : 1 (event-driven)
'''
on_pre_stdp_exc = '''
Syn_exc += w_syn
Apre += dApre
w_syn = clip(w_syn + Apost, 0, w_max)
'''
on_post_stdp_exc = '''
Apost += dApost
w_syn = clip(w_syn + Apre, 0, w_max)
'''
# inhibitory rule mirrors the excitatory one on |w_syn|: pre-before-post strengthens inhibition.
on_pre_stdp_inh = '''
Syn_inh += w_syn
Apre += dApre
w_syn = clip(w_syn - Apost, -w_max, 0)
'''
on_post_stdp_inh = '''
Apost += dApost
w_syn = clip(w_syn - Apre, -w_max, 0)
'''

# (model, on_pre, on_post) for each (type, plastic) combination
SYNAPSES = {
    ('exc', False): (model_static, on_pre_exc, None),
    ('inh', False): (model_static, on_pre_inh, None),
    ('exc', True): (model_stdp, on_pre_stdp_exc, on_post_stdp_exc),
    ('inh', True): (model_stdp, on_pre_stdp_inh, on_post_stdp_inh),
}
