"""Self-checks for config parsing and network building. Run: python test_simulation.py"""
import numpy as np

import CF
import simulation as sim


def test_parse_value():
    assert sim.parse_value('5') == 5
    assert sim.parse_value('True') is True
    assert sim.parse_value('RS') == 'RS'
    assert sim.parse_value('threshold') == 'threshold'
    assert sim.parse_value('results/x.pickle') == 'results/x.pickle'
    assert len(sim.parse_value('linspace(0, 1, 4)')) == 4
    assert list(sim.parse_value('np.r_[0, linspace(10, 20, 2)]')) == [0, 10, 20]


def test_sweep_and_build():
    conf = {
        'run': {'T': '20', 'dt': '0.1', 'control': 'True'},
        'neuron.E1': {'preset': 'RS_res', 'f': '250', 'e': '0.2', 'I': '[100, 200]'},
        'neuron.E2': {'preset': 'RS_res', 'I': '150'},
        'syn.E1->E2': {'type': 'exc', 'w': '[1, 2, 3]'},
        'syn.E2->E1': {'type': 'inh', 'plastic': 'True', 'w': '7'},
    }
    spec, sweep = sim.parse(conf)
    assert list(sweep.columns) == ['E1.I', 'E1->E2.w'] and len(sweep) == 6   # ragged axes: 2 x 3

    _, _, _, drives, syns = sim.build(spec, sweep)
    assert np.allclose(syns[('E1', 'E2')].w_syn[:], sweep['E1->E2.w'])      # row order matches synapse index
    assert np.allclose(syns[('E2', 'E1')].w_syn[:], -7)                     # inhibitory stored negative
    assert np.allclose(drives['E1'], sweep['E1.I'])

    assert sim.rheobase(spec['neurons']['E1'], None) == 109.7              # preset value, autapse ignored
    cspec, csweep = sim.uncouple(spec, sweep)
    assert cspec['syns'] == {} and spec['syns'] and cspec['neurons']['E1']['f'] == 250   # autapse kept
    assert list(csweep.columns) == ['E1.I'] and list(csweep['E1.I']) == [100, 200]      # weight axis dropped
    sim.build(cspec, csweep)


def test_example_configs_parse():
    for name, n_sims in [('synchrony', 2000), ('shunting', 2000), ('bursting_identical', 101),
                         ('bursting_test200', 101), ('bursting_ou', 101)]:
        spec, sweep = sim.parse(CF.read_conf(f'configs/{name}.ini'))
        assert len(sweep) == n_sims, (name, len(sweep))
        assert isinstance(spec['run'].get('save_traces', False), bool), name
        assert isinstance(spec['run'].get('control', False), bool), name


if __name__ == '__main__':
    test_parse_value()
    test_sweep_and_build()
    test_example_configs_parse()
    print('all checks passed')
