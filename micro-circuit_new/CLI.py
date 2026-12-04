# Command line interface for the config-driven micro-circuit simulations.
import argparse

def command_line():
    parser = argparse.ArgumentParser(description = 'Builds and simulates a 2-3 neuron micro-circuit from a config file.',
                                    epilog = 'Author: L. McSweeney, 2025, UoS')

    parser.add_argument('--sim', help='Whether to run simulation', action = 'store_true')
    parser.add_argument('--config', help='Configuration file for the simulation', type = str)
    parser.add_argument('--control', help='Also run the uncoupled network (no synapses, autapses kept) as a baseline -> <outfile root>_control.pickle; same as [run] control = True', action = 'store_true')
    parser.add_argument('--analyse', help='After the simulation, compute alignment metrics (analyse_spikes.py) -> <outfile root>_metrics.csv', action = 'store_true')
    parser.add_argument('--outfile', help='output filename (.pickle); overrides [run] outfile in the config', type = str)

    args = parser.parse_args()

    return args



if __name__ == '__main__':
    print(command_line())
