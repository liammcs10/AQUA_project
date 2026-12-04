"""
Builds and simulates a micro-circuit from a config file.

    python main.py --sim --config configs/synchrony.ini [--outfile results/x.pickle] [--analyse]

Equations live in equations.py, shared constants and model assumptions in params.py,
and the network is built in simulation.py. Spikes (and optional traces) are saved to a pickle.
With --analyse, alignment metrics are then computed (analyse_spikes.py) and saved to <outfile root>_metrics.csv.
"""

import os

import CF
import CLI
import simulation
import analyse_spikes


def main():
    args = CLI.command_line()
    if not args.sim:
        print("Nothing to do: pass --sim to run a simulation (see --help).")
        return
    if args.config is None:
        raise SystemExit("No config file passed (--config)")

    conf = CF.read_conf(args.config)
    if not conf:
        raise SystemExit(f"Config '{args.config}' is empty or missing")
    simulation.sim(args, conf)

    if args.analyse:
        outfile = args.outfile or simulation.parse_value(conf['run']['outfile'])
        df = analyse_spikes.analyse_spikes(outfile)
        csv = f'{os.path.splitext(outfile)[0]}_metrics.csv'
        df.to_csv(csv, index=False)
        print(f'Saved {csv} ({len(df)} rows)')


if __name__ == '__main__':
    main()
