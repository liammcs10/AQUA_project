#!/bin/bash
# N250 sims (random init + 500 ms warm-up at 250 pA^2), then ISI CUSUM (llr_pair, edivisive_isi) and PSTH edivisive / esst.
# Run from changepoint_analysis/. AUTAPSE=mono|biexp picks the autapse model (tags all files), CHANGES the change types.
#   e.g. AUTAPSE=biexp CHANGES=mean bash run_N250.sh
set -e
PY=/home/liam/anaconda3/envs/aqua/bin/python
export AUTAPSE=${AUTAPSE:-mono}
CHANGES=${CHANGES:-"mean variance"}
TAG=N250_${AUTAPSE}
for C in $CHANGES; do
  echo "=== simulate $C $TAG $(date)"
  for r in "0 63" "63 126" "126 189" "189 250"; do
    CHANGE=$C $PY CPA_with_AQUA.py $r > sim_${TAG}_${C}_r${r// /-}.log 2>&1 &
  done
  for j in $(jobs -p); do wait $j; done   # fail the script if any part failed
  CHANGE=$C $PY CPA_with_AQUA.py merge
done
for C in $CHANGES; do
  for m in llr_pair edivisive_isi; do
    echo "=== isi $C $m $(date)"
    $PY -c "from CPA_with_AQUA import simulate_w_cusum as s; s(None, None, None, None, 5, None, 'CPA_cusum_${C}_${TAG}_${m}.pickle', repeats_per_batch=1, t_discard=500, method='$m', spike_file='CPA_cusum_${C}_${TAG}_spikes.pickle')" > cusum_${TAG}_${C}_${m}.log 2>&1
  done
  for m in edivisive esst; do
    echo "=== psth $C $m $(date)"
    $PY -c "from CPA_with_AQUA import psth_cusum_analysis as p; p('CPA_cusum_${C}_${TAG}_spikes.pickle', 'CPA_psth_${C}_${TAG}_${m}_bin25.pickle', method='$m', bin_ms=25, t_discard=500)" > psth_${TAG}_${C}_${m}.log 2>&1
  done
done
echo "=== done $(date)"
