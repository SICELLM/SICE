#!/usr/bin/env bash
# End-to-end plan selection (paper Section 4.5, Table 7).
#
# For every (workload, method, seed): train the cost model on the training queries, score every distinct
# candidate plan of every test query, and execute (replay) the plan with the lowest estimate. A second run
# (--init-from) reloads the trained model and only scores, which gives the selection time on an otherwise
# idle GPU. Results: data/plan_selection/results/<run>/ and <run>_retime/.
#
# Usage (from the repository root):
#   bash experiments/plan_selection/run_plan_selection.sh                 # everything
#   WORKLOADS=stack METHODS="sice_bert4 bao" SEEDS_STACK=42 bash experiments/plan_selection/run_plan_selection.sh
# Environment: WORKLOADS (jobd stack), METHODS (sice_bert2 sice_sentbert sice_bert4 bao qf aimai e2e),
#              SEEDS_JOBD (43 44 45), SEEDS_STACK (42 43 44), DEVICE (cuda:0).
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd); D=$ROOT/data/plan_selection
WORKLOADS=${WORKLOADS:-"jobd stack"}
METHODS=${METHODS:-"sice_bert2 sice_sentbert sice_bert4 bao qf aimai e2e"}
SEEDS_JOBD=${SEEDS_JOBD:-"43 44 45"}; SEEDS_STACK=${SEEDS_STACK:-"42 43 44"}; DEVICE=${DEVICE:-cuda:0}
declare -A BACKBONE=([sice_bert2]=google/bert_uncased_L-2_H-256_A-4
                     [sice_sentbert]=sentence-transformers/all-MiniLM-L12-v2
                     [sice_bert4]=google/bert_uncased_L-4_H-768_A-12)
declare -A SPLIT=([jobd]=s20261112_jobd [stack]=t20261114_stack)
# Recipe shared by every method: one training pass, then one scoring pass over the test queries; labels are
# log runtimes on a min-max scale up to 10x the slowest training plan, with 120 s timeouts as censored labels.
COMMON="--arm-set bao49 --single-batch --no-update --gate any --timeout-ms 120000 --policy greedy
        --ceiling-factor 10 --censor-timeouts --loss mse --device $DEVICE"
mkdir -p $D/logs
for w in $WORKLOADS; do
  [ -f $D/${w}_arms49.jsonl ] || (cd $ROOT/experiments && python -m plan_selection.bank_to_records $w) || exit 1
  ARGS="$COMMON --arms-glob $D/${w}_arms49.jsonl --pretrain-qids @$D/splits/${SPLIT[$w]}_train_ranges.txt
        --stream-qids @$D/splits/${SPLIT[$w]}_test_ranges.txt"
  [ $w = jobd ] && SEEDS=$SEEDS_JOBD || SEEDS=$SEEDS_STACK
  for m in $METHODS; do
    method=${m%%_*}; extra=""; envs=""
    [ $method = sice ] && envs="SICE_BACKBONE=${BACKBONE[$m]}"
    [ $method = qf ] || [ $method = e2e ] && extra="--learning-rate 0.0001"   # tuned on a validation split
    if [ $w = stack ]; then
      # SICE reads the Stack Canon statistics; QueryFormer, AI-meets-AI and E2E-Cost read the Stack metadata
      # (column ranges, histograms, samples); Bao needs neither.
      [ $method = sice ] && extra="$extra --db-name stack"
      case $method in qf|aimai|e2e) envs="$envs STEER_IMDB_METADATA_DIR=$D/metadata_stack";; esac
    fi
    for seed in $SEEDS; do
      run=${w}_${m}_s$seed
      if [ -f $D/results/$run/run.json ]; then echo "skip $run"; else
        echo "$(date -u +%T) $run"
        (cd $ROOT/experiments && env $envs python -m plan_selection.harness --method $method $ARGS $extra \
           --seed $seed --run-name $run > $D/logs/$run.log 2>&1) || { echo "  FAILED, see $D/logs/$run.log"; continue; }
      fi
      [ -f $D/results/${run}_retime/run.json ] && continue
      (cd $ROOT/experiments && env $envs python -m plan_selection.harness --method $method $ARGS $extra \
         --seed $seed --init-from $D/results/$run/model/pretrained --run-name ${run}_retime > $D/logs/${run}_retime.log 2>&1) \
        || echo "  retime FAILED, see $D/logs/${run}_retime.log"
    done
  done
done
python $ROOT/experiments/plan_selection/make_table.py
