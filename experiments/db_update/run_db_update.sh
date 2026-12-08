#!/usr/bin/env bash
# Database updates (paper Section 4.6, Figure 6).
#
# The update has five stages on top of the pre-update database (stage 0): stages 1-3 insert 3M cast_info rows
# (IMDB) / the 30k newest votes (STATS) in three batches, stage 4 adds a column (cast_info.role_id /
# posts.ViewCount), stage 5 adds a table (movie_keyword / postLinks). Each stage has its own Canon statistics
# (canon/statistics/<imdb|stats>_upd<k>) and its own test sets; the test sets grow with the database
# (e.g. Synthetic: 2,228 queries at stage 0, 5,000 at stage 5).
#
# For each system, dataset and backbone:
#   train   SICE on the pre-update database (workload imdb_upd / stats_upd), 30 epochs
#   state 1 stage-0 test sets, stage-0 statistics                      (before the update)
#   state 2 stage-5 test sets, stage-3 statistics                      (after the update, old statistics)
#   state 3 stage-5 test sets, stage-5 statistics                      (statistics re-collected)
#   state 4 fine-tune 1 epoch on 500 random post-update queries at 0.1x the learning rate, stage-5 test sets
#   state 5 the same with 10 epochs
# Per-query predictions (written next to --log_file): data/db_update/results/<system>_<ds>_<backbone>_s<seed>_S<state>_<set>_perquery.csv
#
# Usage (from the repository root): bash experiments/db_update/run_db_update.sh
# Environment: SYSTEMS (postgres duckdb spark), DATASETS (imdb stats), BACKBONES (bert4; also bert2 sentbert),
#              SEED (42), CUDA_VISIBLE_DEVICES.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd); Q=$ROOT/queryPlans/db_update; D=$ROOT/data/db_update
SYSTEMS=${SYSTEMS:-"postgres duckdb spark"}; DATASETS=${DATASETS:-"imdb stats"}; BACKBONES=${BACKBONES:-bert4}; SEED=${SEED:-42}
declare -A MODEL=([bert2]=google/bert_uncased_L-2_H-256_A-4 [sentbert]=sentence-transformers/all-MiniLM-L12-v2
                  [bert4]=google/bert_uncased_L-4_H-768_A-12)
SICE_ARGS="--algo llm_price_finetune --llm_mode lora --batch_size 24 --hid_units 2048 --train_ratio 1.0 --quantification 4-bit
           --canon --canon_or --price_random_init --n_cross_layers 2 --cross_attn_direction one --unified_window_pool"
R=$D/results; L=$D/logs; mkdir -p $R $L $D/scales

# train.py <name> <plan dir> <train workload> <test workload> <test sql> <extra args...>
# The training SQL is <plan dir>/<train workload>.sql; plans are <plan dir>/long_raw_<system>_<workload>.csv.
run() {
  local name=$1 pdir=$2 trainwl=$3 testwl=$4 testsql=$5; shift 5
  [ -f $R/${name}_perquery.csv ] && { echo "skip $name"; return 0; }
  echo "$(date -u +%T) $name"
  (cd $ROOT/experiments && SICE_SQL_TRAIN=$Q/$sys/$ds/$trainwl.sql SICE_SQL_TEST=$testsql SICE_CANON_CACHE_DIR=$D/cache_$sys \
     python train.py --dat_paths_train $pdir/ --dat_path_test $pdir/ --db $sys --workloads_train $trainwl \
       --workload_test $testwl --model_name ${MODEL[$bb]} --seed $SEED $SICE_ARGS "$@" \
       --log_file $R/$name.log --output_dir_qerror $R/$name.csv > $L/$name.console 2>&1) \
    || { echo "  FAILED, see $L/$name.console"; return 1; }
}

for sys in $SYSTEMS; do for ds in $DATASETS; do
  P=$Q/$sys/$ds
  if [ $ds = imdb ]; then trainwl=imdb_upd; ftwl=ft_cmix_upd5; SETS="syn job job_full"; else trainwl=stats_upd; ftwl=sft_cmix_upd5; SETS="sceb"; fi
  # Test set scored while training the pre-update model (its runtimes enter the label scale, as in the paper runs).
  if [ $sys = postgres ]; then [ $ds = imdb ] && tw=syn_upd0 || tw=spool_upd0; else [ $ds = imdb ] && tw=syn_upd5 || tw=sceb_upd5; fi
  # State 2: the stage-5 plans under the stage-3 statistics = stage-5 files exposed under the stage-3 workload name.
  S2=$D/state2/$sys/$ds; mkdir -p $S2
  ln -sfn $P/long_raw_${sys}_$trainwl.csv $S2/long_raw_${sys}_$trainwl.csv
  for set in $SETS; do ln -sfn $P/long_raw_${sys}_${set}_upd5.csv $S2/long_raw_${sys}_${set}_upd3.csv; done
  for bb in $BACKBONES; do
    pre=${sys}_${ds}_${bb}_s$SEED; MM=$(echo ${MODEL[$bb]} | tr / -)
    # Pre-update model (epoch-30 checkpoint kept for fine-tuning)
    run ${pre}_train $P $trainwl $tw $P/$tw.sql --learning_rate 0.0001 --num_epoch 30 --checkpoint_interval 5 || continue
    for set in $SETS; do
      run ${pre}_S1_$set $P  $trainwl ${set}_upd0 $P/${set}_upd0.sql --learning_rate 0.0001 --num_epoch 30 --skip_train_load_finetuned_weights
      run ${pre}_S2_$set $S2 $trainwl ${set}_upd3 $P/${set}_upd5.sql --learning_rate 0.0001 --num_epoch 30 --skip_train_load_finetuned_weights
      run ${pre}_S3_$set $P  $trainwl ${set}_upd5 $P/${set}_upd5.sql --learning_rate 0.0001 --num_epoch 30 --skip_train_load_finetuned_weights
    done
    # Fine-tuning keeps the pre-update model's label scale: fit it on the pre-update training data, then pin it.
    scale=$D/scales/${sys}_${ds}.txt
    if [ ! -s $scale ]; then
      (cd $ROOT/experiments && SICE_LABEL_SCALE_PROBE=$scale SICE_SQL_TRAIN=$P/$trainwl.sql SICE_SQL_TEST=$P/$tw.sql \
         SICE_CANON_CACHE_DIR=$D/cache_$sys python train.py --dat_paths_train $P/ --dat_path_test $P/ --db $sys \
         --workloads_train $trainwl --workload_test $tw --model_name ${MODEL[bert2]} --seed 42 $SICE_ARGS \
         --learning_rate 0.0001 --num_epoch 30 --log_file $L/scale_${sys}_$ds.log \
         --output_dir_qerror $D/scales/${sys}_${ds}_qerror.csv > $L/scale_${sys}_$ds.console 2>&1)
    fi
    read SMINI SMAXI < $scale
    ckpt=$(ls $ROOT/experiments/finetuned_models/$sys/checkpoints/${trainwl}_time_lora_${MM}_*_seed${SEED}_epoch30*.pt 2>/dev/null | head -1)
    [ -z "$ckpt" ] && { echo "no epoch-30 checkpoint for $pre"; continue; }
    export SICE_LABEL_SCALE_MINI=$SMINI SICE_LABEL_SCALE_MAXI=$SMAXI
    for k in 1 10; do st=$([ $k = 1 ] && echo 4 || echo 5); first=1
      for set in $SETS; do
        if [ $first = 1 ]; then load="--resume_checkpoint $ckpt"; first=0; else load="--skip_train_load_finetuned_weights"; fi
        run ${pre}_S${st}_$set $P $ftwl ${set}_upd5 $P/${set}_upd5.sql --learning_rate 0.00001 --num_epoch $((30 + k)) \
          --checkpoint_interval 0 $load
      done
    done
    unset SICE_LABEL_SCALE_MINI SICE_LABEL_SCALE_MAXI
  done
done; done
python $ROOT/experiments/db_update/make_figure.py
