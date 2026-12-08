#!/usr/bin/env bash
# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT
#
# Train SICE on a Cloud TPU VM (BACKEND=tpu): create the VM in a TPU Research
# Cloud project, install the environment on it, run run_main.sh there in tmux,
# fetch the results and delete the VM.
#
# Usage (from anywhere; NAME is the TPU VM's name, one that no one else in the
# project uses, e.g. sice-<you>):
#   bash experiments/experiment_scripts/tpu_vm.sh create NAME
#   bash experiments/experiment_scripts/tpu_vm.sh setup  NAME [SYSTEM [WORKLOADS]]
#   bash experiments/experiment_scripts/tpu_vm.sh run    NAME SYSTEM [WORKLOADS]
#   bash experiments/experiment_scripts/tpu_vm.sh fetch  NAME
#   bash experiments/experiment_scripts/tpu_vm.sh delete NAME
# Run it with --help for what each step does and which settings it reads.
set -euo pipefail

SELF=experiments/experiment_scripts/tpu_vm.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# The defaults of the settings that pick the resources (project, zone, TPU)
# and the way to them (gcloud, the user name on the VM). A command line that
# the script prints for you to copy sets the five that pick the resources
# always, and GCLOUD and SSH_USER when the environment sets them
# (settings_prefix).
DEFAULT_PROJECT=tpu-for-db
DEFAULT_ZONE=us-central2-b
DEFAULT_TYPE=v4-8
DEFAULT_RUNTIME=tpu-ubuntu2204-base
DEFAULT_SPOT=0
DEFAULT_GCLOUD=gcloud
DEFAULT_SSH_USER=""

# Whether the environment sets GCLOUD, SSH_USER and CONFIRM_CREATE_TIME, to
# any value (its default, or nothing, too): 1 if it does, nothing if not.
# Read here, before the lines below fill in the defaults.
GCLOUD_GIVEN=${GCLOUD+1}
SSH_USER_GIVEN=${SSH_USER+1}
CONFIRM_CREATE_TIME_GIVEN=${CONFIRM_CREATE_TIME+1}

# Settings (environment). The first seven are the interface. The next three
# are for a non-root user name on the VM and for slow connections, and
# CONFIRM_CREATE_TIME is for a queued resource of yours that this machine has
# no record of.
PROJECT=${PROJECT:-$DEFAULT_PROJECT}
ZONE=${ZONE:-$DEFAULT_ZONE}
TYPE=${TYPE:-$DEFAULT_TYPE}
RUNTIME=${RUNTIME:-$DEFAULT_RUNTIME}
SPOT=${SPOT:-$DEFAULT_SPOT}
GCLOUD=${GCLOUD:-$DEFAULT_GCLOUD}
DRY_RUN=${DRY_RUN:-0}
SSH_USER=${SSH_USER:-$DEFAULT_SSH_USER}
WAIT_SECONDS=${WAIT_SECONDS:-3600}
POLL_SECONDS=${POLL_SECONDS:-30}
CONFIRM_CREATE_TIME=${CONFIRM_CREATE_TIME:-}
# Where `create` records the queued resources it creates (outside the
# repository).
RECORDS=${XDG_STATE_HOME:-${HOME:-}/.local/state}/sice_tpu_vm

# run_main.sh's default workloads, and the settings of run_main.sh that `run`
# forwards to the VM.
DEFAULT_WORKLOADS="tpch tpcds syn job job_full stats"
FORWARDED=(MODELS SEEDS EPOCHS)

usage() {
  cat <<EOF
Usage: bash $SELF {create|setup|run|fetch|delete} NAME [SYSTEM [WORKLOADS]]

Trains SICE on one Cloud TPU VM, named NAME, with BACKEND=tpu. The helper
creates, reads and deletes only the queued resource NAME-qr and the node NAME.
The project is shared, so choose a NAME that no one else in it uses.

  create NAME   create the queued resource NAME-qr, which provisions the TPU VM
                NAME, record it, and wait until it is ACTIVE. If NAME-qr
                exists and is the one this machine recorded, wait for it again
  setup  NAME [SYSTEM [WORKLOADS]]
                copy 'git archive HEAD' and the query plans of the run to the VM
                (queryPlans/<dataset>/SYSTEM for the run's workloads, symlinks
                followed, nothing else of queryPlans/), then install uv, a Python
                3.12 environment, CPU PyTorch, requirements.txt and
                requirements-tpu.txt. Default: postgres tpch
  run    NAME SYSTEM [WORKLOADS]
                start 'BACKEND=tpu bash experiments/experiment_scripts/run_main.sh
                SYSTEM [WORKLOADS]' in a tmux session on the VM, logging to a
                file under experiments/logs/. The run goes on if you disconnect.
                MODELS, SEEDS and EPOCHS are forwarded when set
  fetch  NAME   copy experiments/results/ and experiments/logs/ of the VM into
                this checkout. Existing files are never overwritten
  delete NAME   delete the queued resource NAME-qr if it is the one this
                machine recorded, and the node NAME if NAME-qr provisioned it
                (what someone else made stays). The VM's disk goes with it

SYSTEM is postgres, duckdb or spark. WORKLOADS is run_main.sh's second argument:
one word or several in quotes ("tpch syn"), default all six workloads.

Records: create records each queued resource it creates, with its creation
time (createTime), in $RECORDS/PROJECT/ZONE/NAME-qr
(\$XDG_STATE_HOME/sice_tpu_vm, or ~/.local/state/sice_tpu_vm). A queued
resource of that name with another creation time may be someone else's:
create does not wait for it and delete does not delete it, unless
CONFIRM_CREATE_TIME is its creation time, which both print when they refuse.
With CONFIRM_CREATE_TIME set, create requests nothing: if NAME-qr does not
exist in ZONE of PROJECT, it stops.

Settings (environment variables, defaults in brackets):
  PROJECT   Google Cloud project              [tpu-for-db]
  ZONE      zone                              [us-central2-b]
  TYPE      accelerator type                  [v4-8]
  RUNTIME   TPU software version              [tpu-ubuntu2204-base]
  SPOT      1 asks for a spot TPU             [0]
  GCLOUD    the gcloud command (split at blanks) [gcloud]
  DRY_RUN   1 prints the commands and the files sent to the VM instead of
            running them                      [0]
  SSH_USER  user name on the VM (gcloud's default is your local user name;
            set it when that is root)         []
  WAIT_SECONDS, POLL_SECONDS  how long, and how often, to wait for the queued
            resource and for deletions        [3600, 30]
  CONFIRM_CREATE_TIME  the creation time of a queued resource of yours that
            this machine has no record of (made on another machine, or by a
            tpu_vm.sh that kept no records): create records it and waits for
            it, delete deletes it             []

Single host only: the TPU backend trains on the chips of one TPU VM, so TYPE
must be a single host type (v4-8, v5litepod-1/4/8, v6e-1/4/8). Slices such as
v4-16 span several hosts and are not supported.
EOF
}

die() {
  echo "tpu_vm.sh: $*" >&2
  exit 1
}

bad_usage() { # the arguments do not fit the usage
  echo "tpu_vm.sh: $*" >&2
  usage >&2
  exit 2
}

bad_value() { # a setting, the name or a run argument has a form that is not accepted
  echo "tpu_vm.sh: $*" >&2
  exit 2
}

if ((BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 4))); then
  die "needs bash 4.4 or newer, this is $BASH_VERSION"
fi

# ---- Checking the arguments and settings. Everything that reaches a command
# line or a file sent to the VM matches a pattern here first.

require_match() { # require_match VARIABLE-NAME REGEX WHAT
  local name=$1 pattern=$2 what=$3
  [[ ${!name} =~ $pattern ]] || bad_value "$name='${!name}' is not $what"
}

check_settings() {
  local id='^[A-Za-z0-9][A-Za-z0-9._:-]*$'
  require_match PROJECT "$id" "a project id"
  require_match ZONE "$id" "a zone"
  require_match TYPE "$id" "an accelerator type"
  require_match RUNTIME "$id" "a runtime version"
  require_match SPOT '^[01]$' "0 or 1"
  require_match DRY_RUN '^[01]$' "0 or 1"
  require_match WAIT_SECONDS '^[0-9]+$' "a number of seconds"
  require_match POLL_SECONDS '^[0-9]+$' "a number of seconds"
  require_match SSH_USER '^([a-z_][a-z0-9_.-]*)?$' "a user name"
  # gcloud's naming rule for TPU nodes; the queued resource adds "-qr".
  [[ $NAME =~ ^[a-z]([-a-z0-9]{0,52}[a-z0-9])?$ ]] ||
    bad_value "NAME '$NAME' must be 1-54 lowercase letters, digits or hyphens, starting with a letter and not ending with a hyphen"
  read -r -a GC <<<"$GCLOUD"
  ((${#GC[@]} > 0)) || bad_value "GCLOUD is empty"
  if [[ $DRY_RUN != 1 ]]; then
    command -v "${GC[0]}" >/dev/null 2>&1 ||
      die "'${GC[0]}' not found: install the Google Cloud CLI, or set GCLOUD to its path"
  fi
}

warn_unless_single_host() {
  case $TYPE in
    v2-8 | v3-8 | v4-8 | v5p-8 | v5litepod-[148] | v6e-[148]) ;;
    *)
      echo "tpu_vm.sh: warning: TYPE=$TYPE is not a type this helper knows to be a single host." >&2
      echo "  The TPU backend supports a single host only (v4-8, v5litepod-1/4/8, v6e-1/4/8):" >&2
      echo "  a slice of several hosts is not supported, and setup and run only use worker 0." >&2
      ;;
  esac
}

# SYSTEM and WORKLOADS as run_main.sh takes them: parse_run_arguments
# REQUIRED(0|1) [SYSTEM [WORKLOADS]] sets SYSTEM, WORKLOADS and WORKLOADS_GIVEN.
parse_run_arguments() {
  local required=$1
  shift
  (($# <= 2)) ||
    bad_usage "run_main.sh takes a SYSTEM and one WORKLOADS argument (several workloads in quotes, \"tpch syn\"), not: $*"
  if (($# == 0)); then
    ((required == 0)) || bad_usage "run needs a SYSTEM (postgres, duckdb or spark)"
    SYSTEM=postgres WORKLOADS=tpch WORKLOADS_GIVEN=1
  else
    SYSTEM=$1 WORKLOADS=${2:-} WORKLOADS_GIVEN=1
    if [[ -z $WORKLOADS ]]; then
      WORKLOADS=$DEFAULT_WORKLOADS WORKLOADS_GIVEN=0
    fi
  fi
  case $SYSTEM in
    postgres | duckdb | spark) ;;
    *) bad_value "SYSTEM must be postgres, duckdb or spark, not '$SYSTEM'" ;;
  esac
  [[ $WORKLOADS =~ ^[A-Za-z0-9_]+( [A-Za-z0-9_]+)*$ ]] ||
    bad_value "WORKLOADS must be workload names separated by single blanks, not '$WORKLOADS'"
}

# ---- Printing and running commands.

# One word of a command line, quoted for the shell like Python's shlex.quote.
quote() {
  local word=$1 q="'"
  if [[ $word =~ ^[A-Za-z0-9_@%+=:,./-]+$ ]]; then
    printf '%s' "$word"
  else
    printf "'%s'" "${word//$q/$q\\$q$q}"
  fi
}

show() { # show COMMAND [ARGUMENT...]: a line a shell could run
  local word
  printf '+'
  for word in "$@"; do
    printf ' '
    quote "$word"
  done
  printf '\n'
}

do_cmd() { # runs a command, or shows it under DRY_RUN=1
  if [[ $DRY_RUN == 1 ]]; then
    show "$@"
  else
    "$@"
  fi
}

note() { echo "[tpu_vm] $*"; }

gcloud_tpu() { do_cmd "${GC[@]}" compute tpus "$@"; }

tpu_ssh() { # tpu_ssh COMMAND: runs the command line on worker 0 of the VM
  gcloud_tpu tpu-vm ssh "$TARGET" "${LOCATION[@]}" --worker 0 \
    --ssh-flag=-oServerAliveInterval=30 --command "$1"
}

tpu_scp() { # tpu_scp SOURCE... DESTINATION, one of them NAME:PATH
  gcloud_tpu tpu-vm scp "$@" "${LOCATION[@]}" --worker 0
}

# A scratch directory for what is copied to and from the VM. Under DRY_RUN=1
# only its name is made up.
make_stage() {
  if [[ $DRY_RUN == 1 ]]; then
    STAGE=${TMPDIR:-/tmp}/tpu_vm.XXXXXX
  else
    STAGE=$(mktemp -d "${TMPDIR:-/tmp}/tpu_vm.XXXXXX")
    trap 'rm -rf -- "$STAGE"' EXIT
  fi
}

# emit_file NAME GENERATOR [ARGUMENT...]: GENERATOR's output becomes the file
# $STAGE/NAME, or is printed between marker lines under DRY_RUN=1.
emit_file() {
  local name=$1
  shift
  if [[ $DRY_RUN == 1 ]]; then
    echo "# --- BEGIN $name ---"
    "$@"
    echo "# --- END $name ---"
  else
    "$@" >"$STAGE/$name"
  fi
}

join_quoted() { # the arguments quoted for bash and separated by blanks
  local joined="" word
  for word in "$@"; do
    joined+="${joined:+ }$(printf '%q' "$word")"
  done
  printf '%s' "$joined"
}

# PROJECT, ZONE, TYPE, RUNTIME and SPOT, always, and GCLOUD and SSH_USER if
# the environment sets them (to any value, its default or nothing too), as
# VAR=value words with the values this run uses, quoted for bash, each word
# followed by a blank. Every command line printed for you to copy has them
# before its `bash` (SELF_COMMAND), so that, copied as printed, it acts on the
# resources of this run whatever your shell exports: a setting the line left
# out would take your shell's value, such as another TPU's ZONE. GCLOUD and
# SSH_USER pick no resource, only the way to it. DRY_RUN and the waits are
# left out.
settings_prefix() {
  local name
  for name in PROJECT ZONE TYPE RUNTIME SPOT; do
    printf '%s=%q ' "$name" "${!name}"
  done
  if [[ -n $GCLOUD_GIVEN ]]; then
    printf 'GCLOUD=%q ' "$GCLOUD"
  fi
  if [[ -n $SSH_USER_GIVEN ]]; then
    printf 'SSH_USER=%q ' "$SSH_USER"
  fi
}

# ---- Which queued resource is ours
#
# The project is shared, so a queued resource named NAME-qr may be someone
# else's: a teammate may have picked the same NAME. `create` records each
# queued resource it creates in RECORD (a file under RECORDS named by the
# project, the zone and NAME-qr): its project, zone, name and creation time.
# The creation time tells it apart from any other queued resource of that
# name, before or after it. `create` waits again only for, and `delete`
# deletes only, a queued resource whose creation time is the record's or
# CONFIRM_CREATE_TIME.

check_records_directory() {
  [[ ${XDG_STATE_HOME:-${HOME:-}} == /* ]] ||
    bad_value "the records need an absolute XDG_STATE_HOME or HOME, not '${XDG_STATE_HOME:-${HOME:-}}'"
}

# Reads the queued resource's creation time and state into LIVE_CREATE_TIME
# and LIVE_STATE. Returns 0 if it exists, 1 if it does not exist, and 2 if
# gcloud failed for another reason (its error shown).
read_live_qr() {
  local out line status=0
  LIVE_CREATE_TIME="" LIVE_STATE=""
  out=$("${GC[@]}" compute tpus queued-resources describe "$QR" "${LOCATION[@]}" \
    --format 'value(createTime,state.state)' 2>"$STAGE/qr.err") || status=$?
  if ((status != 0)); then
    if is_not_found "$(<"$STAGE/qr.err")"; then
      return 1
    fi
    cat "$STAGE/qr.err" >&2
    return 2
  fi
  # One line: the two values, separated by a tab. Either may be empty, so the
  # line is split here and not by read (which merges and drops blank fields).
  line=${out%%$'\n'*}
  LIVE_CREATE_TIME=${line%%$'\t'*}
  if [[ $line == *$'\t'* ]]; then
    LIVE_STATE=${line#*$'\t'}
  fi
}

show_read_live_qr() { # what read_live_qr runs, under DRY_RUN=1
  show "${GC[@]}" compute tpus queued-resources describe "$QR" "${LOCATION[@]}" \
    --format 'value(createTime,state.state)'
}

# Prints the creation time that RECORD holds for the queued resource, or
# nothing if this machine has no record of a queued resource of its name.
recorded_create_time() {
  local key value project="" zone="" name="" time=""
  [[ -f $RECORD ]] || return 0
  while IFS='=' read -r key value; do
    case $key in
      project) project=$value ;;
      zone) zone=$value ;;
      queued_resource) name=$value ;;
      create_time) time=$value ;;
    esac
  done <"$RECORD"
  if [[ $project == "$PROJECT" && $zone == "$ZONE" && $name == "$QR" ]]; then
    printf '%s\n' "$time"
  fi
}

write_record() { # write_record CREATE-TIME
  local dir=${RECORD%/*} new
  mkdir -p -- "$dir"
  new=$(mktemp "$dir/.$QR.XXXXXX")
  printf 'project=%s\nzone=%s\nqueued_resource=%s\ncreate_time=%s\n' \
    "$PROJECT" "$ZONE" "$QR" "$1" >"$new"
  mv -f -- "$new" "$RECORD"
  note "recorded $QR, created $1, in $RECORD"
}

# How the queued resource that read_live_qr found is known to be ours:
# "record" (its creation time is the record's), "confirmed" (it is
# CONFIRM_CREATE_TIME), or nothing (it may be someone else's).
ownership() {
  if [[ -z $LIVE_CREATE_TIME ]]; then
    return 0
  elif [[ $(recorded_create_time) == "$LIVE_CREATE_TIME" ]]; then
    echo record
  elif [[ $CONFIRM_CREATE_TIME == "$LIVE_CREATE_TIME" ]]; then
    echo confirmed
  fi
}

# Stops `create` or `delete` at a queued resource that read_live_qr found but
# that is not known to be ours, and says how to take it if it is yours.
refuse_queued_resource() { # refuse_queued_resource create|delete
  local recorded confirm
  recorded=$(recorded_create_time)
  confirm="CONFIRM_CREATE_TIME=$(quote "$LIVE_CREATE_TIME") $SELF_COMMAND"
  {
    echo "tpu_vm.sh: the queued resource $QR exists in zone $ZONE of project $PROJECT," \
      "created ${LIVE_CREATE_TIME:-at a time gcloud did not give}, state ${LIVE_STATE:-unknown}."
    if [[ -n $recorded ]]; then
      echo "  This machine's record of $QR ($RECORD) is of an earlier one, created $recorded."
    else
      echo "  This machine has no record of creating it ($RECORD does not exist)."
    fi
    if [[ -n $CONFIRM_CREATE_TIME ]]; then
      echo "  CONFIRM_CREATE_TIME=$CONFIRM_CREATE_TIME is not its creation time."
    fi
    echo "  The project is shared and it may be someone else's, so $1 leaves it alone."
    if [[ -z $LIVE_CREATE_TIME ]]; then
      : # Nothing to confirm it by.
    elif [[ $1 == create ]]; then
      echo "  If it is yours (made on another machine, or by a tpu_vm.sh that kept no records),"
      echo "  the first command records it and waits for it, the second deletes it:"
      echo "    $confirm create $NAME"
      echo "    $confirm delete $NAME"
    else
      echo "  If it is yours (made on another machine, or by a tpu_vm.sh that kept no records),"
      echo "  delete it with:"
      echo "    $confirm delete $NAME"
    fi
  } >&2
  if [[ $1 == create ]]; then
    die "$QR is not created: choose another NAME, unless $QR is yours"
  fi
  die "neither $QR nor the node $NAME is deleted"
}

# Stops `create` or `delete`, before any gcloud call, when CONFIRM_CREATE_TIME
# is set but empty, as a command substitution that failed leaves it. It names
# no queued resource, and taken as unset, create would request a new one
# instead of taking yours.
refuse_empty_confirmation() { # refuse_empty_confirmation create|delete
  [[ -n $CONFIRM_CREATE_TIME_GIVEN && -z $CONFIRM_CREATE_TIME ]] || return 0
  {
    echo "tpu_vm.sh: CONFIRM_CREATE_TIME is set but empty (as a command substitution that failed leaves it), so it names no queued resource."
    echo "  It must hold the creation time (createTime) of the queued resource $QR, as create and delete print it when they refuse it."
  } >&2
  if [[ $1 == create ]]; then
    bad_value "$QR is not created: set CONFIRM_CREATE_TIME to its creation time, or unset it"
  fi
  bad_value "neither $QR nor the node $NAME is deleted: set CONFIRM_CREATE_TIME to its creation time, or unset it"
}

# ---- create

qr_state() { # prints the state of the queued resource
  "${GC[@]}" compute tpus queued-resources describe "$QR" "${LOCATION[@]}" \
    --format 'value(state.state)'
}

wait_for_active() {
  if [[ $DRY_RUN == 1 ]]; then
    echo "# then wait until $QR is ACTIVE (every $POLL_SECONDS s, at most $WAIT_SECONDS s):"
    show "${GC[@]}" compute tpus queued-resources describe "$QR" "${LOCATION[@]}" \
      --format 'value(state.state)'
    return 0
  fi
  local state="" failures=0 deadline=$((SECONDS + WAIT_SECONDS))
  while :; do
    if state=$(qr_state); then
      failures=0
      note "$QR: ${state:-unknown}"
      case $state in
        ACTIVE) return 0 ;;
        FAILED | SUSPENDING | SUSPENDED | DELETING)
          "${GC[@]}" compute tpus queued-resources describe "$QR" "${LOCATION[@]}" \
            --format 'yaml(state)' >&2 || true
          die "$QR is $state, so $NAME will not run. Remove it with: $SELF_COMMAND delete $NAME"
          ;;
      esac
    else
      failures=$((failures + 1))
      ((failures < 5)) ||
        die "cannot read the state of $QR (gcloud failed $failures times in a row). Once gcloud works again, $SELF_COMMAND create $NAME waits for it again"
    fi
    ((SECONDS < deadline)) ||
      die "$QR is still ${state:-unknown} after $WAIT_SECONDS s. It stays queued until it is provisioned or deleted: $SELF_COMMAND create $NAME waits for it again, $SELF_COMMAND delete $NAME removes it"
    sleep "$POLL_SECONDS"
  done
}

# Records the queued resource that `create` has just created. gcloud may fail
# to read it for a moment, so it tries five times.
record_new_queued_resource() {
  local attempt status
  for attempt in 1 2 3 4 5; do
    status=0
    read_live_qr || status=$?
    if ((status == 0)) && [[ -n $LIVE_CREATE_TIME ]]; then
      write_record "$LIVE_CREATE_TIME"
      return 0
    fi
    ((attempt == 5)) || sleep "$POLL_SECONDS"
  done
  die "created $QR, but cannot read its creation time, so this machine has no record of it. Once gcloud works again, take it as yours with CONFIRM_CREATE_TIME=<its createTime> $SELF_COMMAND create $NAME (${GC[*]} compute tpus queued-resources describe $QR --zone $ZONE --project $PROJECT shows it)"
}

cmd_create() {
  (($# == 0)) || bad_usage "create takes no arguments after NAME"
  refuse_empty_confirmation create
  warn_unless_single_host
  local -a args=(queued-resources create "$QR" --node-id "$NAME"
    --accelerator-type "$TYPE" --runtime-version "$RUNTIME" "${LOCATION[@]}")
  if [[ $SPOT == 1 ]]; then
    args+=(--spot)
  fi
  if [[ $DRY_RUN == 1 ]]; then
    if [[ -n $CONFIRM_CREATE_TIME ]]; then
      echo "# first, whether $QR exists already. CONFIRM_CREATE_TIME is set, so create only takes an existing queued"
      echo "# resource as yours and creates nothing: if $QR exists and its creation time is CONFIRM_CREATE_TIME (or"
      echo "# the one recorded in $RECORD), create records it there and waits for it, and otherwise, or if $QR"
      echo "# does not exist, it stops:"
      show_read_live_qr
    else
      echo "# first, whether $QR exists already. If it does and its creation time is the one recorded in"
      echo "# $RECORD (or CONFIRM_CREATE_TIME), create waits for it again, and otherwise stops:"
      show_read_live_qr
      echo "# if it does not exist, create it, then record its creation time there (the describe above, again):"
      gcloud_tpu "${args[@]}"
    fi
    wait_for_active
    return 0
  fi
  check_records_directory
  make_stage # for gcloud's error text
  local status=0
  read_live_qr || status=$?
  case $status in
    0)
      case $(ownership) in
        record)
          note "$QR exists already, created by create on this machine at $LIVE_CREATE_TIME: waiting for it again"
          ;;
        confirmed)
          write_record "$LIVE_CREATE_TIME"
          note "$QR exists already, created at $LIVE_CREATE_TIME (CONFIRM_CREATE_TIME): waiting for it"
          ;;
        *) refuse_queued_resource create ;;
      esac
      ;;
    1)
      # CONFIRM_CREATE_TIME takes a queued resource that exists as yours. If
      # there is none here, the one it names is in another zone or project,
      # or gone, and a new request here is not what was asked for.
      if [[ -n $CONFIRM_CREATE_TIME ]]; then
        echo "tpu_vm.sh: CONFIRM_CREATE_TIME is set, but the queued resource $QR does not exist in zone $ZONE of project $PROJECT." >&2
        echo "  CONFIRM_CREATE_TIME only takes an existing queued resource as yours, so create does not request a new one." >&2
        die "$QR is not created: check ZONE and PROJECT, or unset CONFIRM_CREATE_TIME to request a new one"
      fi
      gcloud_tpu "${args[@]}"
      record_new_queued_resource
      ;;
    *) die "cannot read the queued resource $QR in zone $ZONE of project $PROJECT, so it is not created (it might exist already)" ;;
  esac
  wait_for_active
  note "next: $SELF_COMMAND setup $NAME [SYSTEM [WORKLOADS]]"
}

# ---- setup

# The query plan directories run_main.sh reads for the run, relative to the
# repository: ../queryPlans/<dataset>/<system>/, where the IMDB-family
# workloads (syn, job, job_full) share the dataset imdb.
plan_directories() {
  local -a words
  local seen=" " word dataset dir
  read -r -a words <<<"$WORKLOADS"
  for word in "${words[@]}"; do
    case $word in
      syn | job | job_full) dataset=imdb ;;
      *) dataset=$word ;;
    esac
    dir=queryPlans/$dataset/$SYSTEM
    if [[ $seen != *" $dir "* ]]; then
      seen+="$dir "
      echo "$dir"
    fi
  done
}

# Sets PLAN_DIRECTORIES to the plan directories to copy. A directory that is
# missing here stops the setup when the workload was named, and is skipped
# (as run_main.sh skips it) when the default workloads are used.
select_plan_directories() {
  local dir
  local -a missing=()
  PLAN_DIRECTORIES=()
  while IFS= read -r dir; do
    if [[ -d $ROOT/$dir ]]; then
      PLAN_DIRECTORIES+=("$dir")
    else
      missing+=("$dir")
    fi
  done < <(plan_directories)
  if ((${#missing[@]} > 0)); then
    if [[ $DRY_RUN == 1 ]]; then
      echo "tpu_vm.sh: warning: missing here (a real setup would stop or skip it): ${missing[*]}" >&2
      PLAN_DIRECTORIES+=("${missing[@]}")
    elif ((WORKLOADS_GIVEN)); then
      die "no query plans at: ${missing[*]} (download queryPlans first, see README)"
    else
      echo "tpu_vm.sh: warning: skipping the plans that are not here: ${missing[*]}" >&2
    fi
  fi
  ((${#PLAN_DIRECTORIES[@]} > 0)) || die "none of the query plan directories exists under $ROOT/queryPlans"
}

warn_uncommitted() {
  local changes line
  if ! changes=$(git -C "$ROOT" status --porcelain --untracked-files=no -- . 2>/dev/null); then
    [[ $DRY_RUN == 1 ]] || die "$ROOT is not a git checkout: setup copies 'git archive HEAD'"
    return 0
  fi
  if [[ -n $changes ]]; then
    echo "tpu_vm.sh: warning: uncommitted changes are not copied, the VM gets 'git archive HEAD':" >&2
    while IFS= read -r line; do
      echo "  $line" >&2
    done <<<"$changes"
  fi
}

# The file that runs on the VM for `setup`. Quoted here-document: nothing in
# it is expanded on this machine.
remote_setup_script() {
  cat <<'REMOTE'
#!/usr/bin/env bash
# Runs on the TPU VM: sent and started by tpu_vm.sh setup, which passes the
# tarballs it copied. Safe to run again.
set -euo pipefail
trap 'echo "tpu_vm setup failed at line $LINENO: $BASH_COMMAND" >&2' ERR

SRC=$HOME/sice
VENV=$HOME/sice-venv
cd "$HOME"

echo "== Unpacking the repository and the query plans into $SRC"
mkdir -p "$SRC"
for tarball in "$@"; do
  case $tarball in
    sice_src.tar.gz) tar -xzf "$tarball" ;; # holds sice/, from git archive
    *) tar -xzf "$tarball" -C "$SRC" ;;     # holds one plan directory
  esac
done
rm -f -- "$@"

apt_get() { # the first boot's unattended upgrades may hold the dpkg lock
  local attempt
  for attempt in 1 2 3 4 5 6; do
    if sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 "$@"; then
      return 0
    fi
    echo "apt-get $* failed (attempt $attempt of 6), retrying in 30 s" >&2
    sleep 30
  done
  return 1
}

echo "== System packages: a C++ compiler (the Tunix commit builds extensions), git, curl, tmux"
if ! apt_get -qq update; then
  echo "warning: apt-get update failed, installing from the package lists the VM has" >&2
fi
apt_get -qq install -y build-essential git curl tmux
g++ --version | sed -n 1p

echo "== uv and a Python 3.12 environment (the VM image ships an older Python)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
uv --version
if [ ! -x "$VENV/bin/python" ]; then
  rm -rf "$VENV"
  # uv's own Python 3.12 comes with the headers that building Tunix needs.
  uv venv --seed --python 3.12 --python-preference only-managed "$VENV"
fi
"$VENV/bin/python" --version

echo "== Python packages: CPU PyTorch for the data preparation, then JAX for the TPU"
cd "$SRC"
if ! "$VENV/bin/python" -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r requirements.txt -r requirements-tpu.txt; then
  echo "ERROR: pip could not install requirements.txt and requirements-tpu.txt; the lines above name the package." >&2
  echo "  google-tunix is pinned to a git commit that builds C++ extensions at install time. That needs" >&2
  echo "  g++ (build-essential, installed above), git, github.com and the Python 3.12 headers (in uv's Python)." >&2
  exit 1
fi

echo "== Checking the installation"
"$VENV/bin/python" - <<'PY'
import jax

devices = jax.devices()
print("jax", jax.__version__, devices)
assert devices and devices[0].platform == "tpu", f"JAX does not see a TPU: {devices}"
import flax, optax, orbax.checkpoint, tunix  # the TPU backend
import torch, transformers, peft, bitsandbytes, sqlglot, pyparsing  # data preparation

print("torch", torch.__version__, "| transformers", transformers.__version__)
PY
echo "== Setup done"
REMOTE
}

cmd_setup() {
  parse_run_arguments 0 "$@"
  if [[ $DRY_RUN != 1 ]]; then
    command -v git >/dev/null 2>&1 || die "git not found"
    command -v tar >/dev/null 2>&1 || die "tar not found"
  fi
  warn_uncommitted
  select_plan_directories
  make_stage
  note "copying 'git archive HEAD' and the plans: ${PLAN_DIRECTORIES[*]}"

  local -a upload=("$STAGE/sice_src.tar.gz") remote=(sice_src.tar.gz)
  do_cmd git -C "$ROOT" archive --format=tar.gz --prefix=sice/ \
    --output="$STAGE/sice_src.tar.gz" HEAD
  local dir tarball
  for dir in "${PLAN_DIRECTORIES[@]}"; do
    tarball=${dir#queryPlans/}
    tarball=plans_${tarball//\//_}.tar.gz
    # -h: queryPlans/<dataset> may be a symlink, and a link inside it is
    # followed too, so the VM gets the files themselves.
    do_cmd tar -chzf "$STAGE/$tarball" -C "$ROOT" "$dir"
    upload+=("$STAGE/$tarball")
    remote+=("$tarball")
  done
  emit_file tpu_vm_setup.sh remote_setup_script
  upload+=("$STAGE/tpu_vm_setup.sh")

  wait_for_ssh
  tpu_scp "${upload[@]}" "$TARGET:~/"
  tpu_ssh "bash tpu_vm_setup.sh ${remote[*]}"
  if [[ $DRY_RUN != 1 ]]; then
    local next="$SELF_COMMAND run $NAME $SYSTEM"
    if ((WORKLOADS_GIVEN)); then
      next+=" $(quote "$WORKLOADS")"
    fi
    note "next: $next"
  fi
}

wait_for_ssh() {
  if [[ $DRY_RUN == 1 ]]; then
    echo "# then wait until the VM accepts ssh connections (a new VM needs a minute):"
    tpu_ssh true
    return 0
  fi
  local limit=$((WAIT_SECONDS < 600 ? WAIT_SECONDS : 600))
  local deadline=$((SECONDS + limit))
  until tpu_ssh true; do
    ((SECONDS < deadline)) || die "cannot connect to $NAME with ssh after $limit s"
    note "waiting for $NAME to accept ssh connections"
    sleep "$POLL_SECONDS"
  done
}

# ---- run

# The file that runs on the VM for `run`, after the lines that fix its
# arguments (RUN_ARGS, RUN_ENV, NEEDED_PLANS). It runs twice: once to start
# the tmux session, and once inside it, from a private copy so that a later
# `run` cannot change the file under the running job.
remote_run_script() {
  echo '#!/usr/bin/env bash'
  echo '# Runs on the TPU VM: sent and started by tpu_vm.sh run.'
  echo "RUN_ARGS=($(join_quoted "${RUN_ARGUMENTS[@]}"))"
  echo "RUN_ENV=($(join_quoted "${RUN_ENVIRONMENT[@]}"))"
  echo "NEEDED_PLANS=($(join_quoted "${PLAN_DIRECTORIES[@]}"))"
  cat <<'REMOTE'
set -euo pipefail
SESSION=sice
SRC=$HOME/sice
VENV=$HOME/sice-venv

if [[ ${1:-} == --in-tmux ]]; then
  # In the tmux session: the run, with its console output copied to the log.
  LOG=$SRC/experiments/logs/$2
  cd "$SRC"
  export VIRTUAL_ENV=$VENV PATH="$VENV/bin:$PATH" PYTHONUNBUFFERED=1
  echo "[tpu_vm] $(date -u +%FT%TZ) start: ${RUN_ENV[*]} BACKEND=tpu run_main.sh ${RUN_ARGS[*]}" | tee -a "$LOG"
  set +e
  env "${RUN_ENV[@]}" BACKEND=tpu bash experiments/experiment_scripts/run_main.sh "${RUN_ARGS[@]}" 2>&1 | tee -a "$LOG"
  status=${PIPESTATUS[0]}
  set -e
  echo "[tpu_vm] $(date -u +%FT%TZ) run_main.sh exited with status $status" | tee -a "$LOG"
  rm -f -- "$0"
  exit "$status"
fi

if [ ! -x "$VENV/bin/python" ] || [ ! -f "$SRC/experiments/experiment_scripts/run_main.sh" ] || ! command -v tmux >/dev/null 2>&1; then
  echo "This VM is not set up (tmux, $VENV or $SRC is missing): run tpu_vm.sh setup first." >&2
  exit 1
fi
present=0
for dir in "${NEEDED_PLANS[@]}"; do
  if [ -d "$SRC/$dir" ]; then
    present=$((present + 1))
  else
    echo "warning: $dir is not on this VM, so run_main.sh skips it (tpu_vm.sh setup copies the plans)." >&2
  fi
done
if [ "$present" -eq 0 ]; then
  echo "None of the query plan directories of this run is on the VM: run tpu_vm.sh setup with the same SYSTEM and WORKLOADS." >&2
  exit 1
fi
if tmux has-session -t "=$SESSION" 2>/dev/null; then
  echo "A run is already in progress on this VM (tmux session $SESSION): wait for it, or stop it with: tmux kill-session -t =$SESSION" >&2
  exit 1
fi

stamp=$(date -u +%Y%m%dT%H%M%SZ)
job=$HOME/sice_job_$stamp.sh
log=tpu_vm_run_$stamp.log
mkdir -p "$SRC/experiments/logs"
cp -- "$0" "$job"
tmux new-session -d -s "$SESSION" "bash $job --in-tmux $log"
echo "Started in tmux session $SESSION: ${RUN_ENV[*]} BACKEND=tpu run_main.sh ${RUN_ARGS[*]}"
echo "Console log: $SRC/experiments/logs/$log (its last line says how the run ended)"
echo "Attach on the VM with: tmux attach -t $SESSION"
REMOTE
}

cmd_run() {
  parse_run_arguments 1 "$@"
  RUN_ARGUMENTS=("$@")
  RUN_ENVIRONMENT=()
  local name
  for name in "${FORWARDED[@]}"; do
    if [[ -n ${!name:-} ]]; then
      RUN_ENVIRONMENT+=("$name=${!name}")
    fi
  done
  PLAN_DIRECTORIES=()
  local dir
  while IFS= read -r dir; do
    PLAN_DIRECTORIES+=("$dir")
  done < <(plan_directories)
  make_stage
  emit_file tpu_vm_run.sh remote_run_script
  tpu_scp "$STAGE/tpu_vm_run.sh" "$TARGET:~/"
  tpu_ssh "bash tpu_vm_run.sh"
  if [[ $DRY_RUN != 1 ]]; then
    note "the run goes on if this connection drops. When its log says it has ended: $SELF_COMMAND fetch $NAME, then $SELF_COMMAND delete $NAME"
  fi
}

# ---- fetch

# Copies the files under DIR/results and DIR/logs to $ROOT/experiments unless
# a file of that name is there already. Fails if a file that is there differs.
merge_fetched() {
  local dir=$1 file relative target new=0 same=0
  local -a differing=()
  while IFS= read -r -d '' file; do
    relative=${file#"$dir"/}
    target=$ROOT/experiments/$relative
    if [[ -e $target || -L $target ]]; then
      if cmp -s -- "$file" "$target"; then
        same=$((same + 1))
      else
        differing+=("experiments/$relative")
      fi
    else
      # Nothing is there (checked just above), so a plain cp cannot overwrite.
      mkdir -p -- "$(dirname -- "$target")"
      cp -p -- "$file" "$target"
      new=$((new + 1))
    fi
  done < <(find "$dir" -type f -print0)
  note "copied $new new file(s) into $ROOT/experiments ($same already there, identical)"
  if ((${#differing[@]} > 0)); then
    echo "tpu_vm.sh: ${#differing[@]} file(s) exist here with different content and were not copied:" >&2
    printf '  %s\n' "${differing[@]}" >&2
    echo "  Move or delete them here and run fetch again; the VM still has the new ones." >&2
    return 1
  fi
}

cmd_fetch() {
  (($# == 0)) || bad_usage "fetch takes no arguments after NAME"
  if [[ $DRY_RUN != 1 ]]; then
    command -v tar >/dev/null 2>&1 || die "tar not found"
  fi
  make_stage
  # One line: the remote shell runs it as it is. It packs what exists of
  # results/ and logs/, and says if a run is still writing them (tar exits 1
  # when a file grows while it is read, which is fine). Single quotes: the
  # remote shell expands the variables.
  # shellcheck disable=SC2016
  local pack='cd "$HOME/sice/experiments" 2>/dev/null || { echo "nothing to fetch: the VM has no sice/experiments yet (run tpu_vm.sh setup first)" >&2; exit 1; }; set --; for d in results logs; do if [ -d "$d" ]; then set -- "$@" "$d"; fi; done; if [ "$#" -eq 0 ]; then echo "nothing to fetch: the VM has no experiments/results or experiments/logs yet" >&2; exit 1; fi; if tmux has-session -t =sice 2>/dev/null; then echo "note: a run is still in progress on the VM (tmux session sice), so these files are partial" >&2; fi; tar -czf "$HOME/sice_fetch.tar.gz" "$@" || [ "$?" -eq 1 ]'
  tpu_ssh "$pack"
  tpu_scp "$TARGET:sice_fetch.tar.gz" "$STAGE/sice_fetch.tar.gz"
  if [[ $DRY_RUN == 1 ]]; then
    echo "# then unpack it and copy every file under results/ and logs/ into $ROOT/experiments"
    echo "# (existing files are never overwritten: identical ones are skipped, different ones are listed and fail the command)"
    return 0
  fi
  mkdir "$STAGE/unpacked"
  tar -xzf "$STAGE/sice_fetch.tar.gz" -C "$STAGE/unpacked"
  merge_fetched "$STAGE/unpacked"
  note "the weights and checkpoints stay on the VM, in sice/experiments/finetuned_models/"
}

# ---- delete

# True if gcloud's error text says that the resource does not exist. gcloud
# renders a 404 as "NOT_FOUND: ...", as "Not Found: ...", or as "HTTPError
# 404: ..." when it has no status text. A bare "404" must not count: it also
# occurs in the resource names, project numbers and operation ids of other
# errors, such as a permission error on a node named exp-404.
is_not_found() { # is_not_found GCLOUD-ERROR-TEXT
  local text=${1,,} pattern='not_found|not found|httperror 404'
  [[ $text =~ $pattern ]]
}

# True (0) if describing the resource says it does not exist, 1 if it
# exists, 2 if gcloud failed for another reason.
resource_gone() { # resource_gone DESCRIBE-COMMAND-WORDS...
  local out status=0
  out=$("${GC[@]}" compute tpus "$@" "${LOCATION[@]}" --format 'value(name)' 2>&1) || status=$?
  ((status != 0)) || return 1
  if is_not_found "$out"; then
    return 0
  fi
  echo "$out" >&2
  return 2
}

# Deletes one resource. "Not found" means it is gone already. Another failure
# is shown, and what happened is decided by the checks that follow (the node's
# owner, then whether both are gone).
delete_resource() { # delete_resource LABEL GCLOUD-WORDS...
  local label=$1 out status=0
  shift
  if [[ $DRY_RUN == 1 ]]; then
    gcloud_tpu "$@"
    return 0
  fi
  out=$("${GC[@]}" compute tpus "$@" 2>&1) || status=$?
  if ((status == 0)); then
    note "deleted $label"
  elif is_not_found "$out"; then
    note "$label does not exist in zone $ZONE of project $PROJECT (deleted already)"
  else
    echo "tpu_vm.sh: deleting $label failed:" >&2
    echo "$out" >&2
  fi
}

# Deletes the node NAME, but only if the queued resource QR provisioned it,
# which the node's queuedResource field says, and QR is ours (QR_OURS: it was,
# or this machine has a record of a QR when QR is gone already). The project
# is shared: a node of the same name that someone else created must not go,
# and deleting it cannot be undone.
delete_node() {
  local owner status=0 pattern="^projects/[^/]+/locations/[^/]+/queuedResources/${QR}\$"
  if [[ $DRY_RUN == 1 ]]; then
    echo "# then the node, but only if $QR provisioned it (the node's queuedResource says so) and $QR"
    echo "# was ours (if $QR is gone already: if $RECORD exists):"
    show "${GC[@]}" compute tpus tpu-vm describe "$NAME" "${LOCATION[@]}" --format 'value(queuedResource)'
    gcloud_tpu tpu-vm delete "$NAME" --quiet "${LOCATION[@]}"
    return 0
  fi
  owner=$("${GC[@]}" compute tpus tpu-vm describe "$NAME" "${LOCATION[@]}" \
    --format 'value(queuedResource)' 2>"$STAGE/describe.err") || status=$?
  if ((status != 0)); then
    if is_not_found "$(<"$STAGE/describe.err")"; then
      note "node $NAME does not exist in zone $ZONE of project $PROJECT (deleted already)"
      return 0
    fi
    cat "$STAGE/describe.err" >&2
    die "cannot read the node $NAME, so it is not deleted (it might be someone else's)"
  fi
  if [[ ! $owner =~ $pattern ]]; then
    echo "tpu_vm.sh: the node $NAME exists in zone $ZONE of project $PROJECT, but $QR did not provision it (its queuedResource is ${owner:-empty}), so it is not deleted: it may be someone else's." >&2
    die "If it is yours, delete it yourself: ${GC[*]} compute tpus tpu-vm delete $NAME --zone $ZONE --project $PROJECT"
  fi
  if ((!QR_OURS)); then
    echo "tpu_vm.sh: the node $NAME exists in zone $ZONE of project $PROJECT, provisioned by a queued resource $QR that is gone, and this machine has no record of creating $QR ($RECORD), so it is not deleted: it may be someone else's." >&2
    die "If it is yours, delete it yourself: ${GC[*]} compute tpus tpu-vm delete $NAME --zone $ZONE --project $PROJECT"
  fi
  delete_resource "node $NAME" tpu-vm delete "$NAME" --quiet "${LOCATION[@]}"
}

wait_until_gone() {
  if [[ $DRY_RUN == 1 ]]; then
    echo "# then wait until both are gone (every $POLL_SECONDS s):"
    show "${GC[@]}" compute tpus queued-resources describe "$QR" "${LOCATION[@]}" --format 'value(name)'
    show "${GC[@]}" compute tpus tpu-vm describe "$NAME" "${LOCATION[@]}" --format 'value(name)'
    return 0
  fi
  local limit=$((WAIT_SECONDS < 900 ? WAIT_SECONDS : 900))
  local deadline=$((SECONDS + limit)) qr_gone node_gone
  while :; do
    qr_gone=0 node_gone=0
    resource_gone queued-resources describe "$QR" || qr_gone=$?
    resource_gone tpu-vm describe "$NAME" || node_gone=$?
    if ((qr_gone == 0 && node_gone == 0)); then
      note "$QR and $NAME are gone from zone $ZONE of project $PROJECT"
      return 0
    fi
    if ((SECONDS >= deadline)); then
      ((qr_gone == 0)) || echo "tpu_vm.sh: $QR is still there, or its state could not be read" >&2
      ((node_gone == 0)) || echo "tpu_vm.sh: $NAME is still there, or its state could not be read" >&2
      die "not both gone after $limit s. Look at them with: ${GC[*]} compute tpus queued-resources describe $QR --zone $ZONE --project $PROJECT"
    fi
    sleep "$POLL_SECONDS"
  done
}

cmd_delete() {
  (($# == 0)) || bad_usage "delete takes no arguments after NAME"
  refuse_empty_confirmation delete
  make_stage # for gcloud's error text
  if [[ $DRY_RUN == 1 ]]; then
    echo "# first, whether $QR exists, and if it does, that its creation time is the one recorded in"
    echo "# $RECORD (or CONFIRM_CREATE_TIME). If not, nothing is deleted:"
    show_read_live_qr
    echo "# then the queued resource (--force also deletes the node it provisioned):"
    gcloud_tpu queued-resources delete "$QR" --force --quiet "${LOCATION[@]}"
    delete_node
    wait_until_gone
    echo "# then remove $RECORD"
    return 0
  fi
  check_records_directory
  local status=0
  QR_OURS=0
  read_live_qr || status=$?
  case $status in
    0)
      case $(ownership) in
        record | confirmed) QR_OURS=1 ;;
        *) refuse_queued_resource delete ;;
      esac
      # The queued resource first: --force also deletes the node it provisioned.
      delete_resource "queued resource $QR" queued-resources delete "$QR" --force --quiet "${LOCATION[@]}"
      ;;
    1)
      note "queued resource $QR does not exist in zone $ZONE of project $PROJECT (deleted already)"
      # A node it left behind is ours if this machine created a queued
      # resource of that name (a delete that was interrupted).
      if [[ -n $(recorded_create_time) ]]; then
        QR_OURS=1
      fi
      ;;
    *) die "cannot read the queued resource $QR in zone $ZONE of project $PROJECT, so nothing is deleted (it might be someone else's)" ;;
  esac
  delete_node
  wait_until_gone
  if [[ -e $RECORD ]]; then
    rm -f -- "$RECORD"
    note "removed the record $RECORD"
  fi
}

# ---- main

main() {
  case ${1:-} in
    -h | --help | help)
      usage
      exit 0
      ;;
  esac
  (($# >= 2)) || bad_usage "needs a subcommand and a NAME"
  local subcommand=$1
  NAME=$2
  shift 2
  case $subcommand in
    create | setup | run | fetch | delete) ;;
    *) bad_usage "unknown subcommand '$subcommand'" ;;
  esac
  check_settings
  # How the command lines printed for you to copy run this script.
  SELF_COMMAND="$(settings_prefix)bash $SELF"
  QR=$NAME-qr
  RECORD=$RECORDS/$PROJECT/$ZONE/$QR
  TARGET=$NAME
  if [[ -n $SSH_USER ]]; then
    TARGET=$SSH_USER@$NAME
  fi
  LOCATION=(--zone "$ZONE" --project "$PROJECT")
  "cmd_$subcommand" "$@"
}

main "$@"
