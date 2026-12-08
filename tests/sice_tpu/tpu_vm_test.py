# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for `experiments/experiment_scripts/tpu_vm.sh` and its README section.

Most runs of the script here set `DRY_RUN=1`: the script prints the commands
it would run instead of running them, so nothing talks to Google Cloud and no
`gcloud` is needed (`test_dry_run_never_runs_gcloud` checks that). The files
the script sends to the VM are printed too, between `# --- BEGIN <file> ---`
and `# --- END <file> ---` lines.

The dry runs skip what the script does with gcloud's answers: the waits, the
checks before a create or a delete, the records of the queued resources it
created, the merge of fetched files and the files `setup` packs. The tests
under "Against a stub gcloud" run those for real, with `GCLOUD` naming a shell
script in the test's temporary directory that logs its arguments and answers
from files, and `XDG_STATE_HOME` (where the records go) a directory there too.
The stub is also the first `gcloud` on the PATH of those runs. The command
lines that the script prints for you to copy are run as printed, with a
`GCLOUD` that names no command unless the line sets it, or in an environment
that exports other settings, as your shell may. Nothing there talks to Google
Cloud either, and the stub runs no command of the script except `fetch`'s pack
command, in a temporary directory that stands in for the VM's home. The two
scripts that `setup` and `run` send to the VM are run too, with a PATH of stubs
and a few system tools and nothing else, so nothing of the host's (a real uv,
apt-get or curl) is reachable and nothing is installed or downloaded.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import stat
import subprocess
import tarfile

import pytest

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
SCRIPT = os.path.join(_ROOT, "experiments", "experiment_scripts", "tpu_vm.sh")
# The settings of the script (and run_main.sh's, which `run` forwards) that a
# developer's shell might already define.
_SETTINGS = (
    "PROJECT",
    "ZONE",
    "TYPE",
    "RUNTIME",
    "SPOT",
    "GCLOUD",
    "DRY_RUN",
    "SSH_USER",
    "WAIT_SECONDS",
    "POLL_SECONDS",
    "CONFIRM_CREATE_TIME",
    "XDG_STATE_HOME",
    "MODELS",
    "SEEDS",
    "EPOCHS",
)
_ALL_SUBCOMMANDS = (
    ("create", "sice-tpu"),
    ("setup", "sice-tpu"),
    ("setup", "sice-tpu", "duckdb", "syn job"),
    ("run", "sice-tpu", "postgres", "tpch"),
    ("fetch", "sice-tpu"),
    ("delete", "sice-tpu"),
)


def _dry_run(
    *args: str, check: bool = True, script: str = SCRIPT, **env: str
) -> subprocess.CompletedProcess[str]:
  """Runs `tpu_vm.sh` with `DRY_RUN=1` and the given settings."""
  environ = {k: v for k, v in os.environ.items() if k not in _SETTINGS}
  environ.update({"DRY_RUN": "1", **env})
  return subprocess.run(
      ["bash", script, *args],
      env=environ,
      capture_output=True,
      text=True,
      check=check,
  )


def _command(out: str, *parts: str) -> str:
  """The one printed command line that contains every one of `parts`."""
  lines = [
      line
      for line in out.splitlines()
      if line.startswith("+ ") and all(part in line for part in parts)
  ]
  assert len(lines) == 1, (parts, out)
  return lines[0]


def _file(out: str, name: str) -> str:
  """The text of the file `name` that the script prints it would send."""
  begin, end = f"# --- BEGIN {name} ---\n", f"# --- END {name} ---\n"
  assert out.count(begin) == out.count(end) == 1, name
  return out.split(begin)[1].split(end)[0]


def _run_script(*args: str, **env: str) -> str:
  """The file `run` sends to the VM, for `run`'s arguments after the name."""
  return _file(_dry_run("run", *args, **env).stdout, "tpu_vm_run.sh")


def _plan_directories(out: str) -> set[str]:
  """Every `queryPlans/<dataset>/<system>` path in `out`."""
  return set(re.findall(r"queryPlans/[\w.-]+/[\w.-]+", out))


# `create`.


def test_create_dry_run_prints_queued_resource_command():
  out = _dry_run("create", "sice-tpu").stdout
  assert (
      "queued-resources create sice-tpu-qr --node-id sice-tpu"
      " --accelerator-type v4-8" in out
  )
  assert "--zone us-central2-b" in out
  assert "--project tpu-for-db" in out
  assert "--spot" not in out


def test_create_uses_the_runtime_version_and_waits_for_active():
  out = _dry_run("create", "sice-tpu").stdout
  create = _command(out, "queued-resources create")
  assert "--runtime-version tpu-ubuntu2204-base" in create
  describe = _command(
      out, "queued-resources describe sice-tpu-qr", "value(state.state)"
  )
  assert "--zone us-central2-b --project tpu-for-db" in describe


def test_create_dry_run_looks_for_the_queued_resource_and_its_record_first():
  # What create does with the answer is tested against a stub gcloud below.
  out = _dry_run("create", "sice-tpu", XDG_STATE_HOME="/state").stdout
  commands = [line for line in out.splitlines() if line.startswith("+ ")]
  check = _command(
      out,
      "queued-resources describe sice-tpu-qr",
      "value(createTime,state.state)",
  )
  assert "--zone us-central2-b --project tpu-for-db" in check
  create = _command(out, "queued-resources create")
  assert commands.index(check) < commands.index(create)
  assert "/state/sice_tpu_vm/tpu-for-db/us-central2-b/sice-tpu-qr" in out


def test_create_dry_run_with_a_confirmation_shows_no_create_call():
  # CONFIRM_CREATE_TIME takes a queued resource that exists as yours, and
  # create then requests none: it waits for that one or stops.
  out = _dry_run(
      "create", "sice-tpu", CONFIRM_CREATE_TIME="2026-12-02T08:30:00.5Z"
  ).stdout
  assert "queued-resources create" not in out
  _command(
      out,
      "queued-resources describe sice-tpu-qr",
      "value(createTime,state.state)",
  )
  _command(out, "queued-resources describe sice-tpu-qr", "value(state.state)")
  narration = " ".join(
      line[2:] for line in out.splitlines() if line.startswith("# ")
  )
  assert "only takes an existing queued resource as yours" in narration
  assert "creates nothing" in narration


def test_dry_runs_write_no_record(tmp_path):
  for args in _ALL_SUBCOMMANDS:
    _dry_run(*args, XDG_STATE_HOME=str(tmp_path))
  assert list(tmp_path.iterdir()) == []


def test_create_spot_adds_the_spot_flag():
  out = _dry_run("create", "sice-tpu", SPOT="1").stdout
  assert "--spot" in _command(out, "queued-resources create")


def test_settings_reach_the_command():
  out = _dry_run(
      "create",
      "my-vm",
      PROJECT="my-project",
      ZONE="europe-west4-a",
      TYPE="v6e-8",
      RUNTIME="v2-alpha-tpuv6e",
      SPOT="1",
  ).stdout
  create = _command(out, "queued-resources create")
  assert (
      "queued-resources create my-vm-qr --node-id my-vm"
      " --accelerator-type v6e-8 --runtime-version v2-alpha-tpuv6e"
      " --zone europe-west4-a --project my-project --spot" in create
  )


def test_gcloud_setting_names_the_command():
  out = _dry_run("create", "sice-tpu", GCLOUD="/opt/sdk/bin/gcloud").stdout
  assert _command(out, "queued-resources create").startswith(
      "+ /opt/sdk/bin/gcloud compute tpus queued-resources create"
  )


@pytest.mark.parametrize("type_", ["v4-8", "v5litepod-8", "v6e-4"])
def test_single_host_types_get_no_warning(type_):
  assert "single host" not in _dry_run("create", "vm", TYPE=type_).stderr


@pytest.mark.parametrize("type_", ["v4-16", "v4-32", "v5litepod-16"])
def test_other_types_get_a_single_host_warning(type_):
  result = _dry_run("create", "vm", TYPE=type_)
  assert "single host" in result.stderr
  assert type_ in result.stderr
  assert "queued-resources create" in result.stdout  # a warning, not a stop


# `setup`.


def test_setup_copies_the_archive_and_only_the_needed_plans():
  out = _dry_run("setup", "sice-tpu", "postgres", "tpch").stdout
  archive = _command(out, "git -C", "archive")
  assert archive.endswith(" HEAD")
  assert "--prefix=sice/" in archive
  # -h: queryPlans/tpch is a symlink in some checkouts. The directory is
  # named by <dataset>/<system>, never queryPlans/ as a whole.
  plans = _command(out, "tar -chzf")
  root = re.search(r"-C (\S+) queryPlans/tpch/postgres$", plans).group(1)
  assert os.path.realpath(root) == os.path.realpath(_ROOT)
  assert _plan_directories(out) == {"queryPlans/tpch/postgres"}


def test_setup_defaults_to_the_tpch_plans_of_postgres():
  out = _dry_run("setup", "sice-tpu").stdout
  assert _plan_directories(out) == {"queryPlans/tpch/postgres"}


def test_setup_follows_run_mains_plan_directories():
  # run_main.sh reads ../queryPlans/<imdb for syn, job, job_full>/<system>/.
  out = _dry_run("setup", "sice-tpu", "duckdb", "syn job job_full").stdout
  assert _plan_directories(out) == {"queryPlans/imdb/duckdb"}
  assert out.count("+ tar -chzf") == 1
  out = _dry_run("setup", "sice-tpu", "spark").stdout
  assert _plan_directories(out) == {
      f"queryPlans/{dataset}/spark"
      for dataset in ("tpch", "tpcds", "imdb", "stats")
  }
  assert out.count("+ tar -chzf") == 4


def test_setup_sends_everything_in_one_copy_and_runs_the_remote_script():
  out = _dry_run("setup", "sice-tpu", "postgres", "tpch").stdout
  scp = _command(out, "tpu-vm scp")
  assert "sice_src.tar.gz" in scp and "tpu_vm_setup.sh" in scp
  assert scp.count("plans_tpch_postgres.tar.gz") == 1
  assert "sice-tpu:~/" in scp
  assert "--zone us-central2-b --project tpu-for-db --worker 0" in scp
  ssh = _command(out, "tpu-vm ssh sice-tpu", "bash tpu_vm_setup.sh")
  assert "sice_src.tar.gz plans_tpch_postgres.tar.gz" in ssh
  assert "--worker 0" in ssh  # a single host: worker 0


def test_setup_installs_the_environment_the_backend_needs():
  script = _file(_dry_run("setup", "sice-tpu").stdout, "tpu_vm_setup.sh")
  # The Tunix commit builds C++ extensions at install time, and the run
  # needs tmux.
  assert re.search(r"apt[-_]get[^\n]* install -y [^\n]*build-essential", script)
  assert re.search(r"install -y [^\n]*\btmux\b", script)
  # JAX and Flax need Python >= 3.12, which the VM image does not ship.
  assert "curl -LsSf https://astral.sh/uv/install.sh" in script
  assert re.search(r"^\s*uv venv [^\n]*--python 3\.12 ", script, re.MULTILINE)
  # CPU PyTorch for the shared data preparation, then the TPU requirements,
  # in one pip call so that pip resolves the two files together.
  pip = script.split("-m pip install")[1].split("; then")[0]
  assert "--extra-index-url https://download.pytorch.org/whl/cpu" in pip
  assert "-r requirements.txt" in pip and "-r requirements-tpu.txt" in pip
  # A failed install says why instead of leaving a half-built environment.
  assert re.search(r"ERROR: .*requirements-tpu\.txt", script)
  assert "google-tunix" in script and "g++" in script
  # JAX has to see the TPU, or the install is not usable.
  assert "jax.devices()" in script and '"tpu"' in script


def test_setup_warns_about_changes_that_git_archive_cannot_copy(tmp_path):
  # A copy of the script in a repository of its own: ROOT is the repository
  # the script sits in.
  scripts = tmp_path / "experiments" / "experiment_scripts"
  scripts.mkdir(parents=True)
  script = shutil.copy(SCRIPT, scripts)
  (tmp_path / "tracked.txt").write_text("one\n")
  git = [
      "git",
      "-C",
      str(tmp_path),
      "-c",
      "user.name=t",
      "-c",
      "user.email=t@example.com",
      "-c",
      "commit.gpgsign=false",
  ]
  subprocess.run([*git, "init", "-q"], check=True)
  subprocess.run([*git, "add", "."], check=True)
  subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
  clean = _dry_run("setup", "vm", script=script)
  assert "uncommitted" not in clean.stderr
  (tmp_path / "tracked.txt").write_text("two\n")
  dirty = _dry_run("setup", "vm", script=script)
  assert "uncommitted" in dirty.stderr and "tracked.txt" in dirty.stderr


# `run`.


def test_run_starts_run_main_in_tmux_with_a_log_file():
  out = _dry_run("run", "sice-tpu", "postgres", "tpch").stdout
  script = _file(out, "tpu_vm_run.sh")
  assert "RUN_ARGS=(postgres tpch)" in script
  assert (
      "BACKEND=tpu bash experiments/experiment_scripts/run_main.sh"
      ' "${RUN_ARGS[@]}"' in script
  )
  assert "tmux new-session -d" in script
  assert "tee -a" in script and "experiments/logs/" in script
  # The plan directories the run reads must be on the VM.
  assert "queryPlans/tpch/postgres" in script
  assert "tpu_vm_run.sh" in _command(out, "tpu-vm scp")
  ssh = _command(out, "tpu-vm ssh sice-tpu", "bash tpu_vm_run.sh")
  assert "--zone us-central2-b --project tpu-for-db" in ssh


def test_run_forwards_run_mains_settings():
  out = _dry_run(
      "run",
      "sice-tpu",
      "postgres",
      "tpch",
      SEEDS="43 44",
      MODELS="google/bert_uncased_L-2_H-256_A-4",
      EPOCHS="2",
  ).stdout
  script = _file(out, "tpu_vm_run.sh")
  assert "SEEDS=43\\ 44" in script
  assert "MODELS=google/bert_uncased_L-2_H-256_A-4" in script
  assert "EPOCHS=2" in script


def test_run_forwards_nothing_it_was_not_given():
  assert "RUN_ENV=()" in _run_script("vm", "postgres", "tpch")


def test_run_keeps_a_quoted_workload_list_as_one_argument():
  # run_main.sh reads its workloads from $2, as one word list.
  script = _run_script("vm", "duckdb", "syn job")
  assert "RUN_ARGS=(duckdb syn\\ job)" in script
  assert "queryPlans/imdb/duckdb" in script


def test_run_takes_the_arguments_of_run_main_only():
  # run_main.sh reads a system and one workload argument and ignores the
  # rest, so a flag like --tpu_precision would be dropped without a word.
  result = _dry_run(
      "run", "sice-tpu", "postgres", "tpch", "--tpu_precision", "fp32",
      check=False,
  )  # fmt: skip
  assert result.returncode != 0
  assert "run_main.sh" in result.stderr
  assert "compute tpus" not in result.stdout


@pytest.mark.parametrize("system", ["oracle", "", "postgres;ls"])
def test_run_rejects_an_unknown_system(system):
  result = _dry_run("run", "sice-tpu", system, "tpch", check=False)
  assert result.returncode != 0
  assert "SYSTEM must be postgres, duckdb or spark" in result.stderr
  assert "compute tpus" not in result.stdout


@pytest.mark.parametrize("workload", ["tpch;ls", "$(id)", "tpch syn|id", "*"])
def test_run_rejects_workloads_that_are_not_names(workload):
  result = _dry_run("run", "sice-tpu", "postgres", workload, check=False)
  assert result.returncode != 0
  assert "WORKLOADS must be workload names" in result.stderr
  assert "compute tpus" not in result.stdout


def test_run_needs_a_system():
  result = _dry_run("run", "sice-tpu", check=False)
  assert result.returncode != 0
  assert "Usage" in result.stderr


# `fetch`.


def test_fetch_dry_run_packs_downloads_and_names_where_it_merges():
  # What fetch does with the files is tested against a stub gcloud below.
  out = _dry_run("fetch", "sice-tpu").stdout
  pack = _command(out, "tpu-vm ssh sice-tpu")
  assert "results" in pack and "logs" in pack
  assert "sice/experiments" in pack
  scp = _command(out, "tpu-vm scp")
  assert "sice-tpu:sice_fetch.tar.gz" in scp
  assert "--zone us-central2-b --project tpu-for-db" in scp
  assert re.search(r"into \S*/experiments\b", out)


# `delete`.


def test_delete_dry_run_asks_who_made_each_resource_before_deleting_it():
  # What delete does with the answers is tested against a stub gcloud below.
  out = _dry_run("delete", "sice-tpu", XDG_STATE_HOME="/state").stdout
  commands = [line for line in out.splitlines() if line.startswith("+ ")]
  check = _command(
      out,
      "queued-resources describe sice-tpu-qr",
      "value(createTime,state.state)",
  )
  qr = _command(out, "queued-resources delete sice-tpu-qr")
  assert "--force" in qr and "--quiet" in qr
  assert "--zone us-central2-b --project tpu-for-db" in qr
  owner = _command(out, "tpu-vm describe sice-tpu", "value(queuedResource)")
  node = _command(out, "tpu-vm delete sice-tpu")
  assert "--zone us-central2-b --project tpu-for-db" in node
  assert (
      commands.index(check)
      < commands.index(qr)
      < commands.index(owner)
      < commands.index(node)
  )
  # The queued resource is deleted only if this machine's record is of it.
  assert "/state/sice_tpu_vm/tpu-for-db/us-central2-b/sice-tpu-qr" in out
  # Then it checks that both are gone.
  _command(out, "queued-resources describe sice-tpu-qr", "value(name)")
  _command(out, "tpu-vm describe sice-tpu", "value(name)")


def test_delete_touches_only_the_resource_it_names():
  # The project is shared with other TPU users: no listing, no patterns, no
  # other names.
  out = _dry_run("delete", "sice-tpu").stdout
  commands = [line for line in out.splitlines() if line.startswith("+ ")]
  assert commands
  for line in commands:
    assert " list" not in line and "*" not in line, line
    assert "--all" not in line and "--filter" not in line, line
    names = set(re.findall(r"\bsice-[\w-]*", line))
    assert names <= {"sice-tpu", "sice-tpu-qr"}, line


# Arguments and settings the script refuses.


@pytest.mark.parametrize(
    "name",
    ["", "Sice", "sice_tpu", "-x", "1tpu", "a b", "x;ls", "a" * 60, "tpu-"],
)
def test_names_that_gcloud_would_not_accept_are_rejected(name):
  result = _dry_run("create", name, check=False)
  assert result.returncode != 0
  assert f"NAME '{name}' must be" in result.stderr
  assert "compute tpus" not in result.stdout


def test_unknown_subcommand_prints_usage():
  result = _dry_run("restart", "sice-tpu", check=False)
  assert result.returncode != 0
  assert "Usage" in result.stderr
  assert "create" in result.stderr and "delete" in result.stderr


def test_missing_name_prints_usage():
  result = _dry_run("create", check=False)
  assert result.returncode != 0
  assert "Usage" in result.stderr


@pytest.mark.parametrize(
    "setting",
    [
        {"SPOT": "yes"},
        {"DRY_RUN": "2"},
        {"ZONE": "us-central2-b --spot"},
        {"PROJECT": "p;ls"},
        {"TYPE": "v4-8 v4-16"},
    ],
)
def test_malformed_settings_are_rejected(setting):
  result = _dry_run("create", "sice-tpu", check=False, **setting)
  assert result.returncode != 0
  (variable,) = setting
  assert f"{variable}='{setting[variable]}' is not" in result.stderr
  assert "compute tpus" not in result.stdout


def test_help_exits_zero_and_lists_the_settings():
  out = _dry_run("--help", XDG_STATE_HOME="/state").stdout
  assert "Usage" in out
  for setting in ("PROJECT", "ZONE", "TYPE", "RUNTIME", "SPOT", "GCLOUD"):
    assert setting in out
  assert "DRY_RUN" in out and "single host" in out
  # Where the records are, and how to take a queued resource without one,
  # which is all that create does with CONFIRM_CREATE_TIME set.
  assert "/state/sice_tpu_vm" in out and "CONFIRM_CREATE_TIME" in out
  text = " ".join(out.split())
  assert "With CONFIRM_CREATE_TIME set, create requests nothing" in text
  assert "if NAME-qr does not exist in ZONE of PROJECT, it stops" in text


# The script itself.


def test_script_is_valid_bash_with_the_license_header_and_strict_mode():
  subprocess.run(["bash", "-n", SCRIPT], check=True)
  with open(SCRIPT, encoding="utf-8") as f:
    text = f.read()
  lines = text.splitlines()
  assert lines[0] == "#!/usr/bin/env bash"
  assert lines[1] == "# Copyright (c) 2025 Anonymous Authors"
  assert lines[2] == "# SPDX-License-Identifier: MIT"
  assert "set -euo pipefail" in lines
  assert os.stat(SCRIPT).st_mode & stat.S_IXUSR
  # Arguments are validated and quoted, never evaluated.
  assert not re.search(r"\beval\b", text)


@pytest.mark.parametrize(
    "name,args",
    [
        ("tpu_vm_setup.sh", ("setup", "vm")),
        ("tpu_vm_run.sh", ("run", "vm", "postgres")),
    ],
)
def test_the_files_sent_to_the_vm_are_valid_bash(tmp_path, name, args):
  path = tmp_path / name
  path.write_text(_file(_dry_run(*args).stdout, name))
  subprocess.run(["bash", "-n", str(path)], check=True)


def test_dry_run_never_runs_gcloud(tmp_path):
  # A GCLOUD that leaves a mark when it runs.
  fake = tmp_path / "gcloud"
  mark = tmp_path / "called"
  fake.write_text(f"#!/usr/bin/env bash\ntouch '{mark}'\nexit 1\n")
  fake.chmod(0o755)
  for args in _ALL_SUBCOMMANDS:
    result = _dry_run(*args, GCLOUD=str(fake))
    assert f"+ {fake} compute tpus" in result.stdout, args
  assert not mark.exists()


# Against a stub gcloud.

_GCLOUD_STUB = r"""#!/usr/bin/env bash
# A stand-in for gcloud. It logs its arguments to $STUB_STATE/calls and answers
# from the files in $STUB_STATE:
#   qr_exists, node_exists  the queued resource and the node exist
#   qr_create_time          the queued resource's createTime; create writes
#                           $STUB_CREATE_TIME (default 2026-12-03T10:00:00.000001Z,
#                           none if it is set and empty)
#   qr_states               the queued resource's state, one line per poll
#   node_qr                 the node's queuedResource field
#   denied                  describe and delete fail with PERMISSION_DENIED
#   denied_node             only those of the node (tpu-vm) fail
#   denied_check            only `describe --format value(name)` fails
#   denied_state            only `describe --format value(state.state)` fails
# `tpu-vm scp` copies between $STUB_VM and local paths. `tpu-vm ssh` runs
# nothing but fetch's pack command, with $STUB_VM as the VM's home.
set -u
echo "$*" >>"$STUB_STATE/calls"
group=${3:-} verb=${4:-}
shift 4
pos=() format="" command=""
while (($#)); do
  case $1 in
    --format) format=$2; shift 2 ;;
    --command) command=$2; shift 2 ;;
    --zone | --project | --worker | --node-id | --accelerator-type | --runtime-version) shift 2 ;;
    --*) shift ;;
    *) pos+=("$1"); shift ;;
  esac
done
name=${pos[0]:-}
if [[ ( -e $STUB_STATE/denied && $verb != ssh && $verb != scp ) ||
  ( -e $STUB_STATE/denied_node && $group == tpu-vm && $verb != ssh && $verb != scp ) ||
  ( -e $STUB_STATE/denied_check && $verb == describe && $format == "value(name)" ) ||
  ( -e $STUB_STATE/denied_state && $verb == describe && $format == "value(state.state)" ) ]]; then
  echo "ERROR: (gcloud.compute.tpus.$group.$verb) PERMISSION_DENIED: Permission 'tpu.nodes.$verb' denied on 'projects/tpu-for-db/locations/us-central2-b/nodes/$name'" >&2
  exit 1
fi
missing() { # missing KIND: the resource does not exist
  echo "ERROR: (gcloud.compute.tpus.$group.$verb) NOT_FOUND: Resource 'projects/tpu-for-db/locations/us-central2-b/$1/$name' was not found" >&2
  exit 1
}
case "$group $verb" in
  "queued-resources create")
    touch "$STUB_STATE/qr_exists"
    echo "${STUB_CREATE_TIME-2026-12-03T10:00:00.000001Z}" >"$STUB_STATE/qr_create_time"
    ;;
  "queued-resources describe")
    [[ -e $STUB_STATE/qr_exists ]] || missing queuedResources
    case $format in
      "value(state.state)")
        head -n 1 "$STUB_STATE/qr_states"
        if (($(wc -l <"$STUB_STATE/qr_states") > 1)); then
          tail -n +2 "$STUB_STATE/qr_states" >"$STUB_STATE/qr_states.next"
          mv "$STUB_STATE/qr_states.next" "$STUB_STATE/qr_states"
        fi
        ;;
      "value(createTime,state.state)")
        # gcloud's value() separates the values with a tab.
        printf '%s\t%s\n' "$(cat "$STUB_STATE/qr_create_time" 2>/dev/null)" \
          "$(head -n 1 "$STUB_STATE/qr_states")"
        ;;
      "yaml(state)") printf 'state:\n  state: %s\n' "$(head -n 1 "$STUB_STATE/qr_states")" ;;
      *) echo "projects/tpu-for-db/locations/us-central2-b/queuedResources/$name" ;;
    esac
    ;;
  "queued-resources delete")
    [[ -e $STUB_STATE/qr_exists ]] || missing queuedResources
    rm -f "$STUB_STATE/qr_exists" "$STUB_STATE/qr_create_time"
    # --force deletes the node that this queued resource provisioned, too.
    if [[ $(cat "$STUB_STATE/node_qr" 2>/dev/null) == */queuedResources/$name ]]; then
      rm -f "$STUB_STATE/node_exists"
    fi
    echo "Deleted queued resource [$name]."
    ;;
  "tpu-vm describe")
    [[ -e $STUB_STATE/node_exists ]] || missing nodes
    case $format in
      "value(queuedResource)") cat "$STUB_STATE/node_qr" 2>/dev/null || true ;;
      *) echo "projects/tpu-for-db/locations/us-central2-b/nodes/$name" ;;
    esac
    ;;
  "tpu-vm delete")
    [[ -e $STUB_STATE/node_exists ]] || missing nodes
    rm -f "$STUB_STATE/node_exists"
    echo "Deleted node [$name]."
    ;;
  "tpu-vm ssh")
    if [[ $command == 'cd "$HOME/sice/experiments"'* ]]; then
      HOME=$STUB_VM bash -c "$command"
    fi
    ;;
  "tpu-vm scp")
    last=$((${#pos[@]} - 1))
    if [[ ${pos[last]} == *:* ]]; then
      for ((i = 0; i < last; i++)); do cp -- "${pos[i]}" "$STUB_VM/"; done
    else
      cp -- "$STUB_VM/${pos[0]#*:}" "${pos[last]}"
    fi
    ;;
  *)
    echo "stub gcloud: unexpected command: $*" >&2
    exit 2
    ;;
esac
"""
_QR_PREFIX = "projects/tpu-for-db/locations/us-central2-b/queuedResources/"
# The createTime the stub gives a queued resource that `create` creates, and
# that of a teammate's queued resource of the same name.
_CREATED = "2026-12-03T10:00:00.000001Z"
_TEAMMATES = "2026-12-02T08:30:00.5Z"
# The settings that pick the resources, at their defaults. Every command line
# that the script prints for you to copy sets them, to the values of its run.
_RESOURCE_DEFAULTS = {
    "PROJECT": "tpu-for-db",
    "ZONE": "us-central2-b",
    "TYPE": "v4-8",
    "RUNTIME": "tpu-ubuntu2204-base",
    "SPOT": "0",
}
# Seconds a run of the script against the stub may take. A run takes well under
# one, and a script that loops on fails its test instead of hanging the suite.
_TIMEOUT = 30
_GIT = (
    *("git", "-c", "user.name=t", "-c", "user.email=t@example.com"),
    *("-c", "commit.gpgsign=false"),
)


class _World:
  """A checkout the script sits in, a stub gcloud and a VM's home directory.

  Attributes:
    root: The checkout. The script is a copy in it, so `fetch` writes into
      `root/experiments`, not into this repository.
    state: The stub's state directory, `$STUB_STATE`.
    vm: The directory that stands in for the VM's home, `$STUB_VM`.
    gcloud: The stub.
    state_home: `$XDG_STATE_HOME` of the runs, where the script keeps its
      records.
  """

  def __init__(self, tmp_path):
    self.root = tmp_path / "checkout"
    scripts = self.root / "experiments" / "experiment_scripts"
    scripts.mkdir(parents=True)
    self.script = shutil.copy(SCRIPT, scripts)
    self.state = tmp_path / "state"
    self.state.mkdir()
    self.vm = tmp_path / "vm"
    self.vm.mkdir()
    self.gcloud = tmp_path / "gcloud"
    self.gcloud.write_text(_GCLOUD_STUB)
    self.gcloud.chmod(0o755)
    self.state_home = tmp_path / "state_home"
    self.set("qr_states", "ACTIVE\n")
    # A run with GCLOUD at its default finds the stub, not a real gcloud.
    path = self.environment()["PATH"]
    assert shutil.which("gcloud", path=path) == str(self.gcloud)

  def set(self, name: str, text: str = "") -> None:
    """Creates the stub's state file `name`."""
    (self.state / name).write_text(text)

  def has(self, name: str) -> bool:
    return (self.state / name).exists()

  def environment(self, **env: str | None) -> dict[str, str]:
    """The environment of a run: the stub, no waiting, and `env`.

    A variable that `env` sets to None is left out.
    """
    environ = {k: v for k, v in os.environ.items() if k not in _SETTINGS}
    environ.update(
        GCLOUD=str(self.gcloud),
        PATH=os.pathsep.join(
            (str(self.gcloud.parent), os.environ.get("PATH", os.defpath))
        ),
        STUB_STATE=str(self.state),
        STUB_VM=str(self.vm),
        WAIT_SECONDS="0",
        POLL_SECONDS="0",
        XDG_STATE_HOME=str(self.state_home),
    )
    environ.update(env)
    return {k: v for k, v in environ.items() if v is not None}

  def record(self, name: str = "sice-tpu", zone: str = "us-central2-b"):
    """The path of the record of the queued resource `name`-qr."""
    return (
        self.state_home / "sice_tpu_vm" / "tpu-for-db" / zone / f"{name}-qr"
    )

  def recorded(
      self, name: str = "sice-tpu", zone: str = "us-central2-b"
  ) -> dict[str, str]:
    """The fields of the record of `name`-qr."""
    lines = self.record(name, zone).read_text().splitlines()
    return dict(line.split("=", 1) for line in lines)

  def create(self, name: str = "sice-tpu", **env: str) -> None:
    """`create` `name`: a queued resource that this machine made."""
    result = self.run("create", name, **env)
    assert result.returncode == 0, result.stderr
    assert self.record(name).exists()

  def teammates(self, state: str = "ACTIVE") -> None:
    """A queued resource of the name that someone else made."""
    self.set("qr_exists")
    self.set("qr_create_time", _TEAMMATES + "\n")
    self.set("qr_states", state + "\n")

  def run(
      self, *args: str, **env: str | None
  ) -> subprocess.CompletedProcess[str]:
    """Runs the script for real, against the stub."""
    return subprocess.run(
        ["bash", self.script, *args],
        env=self.environment(**env),
        capture_output=True,
        text=True,
        check=False,
        timeout=_TIMEOUT,
    )

  def paste(
      self, line: str, **exported: str
  ) -> subprocess.CompletedProcess[str]:
    """Runs `line`, a command line the script printed for you to copy, in bash.

    It runs from the checkout, as printed, and only the line selects the
    project, the zone and the TPU: none of those settings is in the
    environment, except those of `exported`, as a shell that exports them
    passes them on. GCLOUD there names a command that does not exist, unless
    `exported` sets it, so a line that does not set it fails instead of
    running a gcloud.
    """
    exported = {"GCLOUD": str(self.state / "no-such-gcloud"), **exported}
    return subprocess.run(
        ["bash", "-c", line],
        cwd=self.root,
        env=self.environment(**exported),
        capture_output=True,
        text=True,
        check=False,
        timeout=_TIMEOUT,
    )

  def calls(self, group: str = "", verb: str = "") -> list[str]:
    """The stub's logged calls, those of `group` and `verb` if given."""
    path = self.state / "calls"
    lines = path.read_text().splitlines() if path.exists() else []
    prefix = " ".join(("compute", "tpus", group, verb)).strip() + " "
    return [line for line in lines if (line + " ").startswith(prefix)]

  def commit(self) -> None:
    """Commits everything in `root`, as `git archive HEAD` needs."""
    subprocess.run([*_GIT, "-C", str(self.root), "init", "-q"], check=True)
    subprocess.run([*_GIT, "-C", str(self.root), "add", "-A"], check=True)
    subprocess.run(
        [*_GIT, "-C", str(self.root), "commit", "-q", "-m", "x"], check=True
    )


@pytest.fixture
def world(tmp_path):
  return _World(tmp_path)


def _write(path, text="x\n"):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text)


# A command line that the script prints for you to copy: VAR=value words, if
# any, then this, a subcommand and NAME.
_SELF = "bash experiments/experiment_scripts/tpu_vm.sh"
_VALUE = r"(?:\\.|[^\s\\])*"  # a word without blanks, but escaped ones
_PRINTED = re.compile(
    rf"(?<!\S)((?:[A-Z_]+={_VALUE} )*){re.escape(_SELF)} ([a-z]+ [-a-z0-9]+)"
)


def _printed_commands(text: str) -> list[tuple[dict[str, str], str]]:
  """The command lines in `text` that run the script, as bash reads them.

  Args:
    text: What the script printed.

  Returns:
    For each, in order: the VAR=value words it starts with, as a dict of the
    values bash assigns, and its subcommand and NAME, e.g.
    `({"ZONE": "us-east1-d"}, "delete sice-tpu")`.
  """
  commands = []
  for match in _PRINTED.finditer(text):
    words = shlex.split(match.group(1))
    commands.append((dict(w.split("=", 1) for w in words), match.group(2)))
  return commands


def _printed_line(text: str, command: str) -> str:
  """The one command line in `text` that runs `command`, as printed.

  Args:
    text: What the script printed.
    command: The subcommand and NAME, e.g. `"delete sice-tpu"`.
  """
  (line,) = [
      m.group(0) for m in _PRINTED.finditer(text) if m.group(2) == command
  ]
  return line


def _confirmation(text: str, subcommand: str) -> str:
  """The printed line that takes sice-tpu-qr as yours, for `subcommand`."""
  (line,) = [
      line.strip()
      for line in text.splitlines()
      if line.strip().startswith("CONFIRM_CREATE_TIME=")
      and line.endswith(f" {subcommand} sice-tpu")
  ]
  return line


# `create` waits for the queued resource.


def test_create_waits_until_the_queued_resource_is_active(world):
  world.set(
      "qr_states",
      "WAITING_FOR_RESOURCES\nWAITING_FOR_RESOURCES\nPROVISIONING\nACTIVE\n",
  )
  result = world.run("create", "sice-tpu", WAIT_SECONDS="10")
  assert result.returncode == 0, result.stderr
  assert result.stdout.count("[tpu_vm] sice-tpu-qr: ") == 4
  assert "[tpu_vm] sice-tpu-qr: ACTIVE" in result.stdout
  create = world.calls("queued-resources", "create")
  assert len(create) == 1 and "sice-tpu-qr --node-id sice-tpu" in create[0]
  polls = [c for c in world.calls() if "value(state.state)" in c]
  assert len(polls) == 4


@pytest.mark.parametrize(
    "state", ["FAILED", "SUSPENDING", "SUSPENDED", "DELETING"]
)
def test_create_stops_at_a_state_the_queued_resource_does_not_leave(
    world, state
):
  world.set("qr_states", f"WAITING_FOR_RESOURCES\n{state}\n")
  result = world.run("create", "sice-tpu", WAIT_SECONDS="2")
  assert result.returncode != 0
  assert f"sice-tpu-qr is {state}" in result.stderr
  assert "tpu_vm.sh delete sice-tpu" in result.stderr
  # It stopped there instead of polling on.
  polls = [c for c in world.calls() if "value(state.state)" in c]
  assert len(polls) == 2


def test_create_gives_up_when_the_queued_resource_stays_queued(world):
  world.set("qr_states", "WAITING_FOR_RESOURCES\n")
  result = world.run("create", "sice-tpu", WAIT_SECONDS="0")
  assert result.returncode != 0
  assert "still WAITING_FOR_RESOURCES after 0 s" in result.stderr
  # How to wait for it again, and how to remove it.
  assert "tpu_vm.sh create sice-tpu waits for it again" in result.stderr
  assert "delete sice-tpu" in result.stderr


# `create` records what it creates, and waits again only for that.


def test_create_records_the_queued_resource_it_created(world):
  result = world.run("create", "sice-tpu")
  assert result.returncode == 0, result.stderr
  assert world.recorded() == {
      "project": "tpu-for-db",
      "zone": "us-central2-b",
      "queued_resource": "sice-tpu-qr",
      "create_time": _CREATED,
  }
  assert str(world.record()) in result.stdout
  # It looked for the queued resource first, and created it after.
  calls = world.calls("queued-resources")
  assert "value(createTime,state.state)" in calls[0]
  assert calls[1].startswith("compute tpus queued-resources create sice-tpu-qr")


def test_records_are_in_the_home_directory_without_xdg_state_home(
    world, tmp_path
):
  home = tmp_path / "home"
  result = world.run("create", "sice-tpu", XDG_STATE_HOME="", HOME=str(home))
  assert result.returncode == 0, result.stderr
  record = home / ".local/state/sice_tpu_vm/tpu-for-db/us-central2-b"
  assert (record / "sice-tpu-qr").read_text().endswith(f"={_CREATED}\n")


def test_create_waits_again_for_the_queued_resource_it_created(world):
  # Capacity waits are common: create gives up after WAIT_SECONDS, and the
  # queued resource stays in the queue.
  world.set("qr_states", "WAITING_FOR_RESOURCES\n")
  assert world.run("create", "sice-tpu").returncode != 0
  world.set("qr_states", "WAITING_FOR_RESOURCES\nPROVISIONING\nACTIVE\n")
  result = world.run("create", "sice-tpu", WAIT_SECONDS="10")
  assert result.returncode == 0, result.stderr
  assert "waiting for it again" in result.stdout
  assert "[tpu_vm] sice-tpu-qr: ACTIVE" in result.stdout
  # Created once, by the first run.
  assert len(world.calls("queued-resources", "create")) == 1
  assert world.recorded()["create_time"] == _CREATED


@pytest.mark.parametrize("recorded", [None, "2026-11-30T07:00:00Z"])
def test_create_leaves_a_queued_resource_it_did_not_create(world, recorded):
  # No record of it, or a record of an earlier queued resource of that name
  # (created by this machine and deleted since): either way the one there
  # now may be a teammate's.
  if recorded:
    world.create(STUB_CREATE_TIME=recorded)
  world.teammates(state="WAITING_FOR_RESOURCES")
  calls = len(world.calls())
  result = world.run("create", "sice-tpu")
  assert result.returncode == 1
  # It only looked: no create call, no waiting, the record unchanged.
  (call,) = world.calls()[calls:]
  assert "describe sice-tpu-qr" in call and "createTime" in call
  if recorded:
    assert world.recorded()["create_time"] == recorded
    assert f"created {recorded}" in result.stderr
  else:
    assert not world.record().exists()
  # What it found, and the setting that takes it as yours, with the settings
  # of the run (GCLOUD too: the stub is not the default).
  assert f"created {_TEAMMATES}, state WAITING_FOR_RESOURCES" in result.stderr
  assert "may be someone else's" in result.stderr
  confirmed = {
      "CONFIRM_CREATE_TIME": _TEAMMATES,
      **_RESOURCE_DEFAULTS,
      "GCLOUD": str(world.gcloud),
  }
  assert _printed_commands(result.stderr) == [
      (confirmed, "create sice-tpu"),
      (confirmed, "delete sice-tpu"),
  ]
  assert "choose another NAME" in result.stderr


def test_create_waits_for_a_queued_resource_its_owner_confirms(world):
  # Made by a tpu_vm.sh that kept no records: the owner names its creation
  # time, and create records it and waits for it.
  world.teammates(state="WAITING_FOR_RESOURCES")
  world.set("qr_states", "WAITING_FOR_RESOURCES\nACTIVE\n")
  result = world.run(
      "create", "sice-tpu", WAIT_SECONDS="10", CONFIRM_CREATE_TIME=_TEAMMATES
  )
  assert result.returncode == 0, result.stderr
  assert world.calls("queued-resources", "create") == []
  assert world.recorded()["create_time"] == _TEAMMATES
  assert "[tpu_vm] sice-tpu-qr: ACTIVE" in result.stdout
  # From now on the record is enough.
  assert world.run("create", "sice-tpu").returncode == 0


def test_create_refuses_a_confirmation_of_another_creation_time(world):
  world.teammates()
  result = world.run("create", "sice-tpu", CONFIRM_CREATE_TIME=_CREATED)
  assert result.returncode == 1
  assert f"CONFIRM_CREATE_TIME={_CREATED} is not its creation time" in (
      result.stderr
  )
  assert world.calls("queued-resources", "create") == []
  assert not world.record().exists()


@pytest.mark.parametrize(
    "settings",
    [{}, {"ZONE": "us-east1-d"}, {"PROJECT": "my-grant"}],
    ids=["defaults", "zone", "project"],
)
def test_create_requests_nothing_when_the_queued_resource_to_confirm_is_absent(
    world, settings
):
  # CONFIRM_CREATE_TIME takes a queued resource that exists as yours. With
  # none in this zone and project, the one it names is elsewhere (or gone),
  # and a new request here is not what was asked for, in any zone or project.
  result = world.run(
      "create", "sice-tpu", CONFIRM_CREATE_TIME=_TEAMMATES, **settings
  )
  assert result.returncode == 1
  zone = settings.get("ZONE", "us-central2-b")
  project = settings.get("PROJECT", "tpu-for-db")
  # It only looked, and only there: no create call, no record anywhere.
  (call,) = world.calls()
  assert "queued-resources describe sice-tpu-qr" in call
  assert f"--zone {zone} --project {project}" in call
  assert not world.state_home.exists()
  assert (
      f"sice-tpu-qr does not exist in zone {zone} of project {project}"
  ) in result.stderr
  assert "only takes an existing queued resource as yours" in result.stderr
  assert (
      "check ZONE and PROJECT, or unset CONFIRM_CREATE_TIME to request a new"
      " one"
  ) in result.stderr


@pytest.mark.parametrize("subcommand", ["create", "delete"])
def test_an_empty_confirmation_is_refused_before_anything_changes(
    world, subcommand
):
  # CONFIRM_CREATE_TIME="$(...)" whose command failed: set, but to nothing,
  # which names no creation time. Taken as unset, create would request a new
  # queued resource here, and delete would delete the one this machine
  # recorded, without the confirmation that was meant.
  if subcommand == "delete":
    world.create()
    world.set("node_exists")
    world.set("node_qr", _QR_PREFIX + "sice-tpu-qr\n")
  before = len(world.calls())
  result = world.run(subcommand, "sice-tpu", CONFIRM_CREATE_TIME="")
  assert result.returncode == 2
  assert "CONFIRM_CREATE_TIME is set but empty" in result.stderr
  assert (
      "It must hold the creation time (createTime) of the queued resource"
      " sice-tpu-qr, as create and delete print it"
  ) in result.stderr
  # Nothing was created or deleted, and the record is as it was.
  changes = [
      c for c in world.calls()[before:] if c.split()[3] in ("create", "delete")
  ]
  assert changes == []
  if subcommand == "create":
    assert not world.has("qr_exists") and not world.state_home.exists()
  else:
    assert world.has("qr_exists") and world.has("node_exists")
    assert world.recorded()["create_time"] == _CREATED


def test_create_stops_when_it_cannot_tell_whether_the_queued_resource_exists(
    world,
):
  world.set("denied")
  result = world.run("create", "sice-tpu")
  assert result.returncode == 1
  assert "PERMISSION_DENIED" in result.stderr
  assert "cannot read the queued resource sice-tpu-qr" in result.stderr
  assert world.calls("queued-resources", "create") == []
  assert not world.record().exists()


# `delete` deletes what it names, and says so only when it is true.


def test_delete_removes_the_queued_resource_and_the_node_it_provisioned(world):
  world.create()
  world.set("node_exists")
  world.set("node_qr", _QR_PREFIX + "sice-tpu-qr\n")
  result = world.run("delete", "sice-tpu")
  assert result.returncode == 0, result.stderr
  assert not world.has("qr_exists") and not world.has("node_exists")
  assert "sice-tpu-qr and sice-tpu are gone" in result.stdout
  delete = world.calls("queued-resources", "delete")
  assert len(delete) == 1 and "sice-tpu-qr --force --quiet" in delete[0]
  # The record went with the queued resource.
  assert not world.record().exists()


@pytest.mark.parametrize("recorded", [None, "2026-11-30T07:00:00Z"])
def test_delete_leaves_a_queued_resource_it_did_not_create(world, recorded):
  # A teammate's sice-tpu-qr and the node it provisioned. The record, if
  # any, is of an earlier sice-tpu-qr of this machine, deleted since.
  if recorded:
    world.create(STUB_CREATE_TIME=recorded)
  world.teammates()
  world.set("node_exists")
  world.set("node_qr", _QR_PREFIX + "sice-tpu-qr\n")
  result = world.run("delete", "sice-tpu")
  assert result.returncode == 1
  assert world.has("qr_exists") and world.has("node_exists")
  assert world.calls("queued-resources", "delete") == []
  assert world.calls("tpu-vm") == []
  # What it found, and the setting that deletes it if it is yours, with the
  # settings of the run.
  assert f"created {_TEAMMATES}, state ACTIVE" in result.stderr
  assert "may be someone else's" in result.stderr
  confirmed = {
      "CONFIRM_CREATE_TIME": _TEAMMATES,
      **_RESOURCE_DEFAULTS,
      "GCLOUD": str(world.gcloud),
  }
  assert _printed_commands(result.stderr) == [(confirmed, "delete sice-tpu")]
  assert "gone" not in result.stdout
  assert world.record().exists() == bool(recorded)


def test_delete_removes_a_queued_resource_its_owner_confirms(world):
  # Made by a tpu_vm.sh that kept no records (or on another machine).
  world.teammates(state="WAITING_FOR_RESOURCES")
  world.set("node_exists")
  world.set("node_qr", _QR_PREFIX + "sice-tpu-qr\n")
  result = world.run("delete", "sice-tpu", CONFIRM_CREATE_TIME=_TEAMMATES)
  assert result.returncode == 0, result.stderr
  assert not world.has("qr_exists") and not world.has("node_exists")
  assert "sice-tpu-qr and sice-tpu are gone" in result.stdout


def test_delete_refuses_a_confirmation_of_another_creation_time(world):
  world.teammates()
  result = world.run("delete", "sice-tpu", CONFIRM_CREATE_TIME=_CREATED)
  assert result.returncode == 1
  assert f"CONFIRM_CREATE_TIME={_CREATED} is not its creation time" in (
      result.stderr
  )
  assert world.has("qr_exists")
  assert world.calls("queued-resources", "delete") == []


def test_delete_removes_a_node_that_its_queued_resource_left_behind(world):
  # An interrupted delete: the queued resource that this machine created is
  # gone, the node it provisioned is not.
  world.create()
  (world.state / "qr_exists").unlink()
  world.set("node_exists")
  world.set("node_qr", _QR_PREFIX + "sice-tpu-qr\n")
  result = world.run("delete", "sice-tpu")
  assert result.returncode == 0, result.stderr
  assert not world.has("node_exists")
  assert len(world.calls("tpu-vm", "delete")) == 1
  assert not world.record().exists()


def test_delete_leaves_a_node_left_behind_by_a_queued_resource_it_did_not_create(
    world,
):
  # The node names a queued resource sice-tpu-qr that is gone, and this
  # machine never created one: a teammate's node.
  world.set("node_exists")
  world.set("node_qr", _QR_PREFIX + "sice-tpu-qr\n")
  result = world.run("delete", "sice-tpu")
  assert result.returncode == 1
  assert world.has("node_exists")
  assert world.calls("tpu-vm", "delete") == []
  assert "no record" in result.stderr and "so it is not deleted" in result.stderr
  assert "compute tpus tpu-vm delete sice-tpu --zone" in result.stderr
  assert "gone" not in result.stdout


def test_delete_removes_the_record_of_a_queued_resource_deleted_elsewhere(
    world,
):
  world.create()
  (world.state / "qr_exists").unlink()
  result = world.run("delete", "sice-tpu")
  assert result.returncode == 0, result.stderr
  assert "sice-tpu-qr and sice-tpu are gone" in result.stdout
  assert not world.record().exists()


@pytest.mark.parametrize(
    "owner",
    [
        "",  # created directly, not by a queued resource
        _QR_PREFIX + "teammate-qr\n",
        _QR_PREFIX + "sice-tpu-qr-2\n",  # ours as a prefix
        _QR_PREFIX + "other-sice-tpu-qr\n",  # ours as a suffix
    ],
)
def test_delete_leaves_a_node_that_its_queued_resource_did_not_provision(
    world, owner
):
  # The project is shared: deleting a teammate's node cannot be undone.
  world.set("node_exists")
  world.set("node_qr", owner)
  result = world.run("delete", "sice-tpu")
  assert result.returncode != 0
  assert world.has("node_exists")
  assert world.calls("tpu-vm", "delete") == []
  assert "did not provision it" in result.stderr
  assert "so it is not deleted" in result.stderr
  assert "gone" not in result.stdout


def test_delete_removes_its_queued_resource_but_not_a_node_that_is_not_its_own(
    world,
):
  # The queued resource could not provision its node because a node of that
  # name existed already: someone else's.
  world.create()
  world.set("node_exists")
  world.set("node_qr", "")
  result = world.run("delete", "sice-tpu")
  assert result.returncode != 0
  assert not world.has("qr_exists") and world.has("node_exists")
  assert world.calls("tpu-vm", "delete") == []


@pytest.mark.parametrize(
    "name", ["sice-tpu", "exp-404", "exp-notfound", "a404"]
)
def test_delete_does_not_claim_success_when_gcloud_is_denied(world, name):
  # The permission error quotes the resource's name. A name with "404" in it
  # must not make the error look like "not found".
  world.create(name)
  world.set("denied")
  world.set("node_exists")
  world.set("node_qr", _QR_PREFIX + f"{name}-qr\n")
  result = world.run("delete", name)
  assert result.returncode != 0
  assert "PERMISSION_DENIED" in result.stderr
  for claim in ("does not exist", "deleted already", "gone"):
    assert claim not in result.stdout + result.stderr, claim
  assert world.has("qr_exists") and world.has("node_exists")
  # What cannot be read is not deleted, not even tried.
  assert world.calls("queued-resources", "delete") == []
  assert world.calls("tpu-vm", "delete") == []
  assert f"cannot read the queued resource {name}-qr" in result.stderr
  assert world.record(name).exists()


def test_delete_does_not_delete_a_node_whose_owner_it_cannot_read(world):
  # This machine's queued resource is gone, a node of the name is there, and
  # reading the node is denied.
  world.create()
  (world.state / "qr_exists").unlink()
  world.set("node_exists")
  world.set("node_qr", _QR_PREFIX + "sice-tpu-qr\n")
  world.set("denied_node")
  result = world.run("delete", "sice-tpu")
  assert result.returncode != 0
  assert "PERMISSION_DENIED" in result.stderr
  assert world.has("node_exists")
  assert world.calls("tpu-vm", "delete") == []
  assert "cannot read the node" in result.stderr


def test_delete_is_not_done_when_it_cannot_tell_whether_they_are_gone(world):
  # Everything is deleted, but the check that asks gcloud whether anything is
  # left is denied: that is not "gone".
  world.set("denied_check")
  world.create()
  world.set("node_exists")
  world.set("node_qr", _QR_PREFIX + "sice-tpu-qr\n")
  result = world.run("delete", "sice-tpu")
  assert result.returncode != 0
  assert not world.has("qr_exists") and not world.has("node_exists")
  assert "PERMISSION_DENIED" in result.stderr
  assert "state could not be read" in result.stderr
  assert "are gone" not in result.stdout
  # The record stays until both are known to be gone: delete can run again.
  assert world.record().exists()


@pytest.mark.parametrize("name", ["sice-tpu", "exp-404"])
def test_delete_is_done_when_neither_resource_exists(world, name):
  result = world.run("delete", name)
  assert result.returncode == 0, result.stderr
  place = "in zone us-central2-b of project tpu-for-db"
  assert f"queued resource {name}-qr does not exist {place}" in result.stdout
  assert f"node {name} does not exist {place}" in result.stdout
  assert f"{name}-qr and {name} are gone from zone" in result.stdout
  assert world.calls("tpu-vm", "delete") == []
  assert not world.state_home.exists()  # nothing to record or remove


# The command lines printed for you to copy act on the same resources as the
# run that printed them, whatever your shell exports: they set PROJECT, ZONE,
# TYPE, RUNTIME and SPOT, always, to the values of the run, and GCLOUD and
# SSH_USER when the run's environment sets them, to whatever value, its
# default too.

# Your spot v6e in us-east1-d, made on another machine.
_V6E = {
    "ZONE": "us-east1-d",
    "TYPE": "v6e-8",
    "RUNTIME": "v2-alpha-tpuv6e",
    "SPOT": "1",
}


def _v6e_world(world):
  world.teammates()
  world.set("node_exists")
  world.set(
      "node_qr",
      "projects/tpu-for-db/locations/us-east1-d/queuedResources/sice-tpu-qr\n",
  )


def test_the_printed_confirmation_deletes_the_queued_resource_where_it_is(
    world,
):
  _v6e_world(world)
  refused = world.run("delete", "sice-tpu", **_V6E)
  assert refused.returncode == 1
  assert world.has("qr_exists")
  line = _confirmation(refused.stderr, "delete")
  assert line.startswith(
      f"CONFIRM_CREATE_TIME={_TEAMMATES} PROJECT=tpu-for-db ZONE=us-east1-d "
  )
  confirmed = {
      "CONFIRM_CREATE_TIME": _TEAMMATES,
      **_RESOURCE_DEFAULTS,
      **_V6E,
      "GCLOUD": str(world.gcloud),
  }
  assert _printed_commands(line) == [(confirmed, "delete sice-tpu")]
  # Copied as printed, it deletes the v6e, where it is.
  pasted = world.paste(line)
  assert pasted.returncode == 0, pasted.stderr
  assert not world.has("qr_exists") and not world.has("node_exists")
  assert "gone from zone us-east1-d of project tpu-for-db" in pasted.stdout
  (delete,) = world.calls("queued-resources", "delete")
  assert "--zone us-east1-d" in delete
  assert [c for c in world.calls() if "--zone us-central2-b" in c] == []


def test_the_printed_confirmation_takes_the_queued_resource_where_it_is(world):
  _v6e_world(world)
  refused = world.run("create", "sice-tpu", **_V6E)
  assert refused.returncode == 1
  line = _confirmation(refused.stderr, "create")
  confirmed = {
      "CONFIRM_CREATE_TIME": _TEAMMATES,
      **_RESOURCE_DEFAULTS,
      **_V6E,
      "GCLOUD": str(world.gcloud),
  }
  assert _printed_commands(line) == [(confirmed, "create sice-tpu")]
  # Copied as printed, it records the v6e and waits for it: no on-demand v4
  # is requested in the default zone.
  pasted = world.paste(line)
  assert pasted.returncode == 0, pasted.stderr
  assert "[tpu_vm] sice-tpu-qr: ACTIVE" in pasted.stdout
  assert world.calls("queued-resources", "create") == []
  assert [c for c in world.calls() if "--zone us-central2-b" in c] == []
  assert world.recorded(zone="us-east1-d") == {
      "project": "tpu-for-db",
      "zone": "us-east1-d",
      "queued_resource": "sice-tpu-qr",
      "create_time": _TEAMMATES,
  }


def test_the_printed_confirmation_deletes_the_queued_resource_in_its_project(
    world,
):
  # Your queued resource in the project of another grant, made on another
  # machine. The line printed to delete it carries the project, and copied as
  # printed into a shell that exports the default project, it acts only in
  # the project of the run.
  world.teammates()
  world.set("node_exists")
  world.set(
      "node_qr",
      "projects/my-grant/locations/us-central2-b/queuedResources/sice-tpu-qr\n",
  )
  refused = world.run("delete", "sice-tpu", PROJECT="my-grant")
  assert refused.returncode == 1
  line = _confirmation(refused.stderr, "delete")
  confirmed = {
      "CONFIRM_CREATE_TIME": _TEAMMATES,
      **_RESOURCE_DEFAULTS,
      "PROJECT": "my-grant",
      "GCLOUD": str(world.gcloud),
  }
  assert _printed_commands(line) == [(confirmed, "delete sice-tpu")]
  before = len(world.calls())
  pasted = world.paste(line, PROJECT="tpu-for-db")
  assert pasted.returncode == 0, pasted.stderr
  assert not world.has("qr_exists") and not world.has("node_exists")
  assert "gone from zone us-central2-b of project my-grant" in pasted.stdout
  calls = world.calls()[before:]
  assert calls
  where = "--zone us-central2-b --project my-grant"
  assert [c for c in calls if where not in c] == []


@pytest.mark.parametrize(
    "stub,env,subcommands",
    [
        # Still queued after WAIT_SECONDS: how to wait again and to remove it.
        (
            {"qr_states": "WAITING_FOR_RESOURCES\n"},
            {"WAIT_SECONDS": "0"},
            ["create", "delete"],
        ),
        # gcloud cannot read its state: how to wait again.
        ({"denied_state": ""}, {}, ["create"]),
        # It failed: how to remove it.
        ({"qr_states": "FAILED\n"}, {}, ["delete"]),
        # Its creation time cannot be read, so it is not recorded: how to
        # take it as yours.
        ({}, {"STUB_CREATE_TIME": ""}, ["create"]),
        # It is ACTIVE: what to run next.
        ({}, {}, ["setup"]),
    ],
    ids=["queued", "state_unreadable", "failed", "unrecorded", "active"],
)
def test_create_prints_commands_with_the_settings_of_its_queued_resource(
    world, stub, env, subcommands
):
  for name, text in stub.items():
    world.set(name, text)
  env = {"ZONE": "us-east1-d", "WAIT_SECONDS": "10", **env}
  result = world.run("create", "sice-tpu", **env)
  assert result.returncode == (0 if subcommands == ["setup"] else 1)
  settings = {
      **_RESOURCE_DEFAULTS,
      "ZONE": "us-east1-d",
      "GCLOUD": str(world.gcloud),
  }
  assert _printed_commands(result.stdout + result.stderr) == [
      (settings, f"{subcommand} sice-tpu") for subcommand in subcommands
  ]
  if "STUB_CREATE_TIME" in env:
    assert (
        "CONFIRM_CREATE_TIME=<its createTime> PROJECT=tpu-for-db"
        " ZONE=us-east1-d "
    ) in result.stderr


def test_run_says_how_to_fetch_and_delete_with_the_settings_of_the_vm(world):
  result = world.run("run", "sice-tpu", "postgres", "tpch", ZONE="us-east1-d")
  assert result.returncode == 0, result.stderr
  settings = {
      **_RESOURCE_DEFAULTS,
      "ZONE": "us-east1-d",
      "GCLOUD": str(world.gcloud),
  }
  assert _printed_commands(result.stdout) == [
      (settings, "fetch sice-tpu"),
      (settings, "delete sice-tpu"),
  ]


def test_printed_commands_set_the_resource_settings_when_no_setting_is_set(
    world,
):
  # Your shell exports no setting now, and may export another TPU's later, so
  # every printed line sets the five that pick the resources, to the values
  # of this run. GCLOUD is unset too, so at its default ("gcloud" on the PATH
  # is the stub), and the lines leave it and SSH_USER out.
  unset = {"GCLOUD": None}
  self_command = "".join(f"{k}={v} " for k, v in _RESOURCE_DEFAULTS.items())
  self_command += _SELF
  run = world.run("run", "sice-tpu", "postgres", "tpch", **unset)
  assert run.returncode == 0, run.stderr
  assert (
      f"When its log says it has ended: {self_command} fetch sice-tpu,"
      f" then {self_command} delete sice-tpu\n"
  ) in run.stdout
  world.set("qr_states", "WAITING_FOR_RESOURCES\n")
  queued = world.run("create", "sice-tpu", **unset)
  assert queued.returncode == 1
  assert (
      f"It stays queued until it is provisioned or deleted: {self_command}"
      f" create sice-tpu waits for it again, {self_command} delete sice-tpu"
      " removes it\n"
  ) in queued.stderr
  world.teammates()
  refused = world.run("delete", "sice-tpu", **unset)
  assert refused.returncode == 1
  assert (
      f"\n    CONFIRM_CREATE_TIME={_TEAMMATES} {self_command} delete sice-tpu\n"
  ) in refused.stderr
  assert world.calls()  # the gcloud on the PATH that ran was the stub
  for result in (run, queued, refused):
    printed = _printed_commands(result.stdout + result.stderr)
    assert printed
    for settings, _ in printed:
      settings.pop("CONFIRM_CREATE_TIME", None)
      assert settings == _RESOURCE_DEFAULTS, settings


# Every setting at its default, as a run's command line sets them back: to
# the default, or to nothing, which means the default too.
_DEFAULTS = {**_RESOURCE_DEFAULTS, "GCLOUD": "gcloud", "SSH_USER": ""}


@pytest.mark.parametrize("subcommand", ["create", "delete"])
@pytest.mark.parametrize("given", ["nothing", "defaults", "empty"])
def test_printed_commands_act_on_the_v4_in_a_shell_that_exports_the_v6e(
    world, given, subcommand
):
  # A run requests an on-demand v4 in us-central2-b, which stays queued. It
  # sets no setting (nothing), or, in a shell that exports the v6e's
  # settings, sets every setting back on its command line, to its default
  # (defaults) or to nothing, which means the default (empty). The lines it
  # prints are copied into a shell that exports the v6e's settings, as when
  # the v4 is full and a v6e is used instead. Without the settings,
  # they would request a v6e in us-east1-d, or delete what this machine
  # recorded there, or report it gone from there, while the v4 stays queued.
  env = {
      "nothing": {"GCLOUD": None},
      "defaults": _DEFAULTS,
      "empty": dict.fromkeys(_DEFAULTS, ""),
  }[given]
  world.set("qr_states", "WAITING_FOR_RESOURCES\n")
  queued = world.run("create", "sice-tpu", **env)
  assert queued.returncode == 1
  (create,) = world.calls("queued-resources", "create")
  assert "--accelerator-type v4-8" in create
  assert "--zone us-central2-b --project tpu-for-db" in create
  # The five that pick the resources, always, and every setting the run sets.
  settings = _RESOURCE_DEFAULTS if given == "nothing" else _DEFAULTS
  assert _printed_commands(queued.stderr) == [
      (settings, "create sice-tpu"),
      (settings, "delete sice-tpu"),
  ]
  # Copied as printed into that shell (whose GCLOUD is the stub too), the
  # line acts on the v4, where it is, and on nothing elsewhere.
  world.set("qr_states", "ACTIVE\n")
  before = len(world.calls())
  line = _printed_line(queued.stderr, f"{subcommand} sice-tpu")
  pasted = world.paste(line, **_V6E, GCLOUD=str(world.gcloud))
  assert pasted.returncode == 0, pasted.stderr
  calls = world.calls()[before:]
  assert calls
  where = "--zone us-central2-b --project tpu-for-db"
  assert [c for c in calls if where not in c] == []
  assert "us-east1-d" not in pasted.stdout + pasted.stderr
  assert world.calls("queued-resources", "create") == [create]
  if subcommand == "create":
    assert "waiting for it again" in pasted.stdout
    assert "[tpu_vm] sice-tpu-qr: ACTIVE" in pasted.stdout
  else:
    assert not world.has("qr_exists")
    assert "gone from zone us-central2-b of project tpu-for-db" in (
        pasted.stdout
    )
    assert not world.record().exists()


def test_a_gcloud_command_with_a_blank_survives_copying_the_printed_line(
    world,
):
  # GCLOUD is split at blanks: here into bash and the stub's path. The line
  # must set GCLOUD to all of it, as one word.
  gcloud = f"bash {world.gcloud}"
  world.teammates()
  refused = world.run("delete", "sice-tpu", GCLOUD=gcloud)
  assert refused.returncode == 1
  line = _confirmation(refused.stderr, "delete")
  confirmed = {
      "CONFIRM_CREATE_TIME": _TEAMMATES,
      **_RESOURCE_DEFAULTS,
      "GCLOUD": gcloud,
  }
  assert _printed_commands(line) == [(confirmed, "delete sice-tpu")]
  pasted = world.paste(line)
  assert pasted.returncode == 0, pasted.stderr
  assert not world.has("qr_exists")
  assert len(world.calls("queued-resources", "delete")) == 1


# `fetch` merges what it fetched without overwriting a file.


def _fetch_world(world, *, all_new_or_identical=False):
  """A VM with result and log files, and a checkout that has some of them.

  Args:
    world: The world.
    all_new_or_identical: Whether every file that exists in both places is the
      same in both. If not, three of them differ.
  """
  vm = world.vm / "sice" / "experiments"
  local = world.root / "experiments"
  results, logs = "results/postgres/Train_tpch_Test_tpch", "logs/postgres"
  _write(vm / results / "a_new.csv", "new\n")
  _write(vm / logs / "with space.log", "spaced\n")
  _write(vm / logs / "same.log", "same\n")
  _write(vm / logs / "linkto_same.log", "same\n")
  _write(local / logs / "same.log", "same\n")
  _write(local / logs / "real_same.log", "same\n")
  os.symlink("real_same.log", local / logs / "linkto_same.log")
  if not all_new_or_identical:
    for name in ("b_differs.csv", "dangling.log", "dirclash.log"):
      _write(vm / (results if name.endswith("csv") else logs) / name, "VM\n")
    _write(local / results / "b_differs.csv", "LOCAL\n")
    os.symlink("/nonexistent/target", local / logs / "dangling.log")
    _write(local / logs / "dirclash.log" / "inner.txt", "inner\n")


def test_fetch_copies_the_new_files_of_results_and_logs(world):
  _fetch_world(world, all_new_or_identical=True)
  _write(world.vm / "sice" / "finetuned_models" / "w.bin", "weights\n")
  result = world.run("fetch", "sice-tpu")
  assert result.returncode == 0, result.stderr
  local = world.root / "experiments"
  new = local / "results/postgres/Train_tpch_Test_tpch/a_new.csv"
  assert new.read_text() == "new\n"
  assert (local / "logs/postgres/with space.log").read_text() == "spaced\n"
  assert "copied 2 new file(s)" in result.stdout
  assert "2 already there, identical" in result.stdout
  assert not (local / "finetuned_models").exists()  # weights stay on the VM


def test_fetch_never_overwrites_and_lists_the_files_that_differ(world):
  _fetch_world(world)
  result = world.run("fetch", "sice-tpu")
  local = world.root / "experiments"
  results = local / "results/postgres/Train_tpch_Test_tpch"
  logs = local / "logs/postgres"
  # A different file, a dangling symlink and a directory are left as they are,
  assert (results / "b_differs.csv").read_text() == "LOCAL\n"
  assert os.readlink(logs / "dangling.log") == "/nonexistent/target"
  assert (logs / "dirclash.log").is_dir()
  assert (logs / "dirclash.log" / "inner.txt").read_text() == "inner\n"
  # listed, and the command fails so that `fetch && delete` stops,
  assert result.returncode == 1
  listed = {
      line.strip()
      for line in result.stderr.splitlines()
      if line.startswith("  experiments/")
  }
  assert listed == {
      "experiments/results/postgres/Train_tpch_Test_tpch/b_differs.csv",
      "experiments/logs/postgres/dangling.log",
      "experiments/logs/postgres/dirclash.log",
  }
  # while the files that do not clash were copied.
  assert (results / "a_new.csv").read_text() == "new\n"
  assert (logs / "with space.log").read_text() == "spaced\n"


def test_fetch_skips_identical_files_and_symlinks_to_identical_content(world):
  _fetch_world(world, all_new_or_identical=True)
  logs = world.root / "experiments" / "logs" / "postgres"
  before = {p.name: p.stat().st_mtime_ns for p in logs.iterdir()}
  result = world.run("fetch", "sice-tpu")
  assert result.returncode == 0, result.stderr
  assert "different content" not in result.stderr
  assert (logs / "same.log").read_text() == "same\n"
  assert os.path.islink(logs / "linkto_same.log")  # still the link
  assert os.readlink(logs / "linkto_same.log") == "real_same.log"
  assert (logs / "real_same.log").read_text() == "same\n"
  after = {p.name: p.stat().st_mtime_ns for p in logs.iterdir()}
  assert {k: after[k] for k in before} == before


def test_fetch_says_so_when_the_vm_has_nothing_to_fetch(world):
  result = world.run("fetch", "sice-tpu")
  assert result.returncode != 0
  assert "nothing to fetch" in result.stderr
  assert "setup first" in result.stderr


# `setup` sends the archive and the plan directories the run needs.


@pytest.fixture
def setup_world(world, tmp_path):
  """A git checkout whose queryPlans has symlinked datasets, as locally."""
  _write(world.root / "requirements.txt", "numpy\n")
  _write(world.root / "requirements-tpu.txt", "jax\n")
  _write(world.root / ".gitignore", "queryPlans/*\n!queryPlans/README.md\n")
  _write(world.root / "queryPlans" / "README.md", "plans\n")
  run_main = world.root / "experiments" / "experiment_scripts" / "run_main.sh"
  _write(
      run_main,
      '#!/usr/bin/env bash\n'
      'echo "run_main args=[$*] BACKEND=${BACKEND-} SEEDS=[${SEEDS-}]'
      ' python=$(command -v python)"\n'
      'echo "to stderr" >&2\n'
      'exit "${RUN_MAIN_EXIT:-0}"\n',
  )
  elsewhere = tmp_path / "elsewhere"
  tpch, imdb = elsewhere / "tpch", elsewhere / "imdb"
  _write(tpch / "postgres" / "long_raw_postgres_tpch.csv", "tpch\n")
  _write(tpch / "col_min_max.csv", "dataset level\n")
  _write(imdb / "postgres" / "long_raw_postgres_imdb.csv", "imdb\n")
  _write(elsewhere / "real_target.csv", "real\n")
  os.symlink("../../real_target.csv", tpch / "postgres" / "link_inside.csv")
  os.symlink(tpch, world.root / "queryPlans" / "tpch")
  os.symlink(imdb, world.root / "queryPlans" / "imdb")
  world.commit()
  return world


def test_setup_sends_the_archive_and_only_the_plans_the_run_needs(setup_world):
  world = setup_world
  result = world.run("setup", "sice-tpu", "postgres", "tpch")
  assert result.returncode == 0, result.stderr
  # One copy of three files, then one command that runs the script.
  assert sorted(os.listdir(world.vm)) == [
      "plans_tpch_postgres.tar.gz",
      "sice_src.tar.gz",
      "tpu_vm_setup.sh",
  ]
  ssh = [c for c in world.calls("tpu-vm", "ssh") if "tpu_vm_setup.sh" in c]
  assert len(ssh) == 1
  assert ssh[0].endswith(
      "--command bash tpu_vm_setup.sh"
      " sice_src.tar.gz plans_tpch_postgres.tar.gz"
  )
  # `git archive HEAD`: the committed files under sice/, not the symlinks.
  with tarfile.open(world.vm / "sice_src.tar.gz") as archive:
    names = set(archive.getnames())
  assert "sice/requirements-tpu.txt" in names
  assert "sice/experiments/experiment_scripts/tpu_vm.sh" in names
  assert "sice/queryPlans/README.md" in names
  assert not [n for n in names if "queryPlans/tpch" in n or "/imdb" in n]
  # The plan directory of the run, as regular files: the link inside it was
  # followed, and the dataset's own file next to it and the other dataset
  # were left behind.
  with tarfile.open(world.vm / "plans_tpch_postgres.tar.gz") as plans:
    members = {m.name: m for m in plans.getmembers() if not m.isdir()}
    assert sorted(members) == [
        "queryPlans/tpch/postgres/link_inside.csv",
        "queryPlans/tpch/postgres/long_raw_postgres_tpch.csv",
    ]
    assert all(m.isreg() for m in members.values())
    link = plans.extractfile("queryPlans/tpch/postgres/link_inside.csv")
    assert link.read() == b"real\n"


def test_setup_sends_the_plans_of_every_dataset_of_the_run(setup_world):
  world = setup_world
  result = world.run("setup", "sice-tpu", "postgres", "tpch syn job")
  assert result.returncode == 0, result.stderr
  assert sorted(os.listdir(world.vm)) == [
      "plans_imdb_postgres.tar.gz",
      "plans_tpch_postgres.tar.gz",
      "sice_src.tar.gz",
      "tpu_vm_setup.sh",
  ]


def test_setup_stops_before_sending_anything_when_a_named_plan_is_missing(
    setup_world,
):
  world = setup_world
  result = world.run("setup", "sice-tpu", "postgres", "tpch tpcds")
  assert result.returncode != 0
  assert "queryPlans/tpcds/postgres" in result.stderr
  assert world.calls() == [] and os.listdir(world.vm) == []


def test_setup_without_workloads_skips_the_datasets_that_are_not_here(
    setup_world,
):
  world = setup_world
  result = world.run("setup", "sice-tpu", "postgres")
  assert result.returncode == 0, result.stderr
  assert "skipping the plans that are not here" in result.stderr
  assert "queryPlans/tpcds/postgres queryPlans/stats/postgres" in result.stderr
  assert sorted(os.listdir(world.vm)) == [
      "plans_imdb_postgres.tar.gz",
      "plans_tpch_postgres.tar.gz",
      "sice_src.tar.gz",
      "tpu_vm_setup.sh",
  ]


def test_setup_says_what_to_run_next_with_the_settings_of_the_vm(setup_world):
  world = setup_world
  result = world.run(
      "setup", "sice-tpu", "postgres", "tpch", ZONE="us-east1-d", SSH_USER="me"
  )
  assert result.returncode == 0, result.stderr
  settings = {
      **_RESOURCE_DEFAULTS,
      "ZONE": "us-east1-d",
      "GCLOUD": str(world.gcloud),
      "SSH_USER": "me",
  }
  assert _printed_commands(result.stdout) == [(settings, "run sice-tpu")]
  assert f"{_SELF} run sice-tpu postgres tpch\n" in result.stdout


# The two scripts that `setup` and `run` send to the VM, run here as they
# are, with the VM's home in a temporary directory. Their PATH is one
# directory: stubs for sudo, curl, g++, sleep and tmux (the stub curl installs
# the stub uv, which creates the stub venv python), and links to the few system
# tools the scripts use. Nothing else is on it, and the environment is bare, so
# a uv, apt-get, curl or pip on the host's PATH cannot be reached and nothing
# here downloads or installs anything, whatever the host has.

# The system tools that the scripts and the stubs use.
_SYSTEM_TOOLS = (
    *("bash", "sh", "env", "cat", "chmod", "cp", "date", "gzip", "mkdir"),
    *("rm", "sed", "tar", "tee", "touch"),
)
# What would install or download, which must not be on the PATH.
_UNREACHABLE = (
    *("uv", "apt-get", "apt", "pip", "pip3", "python", "python3", "wget"),
)
_REMOTE_STUBS = {
    "sudo": '#!/bin/sh\necho "sudo $*" >>"$STUB_STATE/sudo.log"\n',
    "g++": '#!/bin/sh\necho "g++ (stub) 13"\n',
    "sleep": "#!/bin/sh\n",
    "curl": (
        '#!/bin/sh\necho "curl $*" >>"$STUB_STATE/curl.log"\n'
        "echo 'mkdir -p \"$HOME/.local/bin\" && cp \"$STUB_UV\""
        " \"$HOME/.local/bin/uv\" && chmod +x \"$HOME/.local/bin/uv\"'\n"
    ),
    "tmux": (
        '#!/bin/sh\necho "tmux $*" >>"$STUB_STATE/tmux.log"\n'
        "case $1 in\n"
        '  has-session) [ "$3" = "=sice" ] && [ -e "$STUB_STATE/session" ] ;;\n'
        "  new-session)\n"
        '    touch "$STUB_STATE/session"; sh -c "$5" || true\n'
        '    rm -f "$STUB_STATE/session" ;;\n'
        "esac\n"
    ),
}
_UV_STUB = r"""#!/usr/bin/env bash
echo "uv $*" >>"$STUB_STATE/uv.log"
case ${1:-} in
  --version) echo "uv 0.0.0 (stub)" ;;
  venv)
    venv=${*: -1}
    mkdir -p "$venv/bin"
    cp "$STUB_PYTHON" "$venv/bin/python"
    chmod +x "$venv/bin/python"
    ;;
esac
"""
_PYTHON_STUB = r"""#!/usr/bin/env bash
echo "python $*" >>"$STUB_STATE/python.log"
case ${1:-} in
  --version) echo "Python 3.12.0 (stub)" ;;
  -m)
    if [[ -e $STUB_STATE/pip_fails ]]; then
      echo "ERROR: Failed building wheel for google-tunix" >&2
      exit 1
    fi
    ;;
  -)
    cat >"$STUB_STATE/check.py"
    if [[ -e $STUB_STATE/jax_without_tpu ]]; then
      echo "AssertionError: JAX does not see a TPU" >&2
      exit 1
    fi
    ;;
esac
"""


class _Vm:
  """Runs the files that `setup` and `run` sent to a `_World`'s VM home."""

  def __init__(self, world, tmp_path):
    self.world = world
    bin_dir = tmp_path / "vm_bin"
    bin_dir.mkdir()
    for name, text in _REMOTE_STUBS.items():
      (bin_dir / name).write_text(text)
      (bin_dir / name).chmod(0o755)
    for name in _SYSTEM_TOOLS:
      tool = shutil.which(name)
      assert tool, f"the scripts need {name}"
      os.symlink(tool, bin_dir / name)
    (tmp_path / "uv_stub").write_text(_UV_STUB)
    (tmp_path / "python_stub").write_text(_PYTHON_STUB)
    self.path = str(bin_dir)
    self.bash = str(bin_dir / "bash")
    self.uv = tmp_path / "uv_stub"
    self.python = tmp_path / "python_stub"
    # The scripts find the stubs, not a real sudo, curl or the like,
    for name in _REMOTE_STUBS:
      assert shutil.which(name, path=self.path) == str(bin_dir / name), name
    # and nothing that installs or downloads is on the PATH at all.
    for name in _UNREACHABLE:
      assert shutil.which(name, path=self.path) is None, name

  def run(self, *command: str, **env: str) -> subprocess.CompletedProcess[str]:
    # A bare environment: nothing of the host's (BASH_ENV, exported shell
    # functions, PIP_* or UV_* settings) changes what the scripts do.
    environ = {
        "HOME": str(self.world.vm),
        "PATH": self.path,
        "STUB_STATE": str(self.world.state),
        "STUB_UV": str(self.uv),
        "STUB_PYTHON": str(self.python),
        **env,
    }
    return subprocess.run(
        [self.bash, *command],
        cwd=self.world.vm,
        env=environ,
        capture_output=True,
        text=True,
        check=False,
        timeout=_TIMEOUT,
    )

  def setup(self, **env: str) -> subprocess.CompletedProcess[str]:
    """`tpu_vm.sh setup` for postgres/tpch, then its script on the VM."""
    sent = self.world.run("setup", "sice-tpu", "postgres", "tpch")
    assert sent.returncode == 0, sent.stderr
    return self.run(
        "tpu_vm_setup.sh",
        "sice_src.tar.gz",
        "plans_tpch_postgres.tar.gz",
        **env,
    )

  def log(self, name: str) -> str:
    path = self.world.state / name
    return path.read_text() if path.exists() else ""


@pytest.fixture
def vm(setup_world, tmp_path):
  return _Vm(setup_world, tmp_path)


def test_the_setup_script_unpacks_and_installs_the_environment(vm):
  home = vm.world.vm
  result = vm.setup()
  assert result.returncode == 0, result.stderr
  assert "== Setup done" in result.stdout
  # The repository and the plan directory are where run_main.sh looks.
  run_main = home / "sice/experiments/experiment_scripts/run_main.sh"
  assert run_main.exists()
  plans = home / "sice/queryPlans/tpch/postgres"
  assert (plans / "long_raw_postgres_tpch.csv").read_text() == "tpch\n"
  assert not (plans / "link_inside.csv").is_symlink()
  assert not (home / "sice/queryPlans/imdb").exists()
  assert [p.name for p in home.glob("*.tar.gz")] == []  # unpacked, removed
  # System packages, uv and its Python 3.12 environment.
  assert (
      "apt-get -o DPkg::Lock::Timeout=120 -qq install -y"
      " build-essential git curl tmux"
  ) in vm.log("sudo.log")
  assert "astral.sh/uv/install.sh" in vm.log("curl.log")
  assert (
      f"venv --seed --python 3.12 --python-preference only-managed {home}"
      "/sice-venv"
  ) in vm.log("uv.log")
  # CPU PyTorch and both requirements files, in one pip call.
  pip = [l for l in vm.log("python.log").splitlines() if " -m pip " in l]
  assert pip == [
      "python -m pip install --extra-index-url https://download.pytorch.org"
      "/whl/cpu -r requirements.txt -r requirements-tpu.txt"
  ]
  # The check of the installation asks JAX for the TPU.
  assert "jax.devices()" in vm.log("check.py")


def test_the_setup_script_is_safe_to_run_again(vm):
  home = vm.world.vm
  assert vm.setup().returncode == 0
  _write(home / "sice/experiments/results/keep/f.csv", "precious\n")
  assert vm.setup().returncode == 0
  kept = home / "sice/experiments/results/keep/f.csv"
  assert kept.read_text() == "precious\n"
  assert vm.log("curl.log").count("astral.sh") == 1  # uv stays installed
  assert vm.log("uv.log").count(" venv ") == 1  # and so does the environment


def test_the_setup_script_says_what_to_check_when_pip_fails(vm):
  vm.world.set("pip_fails")
  result = vm.setup()
  assert result.returncode == 1
  assert "Failed building wheel for google-tunix" in result.stderr
  assert (
      "ERROR: pip could not install requirements.txt and"
      " requirements-tpu.txt"
  ) in result.stderr
  assert "g++" in result.stderr and "Python 3.12 headers" in result.stderr
  assert "== Checking the installation" not in result.stdout


def test_the_setup_script_fails_when_jax_does_not_see_a_tpu(vm):
  vm.world.set("jax_without_tpu")
  result = vm.setup()
  assert result.returncode != 0
  assert "JAX does not see a TPU" in result.stderr
  assert "== Setup done" not in result.stdout


def _run_on_the_vm(vm, *args, forwarded=None, on_the_vm=None):
  """`tpu_vm.sh run`, then the script it sent to the VM.

  Args:
    vm: The `_Vm`.
    *args: `run`'s arguments after the name.
    forwarded: Settings of `run_main.sh` that `run` forwards, set when
      `tpu_vm.sh run` runs.
    on_the_vm: The environment of the VM's side, where the script runs.

  Returns:
    The result of running the script on the VM.
  """
  sent = vm.world.run("run", "sice-tpu", *args, **(forwarded or {}))
  assert sent.returncode == 0, sent.stderr
  return vm.run("tpu_vm_run.sh", **(on_the_vm or {}))


def test_the_run_script_runs_run_main_in_tmux_and_logs_how_it_ended(vm):
  home = vm.world.vm
  assert vm.setup().returncode == 0
  result = _run_on_the_vm(vm, "postgres", "tpch", forwarded={"SEEDS": "43 44"})
  assert result.returncode == 0, result.stderr
  assert "Started in tmux session sice" in result.stdout
  (log,) = (home / "sice/experiments/logs").glob("tpu_vm_run_*.log")
  lines = log.read_text().splitlines()
  assert "start:" in lines[0] and "SEEDS=43 44" in lines[0]
  python = f"{home}/sice-venv/bin/python"
  assert (
      "run_main args=[postgres tpch] BACKEND=tpu SEEDS=[43 44]"
      f" python={python}"
  ) in lines
  assert "to stderr" in lines  # stderr is in the log too
  assert lines[-1].endswith("run_main.sh exited with status 0")
  assert list(home.glob("sice_job_*.sh")) == []  # the job's own copy is gone
  tmux = vm.log("tmux.log")
  assert "new-session -d -s sice" in tmux


def test_the_run_script_logs_a_failed_run_with_its_status(vm):
  home = vm.world.vm
  assert vm.setup().returncode == 0
  result = _run_on_the_vm(
      vm, "postgres", "tpch", on_the_vm={"RUN_MAIN_EXIT": "3"}
  )
  assert result.returncode == 0, result.stderr
  (log,) = (home / "sice/experiments/logs").glob("tpu_vm_run_*.log")
  assert log.read_text().splitlines()[-1].endswith("exited with status 3")


def test_the_run_script_refuses_a_second_run_and_a_vm_without_plans(vm):
  home = vm.world.vm
  assert vm.setup().returncode == 0
  # A run is going: tmux knows the session.
  vm.world.set("session")
  result = _run_on_the_vm(vm, "postgres", "tpch")
  assert result.returncode == 1
  assert "already in progress" in result.stderr
  assert not (home / "sice/experiments/logs").exists()
  # Plans of another system were never copied.
  (vm.world.state / "session").unlink()
  result = _run_on_the_vm(vm, "duckdb", "tpch")
  assert result.returncode == 1
  assert "None of the query plan directories" in result.stderr


def test_the_run_script_wants_a_set_up_vm(vm):
  result = _run_on_the_vm(vm, "postgres", "tpch")
  assert result.returncode == 1
  assert "not set up" in result.stderr


# The README section.


def _readme_section(heading: str = "## Training on TPU") -> str:
  """The README's section under `heading`, up to the next one of its level."""
  with open(os.path.join(_ROOT, "README.md"), encoding="utf-8") as f:
    readme = f.read()
  assert heading in readme
  level = heading.split(" ")[0]
  return readme.split(heading)[1].split(f"\n{level} ")[0]


def test_readme_documents_every_subcommand_and_the_backend_option():
  section = _readme_section()
  for subcommand in ("create", "setup", "run", "fetch", "delete"):
    assert f"tpu_vm.sh {subcommand} " in section, subcommand
  assert "BACKEND=tpu" in section
  assert "single host" in section


def test_readme_examples_name_a_vm_of_your_own():
  # A default name that everyone copies would make teammates' create and
  # delete meet the same resources in the shared project.
  section = _readme_section()
  assert "sice-tpu" not in section
  for subcommand in ("create", "setup", "run", "fetch", "delete"):
    assert re.search(rf"tpu_vm\.sh {subcommand} +sice-<you>", section)


def test_readme_self_set_up_vm_installs_into_an_active_environment():
  setup = _readme_section("### On a TPU VM you set up yourself")
  commands = re.search(r"```bash\n(.*?)```", setup, re.DOTALL).group(1)
  lines = commands.splitlines()
  # A uv environment has no pip unless seeded, and pip must be its pip.
  (venv,) = [i for i, line in enumerate(lines) if line.startswith("uv venv")]
  assert "--seed" in lines[venv] and "--python 3.12" in lines[venv]
  (activate,) = [i for i, line in enumerate(lines) if "/bin/activate" in line]
  (pip,) = [i for i, line in enumerate(lines) if line.startswith("pip install")]
  assert venv < activate < pip
  assert "queryPlans" in setup  # downloaded before the run


def test_readme_self_set_up_vm_updates_the_package_lists_and_finds_uv():
  setup = _readme_section("### On a TPU VM you set up yourself")
  commands = re.search(r"```bash\n(.*?)```", setup, re.DOTALL).group(1)
  lines = commands.splitlines()
  # A new VM's package lists may be out of date.
  (update,) = [i for i, line in enumerate(lines) if "apt-get update" in line]
  (install,) = [i for i, line in enumerate(lines) if "apt-get install" in line]
  assert update < install
  # uv's installer puts uv into ~/.local/bin, which the shell it ran in may
  # not have on its PATH: the next line adds it, as setup does.
  (uv,) = [i for i, line in enumerate(lines) if "astral.sh/uv/" in line]
  assert lines[uv + 1] == 'export PATH="$HOME/.local/bin:$PATH"'
  (venv,) = [i for i, line in enumerate(lines) if line.startswith("uv venv")]
  assert install < uv < venv
