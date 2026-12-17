# SPDX-License-Identifier: Apache-2.0

"""SkyPilot fixes not yet in the pinned release, applied inside its API server.

Provisioning runs in the API server and its executor workers, not gbserver, so
the fixes ship as a server plugin: ``ensure_plugin_config`` registers
``SkyPatchesPlugin``, which SkyPilot installs in every server process.

Most fixes change a few lines deep in a long function, so ``_rewrite``
recompiles it from source with exact-once text edits; an upgrade that moves the
code fails at server start instead of silently dropping a fix. Drop each fix
once the pin includes it.

Contains excerpts of, and changes to, SkyPilot
(https://github.com/skypilot-org/skypilot), Copyright the SkyPilot authors,
licensed under the Apache License, Version 2.0.
"""

import functools
import importlib.metadata
import inspect
import logging
import os
import re
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import sky
import yaml
from sky import exceptions, skypilot_config
from sky.backends import cloud_vm_ray_backend, task_codegen, wheel_utils
from sky.clouds import aws
from sky.data import mounting_utils
from sky.provision.slurm import instance as slurm_instance
from sky.server import common as server_common
from sky.server import plugins as sky_plugins
from sky.server.requests import process
from sky.utils import annotations, schemas

logger = logging.getLogger(__name__)

PINNED_SKYPILOT_VERSION = "0.14.2"
_PLUGIN_CLASS = f"{__name__}.SkyPatchesPlugin"
_PLUGIN_NAME = "granite.build sky_patches"
#: The variable naming the plugins config a starting API server reads. Public for
#: ``gbserver.utils.sky_plugin_env``, which scripts calling the ``sky`` CLI use.
PLUGINS_CONFIG_ENV = "SKYPILOT_SERVER_PLUGINS_CONFIG"

# ssh exits 255 when the connection, not the remote command, fails. Over a
# ProxyCommand without ControlMaster this happens intermittently on fresh
# launches. Only operations that are safe to repeat are retried.
_SSH_255_RETRIES = 3
_SSH_255_BACKOFF_S = 5

# Requests a guaranteed API-server worker serves before it is replaced; a
# reused worker keeps its peak RSS, so long-lived workers grow without bound.
_WORKER_MAX_TASKS_ENV = "SKYPILOT_API_SERVER_WORKER_MAX_TASKS"
_DEFAULT_WORKER_MAX_TASKS = 100

# Per-cluster setting (slurm.cluster_configs.<cluster>.uv_cache_dir): an absolute
# path on the Slurm cluster's shared filesystem for uv's cache, or false for
# SkyPilot's node-local cache. Unset, it defaults to <workdir>/.sky_uv when the
# cluster has a workdir. See uv_cache_dir_for and uv_env_setup.
_UV_CACHE_DIR_KEY = "uv_cache_dir"
_UV_CACHE_DIR_DEFAULT_NAME = ".sky_uv"
# An absolute path other than `/`, with no `..` segment. Under `/` the account
# cannot create its folders, and with `..` the folders land outside the path the
# config names.
_UV_CACHE_DIR_PATTERN = r"^/(?!/*$)(?!(?:.*/)?\.\.(?:/|$))"

# An image without rsync or apt-get can use a host rsync that an admin mounts
# here through slurm.container_mounts (`/opt/sky-host-tools/rsync: /usr/bin/rsync`).
_HOST_RSYNC = "/opt/sky-host-tools/rsync"


def _rewrite(owner: Any, name: str, *edits: tuple[str, str]) -> None:
    """Replace ``owner.name`` (a function or method) with an edited copy.

    The copy is compiled from the original's source, decorators included, and
    run in the original's module globals, so it behaves like upstream code
    with the edits applied. Each ``(old, new)`` edit must match exactly once.
    """
    current = vars(owner)[name]
    func = inspect.unwrap(current)
    lines, lineno = inspect.getsourcelines(func)
    src = "".join(lines)
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(
                f"sky_patches: {old!r} matched {src.count(old)} times in "
                f"{func.__module__}.{func.__qualname__}, expected 1; SkyPilot "
                "changed, so update or drop this fix."
            )
        src = src.replace(old, new)
    # `if True:` lets indented method source compile as is; the padding keeps
    # upstream line numbers in tracebacks.
    header = "if True:\n" if src[0].isspace() else "\n"
    code = compile(
        "\n" * (lineno - 2) + header + src, func.__code__.co_filename, "exec"
    )
    namespace: dict[str, Any] = {}
    exec(code, func.__globals__, namespace)  # pylint: disable=exec-used
    patched = namespace[name]
    setattr(owner, name, patched)
    # `from x import f` copies the reference (sky.provision.slurm re-exports
    # instance's functions), so rebind every sky module that holds it.
    for mod in list(sys.modules.values()):
        if (
            getattr(mod, "__name__", "").startswith("sky.")
            and vars(mod).get(name) is current
        ):
            setattr(mod, name, patched)


def retry_on_ssh_255(
    run: Callable[[], Any],
    description: str,
    returncode_of: Optional[Callable[[Any], int]] = None,
    can_retry: Optional[Callable[[], bool]] = None,
) -> Any:
    """Run ``run``, retrying while it fails with ssh's exit code 255.

    Called from the rewritten backend methods. A failure is a CommandError
    with returncode 255, or a result whose ``returncode_of`` is 255.
    ``can_retry`` is asked before each retry and vetoes unsafe repeats.
    """
    for attempt in range(_SSH_255_RETRIES + 1):
        last = attempt == _SSH_255_RETRIES
        try:
            result = run()
        except exceptions.CommandError as e:
            if e.returncode != 255 or last or (can_retry and not can_retry()):
                raise
        else:
            rc = returncode_of(result) if returncode_of else None
            if rc != 255 or last or (can_retry and not can_retry()):
                return result
        logger.warning(
            "%s failed with ssh exit code 255; retrying (%d/%d).",
            description,
            attempt + 1,
            _SSH_255_RETRIES,
        )
        time.sleep(_SSH_255_BACKOFF_S)
    raise AssertionError("unreachable")


def _patch_slurm_provision() -> None:

    _rewrite(
        slurm_instance,
        "_create_virtual_instance",
        # Reuse a CONFIGURING allocation instead of submitting a second one.
        ("['pending', 'running'],", "['pending', 'configuring', 'running'],"),
        # Container init: drop dpkg statoverrides naming a missing group (they
        # abort every apt-get install), skip apt-get on images without it,
        # fall back to a host rsync, and create a $HOME the image lacks.
        (
            "apt-get update\napt-get install -y ca-certificates rsync curl git wget fuse\n"
            "echo 'alias sudo=\"\"' >> ~/.bashrc\n",
            "if command -v dpkg-statoverride >/dev/null 2>&1; then\n"
            "    dpkg-statoverride --list | while read -r _ group _ path; do\n"
            '        getent group "$group" >/dev/null ||\n'
            '            dpkg-statoverride --remove "$path" || true\n'
            "    done\n"
            "fi\n"
            "if command -v apt-get >/dev/null 2>&1; then\n"
            "    apt-get update\n"
            "    apt-get install -y ca-certificates rsync curl git wget fuse\n"
            "fi\n"
            f"if ! command -v rsync >/dev/null 2>&1 && [ -x {_HOST_RSYNC} ]; then\n"
            f"    mkdir -p /usr/local/bin && ln -sf {_HOST_RSYNC} /usr/local/bin/rsync\n"
            "fi\n"
            'mkdir -p "$HOME"\n'
            'echo \'alias sudo=""\' >> "$HOME/.bashrc"\n',
        ),
        # Remove a stale global-scope enroot container before every launch,
        # not only on snapshot restore, and fail the launch if that fails.
        (
            "            cluster_name_on_cloud)\n        if snapshot_manifest is None:\n",
            "            cluster_name_on_cloud)\n"
            "        remove_stale_script = (\n"
            "            'while IFS= read -r c; do if [ \"$c\" = '\n"
            "            + shlex.quote(global_enroot_name)\n"
            "            + ' ]; then enroot remove -f \"$c\" || exit 1; fi; '\n"
            "            'done < <(enroot list)')\n"
            "        remove_stale_step = (\n"
            "            f'srun --overlap --unbuffered --nodes={num_nodes} '\n"
            "            '--ntasks-per-node=1 bash -c '\n"
            "            + shlex.quote(remove_stale_script) + ' || exit 1')\n"
            "        if snapshot_manifest is None:\n",
        ),
        (
            "                f'CONTAINER_PIDS=()\\n'\n",
            "                f'{remove_stale_step}\\n'\n"
            "                f'CONTAINER_PIDS=()\\n'\n",
        ),
        (
            "                f'srun --overlap --unbuffered --nodes={num_nodes} '\n"
            "                f'--ntasks-per-node=1 bash -c '\n"
            "                f'{shlex.quote(remove_stale_container_script)}',\n",
            "                remove_stale_step,\n",
        ),
        # enroot injects the NVIDIA driver only when NVIDIA_VISIBLE_DEVICES is
        # set; images not built on a CUDA base leave it unset.
        (
            "                      f'--container-writable')",
            "                      f'--container-writable')\n"
            "        if accelerator_count > 0:\n"
            "            pyxis_args += (' --container-env='\n"
            "                           'NVIDIA_VISIBLE_DEVICES,NVIDIA_DRIVER_CAPABILITIES')",
        ),
        (
            "            f'mkdir -p {container_init_done_dir}\\n'\n",
            "            f'mkdir -p {container_init_done_dir}\\n'\n"
            "            + ('export NVIDIA_VISIBLE_DEVICES=\"${NVIDIA_VISIBLE_DEVICES:-all}\"\\n'\n"
            "               'export NVIDIA_DRIVER_CAPABILITIES='\n"
            "               '\"${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}\"\\n'\n"
            "               if accelerator_count > 0 else '') +\n",
        ),
    )
    _rewrite(
        slurm_instance,
        "query_instances",
        (
            "        'pending': status_lib.ClusterStatus.INIT,\n",
            "        'pending': status_lib.ClusterStatus.INIT,\n"
            "        'configuring': status_lib.ClusterStatus.INIT,\n",
        ),
    )
    # Node cleanup is skipped for duplicates; the stale-container removal
    # above clears their enroot containers on the next launch.
    # A leaked same-named allocation (e.g. a launch that failed before its job
    # id was recorded) made teardown assert and cancel nothing. Cancel them all
    # with a plain scancel; their EXIT traps still run.
    _rewrite(
        slurm_instance,
        "_cancel_slurm_job",
        (
            "    assert len(jobs_state) == 1, (\n"
            "        f'Multiple jobs found for cluster {cluster_name_on_cloud}: {jobs_state}'\n"
            "    )\n",
            "    if len(jobs_state) > 1:\n"
            "        if all(s.strip() in _EXITING_JOB_STATES for s in jobs_state):\n"
            "            return\n"
            "        logger.warning(f'Cancelling {len(jobs_state)} Slurm jobs named '\n"
            "                       f'{cluster_name_on_cloud}: {jobs_state}')\n"
            "        client.cancel_jobs_by_name(cluster_name_on_cloud)\n"
            "        if inside_slurm_cluster or _wait_for_job_states(\n"
            "                client, cluster_name_on_cloud, _TERMINAL_JOB_STATES,\n"
            "                _JOB_TERMINATION_TIMEOUT_SECONDS):\n"
            "            return\n"
            "        raise RuntimeError(f'Slurm jobs for {cluster_name_on_cloud} still '\n"
            "                           'running after scancel; check squeue.')\n",
        ),
    )
    _rewrite(
        slurm_instance,
        "terminate_instances",
        (
            "        if len(running_jobs) > 1:\n"
            "            raise RuntimeError(f'Multiple running jobs found for cluster '\n"
            "                               f'{cluster_name_on_cloud}: {running_jobs}')\n",
            "",
        ),
    )
    # File mounts under the configured Slurm workdir must not be
    # symlink-wrapped: the wrap's `sudo mkdir` runs on the compute node as the
    # (sudo-less) login user. The workdir is the cluster's sky_base_dir, which
    # the user can write and which is identity-mounted into the container.
    #
    # With `uv_cache_dir` set, or defaulted to <workdir>/.sky_uv, every command
    # a runner sends to a node exports uv's wheel cache and Python install
    # directory under that shared path, in folders named after the account,
    # once the node has checked that only the account can write them (see
    # uv_cache_dir_for and uv_env_setup). With `uv_cache_dir: false`, or with
    # no workdir, SkyPilot's node-local /tmp cache stays.
    schemas.register_slurm_property(
        _UV_CACHE_DIR_KEY,
        {
            "anyOf": [
                {"type": "string", "pattern": _UV_CACHE_DIR_PATTERN},
                {"const": False},
            ]
        },
    )
    setattr(slurm_instance, "gb_uv_cache_dir_for", uv_cache_dir_for)
    setattr(slurm_instance, "gb_uv_env_setup", uv_env_setup)
    _rewrite(
        slurm_instance,
        "get_command_runners",
        (
            "    return runners\n",
            "    gb_cluster = slurm_utils.get_slurm_cluster_from_config(provider_config)\n"
            "    workdir = skypilot_config.get_effective_region_config(\n"
            "        cloud='slurm',\n"
            "        region=gb_cluster,\n"
            "        keys=('workdir',),\n"
            "        default_value=None)\n"
            "    uv_cache_dir = skypilot_config.get_effective_region_config(\n"
            "        cloud='slurm',\n"
            "        region=gb_cluster,\n"
            f"        keys=('{_UV_CACHE_DIR_KEY}',),\n"
            "        default_value=None)\n"
            "    uv_cache_dir = gb_uv_cache_dir_for(\n"
            "        uv_cache_dir, sky_base_dir if workdir is not None else None)\n"
            "    for runner in runners:\n"
            "        runner.gb_unwrapped_mount_prefixes = (\n"
            "            [sky_base_dir] if workdir is not None else [])\n"
            "        if uv_cache_dir:\n"
            "            runner._ENV_SETUP = gb_uv_env_setup(\n"
            "                uv_cache_dir, slurm_user or login_node_ssh_user,\n"
            "                runner._ENV_SETUP)\n"
            "    return runners\n",
        ),
    )


def uv_cache_dir_for(
    uv_cache_dir: Optional[Any], workdir: Optional[str]
) -> Optional[str]:
    """The ``uv_cache_dir`` a Slurm cluster's runners use, if any.

    An explicit ``uv_cache_dir`` wins. ``false`` turns the shared cache off.
    Unset, it defaults to ``<workdir>/.sky_uv`` when the cluster has a
    ``workdir``: the workdir is on the shared filesystem and mounted into step
    containers. A default that the ``uv_cache_dir`` rules reject (see
    ``_UV_CACHE_DIR_PATTERN``) is skipped with a debug log, and the cluster
    keeps SkyPilot's node-local cache.

    Args:
        uv_cache_dir: The ``uv_cache_dir`` setting: a path, ``False``, or None
            when unset.
        workdir: The cluster's resolved ``workdir`` (SkyPilot's
            ``sky_base_dir``, with ``$VAR``s expanded on the login node), or
            None when the cluster has no ``workdir``.

    Returns:
        The path for :func:`uv_env_setup`, or None for SkyPilot's node-local
        cache.
    """
    if uv_cache_dir is False:
        return None
    if uv_cache_dir:
        return uv_cache_dir
    if workdir is None:
        return None
    derived = f"{workdir.rstrip('/')}/{_UV_CACHE_DIR_DEFAULT_NAME}"
    if not re.match(_UV_CACHE_DIR_PATTERN, derived):
        logger.debug(
            "Slurm workdir %r gives the uv_cache_dir %r, which is not an absolute "
            "path without a '..' segment; keeping the node-local uv cache",
            workdir,
            derived,
        )
        return None
    return derived


def uv_env_setup(uv_cache_dir: str, account: str, fallback: str) -> str:
    """The shell a Slurm runner puts before each command, for ``uv_cache_dir``.

    Replaces SkyPilot's ``SlurmCommandRunner._ENV_SETUP``
    (``export UV_CACHE_DIR=/tmp/uv_cache_$(id -u)``), which keeps uv's wheel
    cache on each node and leaves CPython under the per-cluster ``$HOME``, so
    both are downloaded again on every cluster. Here both go under the shared
    path, in folders named after ``account``: the Slurm account the cluster's
    jobs run as (SkyPilot's submit user, else the login user). The name is
    resolved here, not with ``$(id -u)`` on the node: in-container commands run
    with ``--container-remap-root``, where every account is uid 0.

    With SkyPilot's submit user, several accounts can share ``uv_cache_dir``,
    and an account that can write another account's folder can replace the
    CPython that account's runtime venv runs. So the shell first creates
    ``uv_cache_dir`` with mode 1777 when it is missing, so every account can
    add its own folders whatever the umask, and creates the two folders (mode
    700). It then checks, on the node, that each folder is a directory, not a
    symlink, owned by the uid the command runs as and not writable by group or
    others, and that ``uv_cache_dir`` itself is either closed to group and
    others or sticky (as ``/tmp`` is), so no other account can rename the
    folders. If any check fails it runs ``fallback``, and prints a warning to
    stderr the first time on each node of the cluster: a marker file under
    ``$SKY_RUNTIME_DIR/.sky``, which is per cluster and per node, records it.
    Inside a remapped container the account's own files show as uid 0, the
    uid the command runs as there, so the same check holds.

    ``UV_PYTHON_INSTALL_DIR`` keeps a value it already has, such as an image's
    ``ENV UV_PYTHON_INSTALL_DIR``, so uv still finds the Pythons baked into the
    image. ``UV_CACHE_DIR`` is always set, as SkyPilot's own export does.

    Args:
        uv_cache_dir: The path from :func:`uv_cache_dir_for`: an absolute path
            other than ``/``, with no ``..`` segment, on the Slurm cluster's
            shared filesystem.
        account: The Slurm account the cluster's jobs run as, which names the
            folders (``uv_cache_<account>``, ``uv_python_<account>``).
        fallback: The shell to run when the checks fail: SkyPilot's own
            ``_ENV_SETUP``.

    Returns:
        A shell command list that exits 0 and leaves ``UV_CACHE_DIR`` (and,
        when the checks pass, ``UV_PYTHON_INSTALL_DIR``) exported for the
        command that follows it.

    Raises:
        ValueError: If ``uv_cache_dir`` is not an absolute path, is ``/``, or
            has a ``..`` segment. The config schema rejects these first.
    """
    if not re.match(_UV_CACHE_DIR_PATTERN, uv_cache_dir):
        raise ValueError(
            f"{_UV_CACHE_DIR_KEY} {uv_cache_dir!r} must be an absolute path other "
            "than '/', with no '..' segment"
        )
    base = uv_cache_dir.rstrip("/")
    cache = shlex.quote(f"{base}/uv_cache_{account}")
    python = shlex.quote(f"{base}/uv_python_{account}")
    # Mode bits: 022 is write for group and others, 01000 the sticky bit. A
    # failed stat leaves the check failing: an empty owner, or mode "2".
    # `mkdir -m` sets the mode exactly; `mkdir -p -m` sets it on the last
    # folder only, so the parent is created on its own.
    return (
        f"gb_uv_base={shlex.quote(base)}; gb_uv_cache={cache}; "
        f"gb_uv_python={python}; gb_uv_ok=1; "
        'if [ ! -e "$gb_uv_base" ]; then mkdir -p "${gb_uv_base%/*}" 2>/dev/null; '
        'mkdir -m 1777 "$gb_uv_base" 2>/dev/null; fi; '
        'mkdir -p -m 700 "$gb_uv_cache" "$gb_uv_python" 2>/dev/null; '
        'for gb_uv_d in "$gb_uv_cache" "$gb_uv_python"; do '
        'if [ -L "$gb_uv_d" ] || [ ! -d "$gb_uv_d" ] '
        '|| [ "$(stat -c %u "$gb_uv_d" 2>/dev/null)" != "$(id -u)" ] '
        '|| [ $((0$(stat -c %a "$gb_uv_d" 2>/dev/null || echo 2) & 022)) -ne 0 ]; '
        "then gb_uv_ok=; fi; done; "
        'gb_uv_m=$(stat -c %a "$gb_uv_base" 2>/dev/null || echo 2); '
        "if [ $((0$gb_uv_m & 022)) -ne 0 ] && [ $((0$gb_uv_m & 01000)) -eq 0 ]; "
        "then gb_uv_ok=; fi; "
        'if [ -n "$gb_uv_ok" ]; then export UV_CACHE_DIR="$gb_uv_cache" '
        'UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$gb_uv_python}"; '
        'else gb_uv_w="${SKY_RUNTIME_DIR:-}/.sky/gb_uv_warned"; '
        'if [ -z "${SKY_RUNTIME_DIR:-}" ] || [ ! -e "$gb_uv_w" ]; then '
        'echo "gbserver: uv_cache_dir: $gb_uv_cache or $gb_uv_python is not '
        "a folder that only uid $(id -u) can write, or $gb_uv_base lets other "
        'accounts rename it; using the node-local uv cache" >&2; '
        '[ -n "${SKY_RUNTIME_DIR:-}" ] && touch "$gb_uv_w" 2>/dev/null; fi; '
        f"{fallback}; fi"
    )


def _patch_backend() -> None:
    cls = cloud_vm_ray_backend.CloudVmRayBackend
    setattr(cloud_vm_ray_backend, "retry_on_ssh_255", retry_on_ssh_255)
    _rewrite(
        cls,
        "_execute_file_mounts",
        (
            "        log_path = os.path.join(self.log_dir, 'file_mounts.log')\n",
            "        log_path = os.path.join(self.log_dir, 'file_mounts.log')\n"
            "        unwrapped = (getattr(runners[0], 'gb_unwrapped_mount_prefixes', [])\n"
            "                     if runners else [])\n",
        ),
        (
            "            if not dst.startswith('~/') and not dst.startswith('/tmp/'):\n",
            "            if (not dst.startswith('~/') and not dst.startswith('/tmp/') and\n"
            "                    not any(dst == p or dst.startswith(p.rstrip('/') + '/')\n"
            "                            for p in unwrapped)):\n",
        ),
        # Remote-store sync is idempotent: retry it on ssh 255.
        (
            "            # dst is only used for message printing.\n"
            "            backend_utils.parallel_data_transfer_to_nodes(\n",
            "            retry_on_ssh_255(lambda: backend_utils.parallel_data_transfer_to_nodes(\n",
        ),
        (
            "                num_threads=num_threads,\n            )\n        # (2)",
            "                num_threads=num_threads,\n            ), f'Syncing {src} to {dst}')\n"
            "        # (2)",
        ),
        # The symlink command replaces an existing link: safe to repeat.
        (
            "returncode = runner.run(symlink_command, log_path=log_path)",
            "returncode = retry_on_ssh_255(\n"
            "                    lambda: runner.run(symlink_command, log_path=log_path),\n"
            "                    'Creating file_mounts symlinks', returncode_of=lambda rc: rc)",
        ),
    )
    # The mount script unmounts an already-mounted path first: safe to repeat.
    _rewrite(
        cls,
        "_execute_storage_mounts",
        (
            "                backend_utils.parallel_data_transfer_to_nodes(\n",
            "                retry_on_ssh_255(lambda: backend_utils.parallel_data_transfer_to_nodes(\n",
        ),
        (
            "                    num_threads=num_threads,\n                )\n"
            "            except exceptions.CommandError as e:",
            "                    num_threads=num_threads,\n"
            "                ), f'Mounting {src_print} at {dst}')\n"
            "            except exceptions.CommandError as e:",
        ),
    )
    # A retried add_job can only leave an unused job id (marked FAILED_DRIVER).
    _rewrite(
        cls,
        "_add_job",
        (
            "            returncode, result_str, stderr = self.run_on_head(\n"
            "                handle,\n"
            "                code,\n"
            "                stream_logs=False,\n"
            "                require_outputs=True,\n"
            "                separate_stderr=True)\n",
            "            returncode, result_str, stderr = retry_on_ssh_255(\n"
            "                lambda: self.run_on_head(handle, code, stream_logs=False,\n"
            "                                         require_outputs=True,\n"
            "                                         separate_stderr=True),\n"
            "                'Adding a job', returncode_of=lambda r: r[0])\n",
        ),
    )
    # Queueing is not idempotent: retry only while the job is still INIT (the
    # failed attempt never reached the cluster), and never on Slurm, where the
    # submit runs in the background.
    _rewrite(
        cls,
        "_exec_code_on_head",
        (
            "            returncode, stdout, stderr = self.run_on_head(\n"
            "                handle,\n"
            "                job_submit_cmd,\n"
            "                stream_logs=False,\n"
            "                require_outputs=True,\n"
            "                run_in_background=is_slurm,\n"
            "                head_runner=head_runner)\n"
            "            # Happens when",
            "            def _job_not_queued() -> bool:\n"
            "                if is_slurm:\n"
            "                    return False\n"
            "                try:\n"
            "                    statuses = self.get_job_status(handle, [job_id],\n"
            "                                                   stream_logs=False)\n"
            "                except Exception:  # pylint: disable=broad-except\n"
            "                    return False\n"
            "                return statuses.get(job_id) == job_lib.JobStatus.INIT\n"
            "            returncode, stdout, stderr = retry_on_ssh_255(\n"
            "                lambda: self.run_on_head(handle, job_submit_cmd,\n"
            "                                         stream_logs=False,\n"
            "                                         require_outputs=True,\n"
            "                                         run_in_background=is_slurm,\n"
            "                                         head_runner=head_runner),\n"
            "                f'Submitting job {job_id}', returncode_of=lambda r: r[0],\n"
            "                can_retry=_job_not_queued)\n"
            "            # Happens when",
        ),
    )
    # Slurm binds the run step to --cpus-per-task cores; the task's CPU demand
    # (1 by default) would pin every rank of a multi-GPU task to one core. Use
    # the CPUs the allocation holds per node, falling back to the demand.
    _rewrite(
        task_codegen.SlurmCodeGen,
        "add_task",
        (
            "--cpus-per-task={task_cpu_demand} --mem=0",
            "--cpus-per-task={{_job_cpus_per_node()}} --mem=0",
        ),
        (
            "                def run_thread_func():\n",
            "                def _job_cpus_per_node():\n"
            "                    try:\n"
            "                        result = subprocess.run(\n"
            "                            ['squeue', '-h', '-j', {self._slurm_job_id!r}, '-o', '%c'],\n"
            "                            capture_output=True, text=True, timeout=30, check=False)\n"
            "                        return max({task_cpu_demand}, int(result.stdout.split()[0]))\n"
            "                    except Exception:\n"
            "                        return {task_cpu_demand}\n\n"
            "                def run_thread_func():\n",
        ),
    )


def _patch_aws_host_image() -> None:
    # `docker.host_image_id` sets the host AMI of an AWS cluster (e.g. when the
    # default GPU AMI ships a broken driver, or lacks the Fabric Manager an
    # 8-GPU NVSwitch instance needs). With a docker image it is the container's
    # host; on a bare host it is the AMI itself, unless the task names its own
    # image_id. An environment can then set it per step type whether or not
    # the step runs a container. Declared in the schema and registered through
    # register_task_overrideable_config_key, so the server's strict override
    # validation accepts it.
    _rewrite(
        schemas,
        "get_config_schema",
        (
            "        'properties': {\n            'run_options': {",
            "        'properties': {\n"
            "            'host_image_id': {'type': 'string'},\n"
            "            'run_options': {",
        ),
    )
    skypilot_config.register_task_overrideable_config_key(("docker", "host_image_id"))
    _rewrite(
        aws.AWS,
        "make_deploy_resources_variables",
        (
            "        docker_run_options = []\n"
            "        if resources.extract_docker_image() is not None:\n",
            "        docker_run_options = []\n"
            "        host_image_id = skypilot_config.get_nested(\n"
            "            ('docker', 'host_image_id'), None,\n"
            "            override_configs=resources.cluster_config_overrides)\n"
            "        if resources.extract_docker_image() is not None:\n",
        ),
        (
            "            image_id_to_use = resources.get_cloud_image_id()\n",
            "            image_id_to_use = ({None: host_image_id} if host_image_id\n"
            "                               else resources.get_cloud_image_id())\n",
        ),
        (
            "            image_id_to_use = resources.image_id\n",
            "            image_id_to_use = (resources.image_id\n"
            "                               or ({None: host_image_id}\n"
            "                                   if host_image_id else None))\n",
        ),
    )


def _patch_misc() -> None:
    # Concurrent launches read the per-hash wheel outside the wheel lock;
    # shutil.copy rewrites it in place, so one could ship a 0-byte wheel.
    setattr(wheel_utils, "replace_file_atomically", replace_file_atomically)
    _rewrite(
        wheel_utils,
        "build_sky_wheel",
        (
            "shutil.copy(latest_wheel, temp_wheel_dir)",
            "replace_file_atomically(latest_wheel, temp_wheel_dir)",
        ),
    )

    # `wget -nc -O` keeps a 0-byte goofys from an earlier failed attempt.
    orig_s3_install = mounting_utils.get_s3_mount_install_cmd

    @functools.wraps(orig_s3_install)
    def get_s3_mount_install_cmd() -> str:
        return orig_s3_install().replace("sudo wget -nc ", "sudo wget ")

    mounting_utils.get_s3_mount_install_cmd = get_s3_mount_install_cmd

    # Recycle guaranteed API-server workers after N requests (0 disables).
    raw = os.environ.get(_WORKER_MAX_TASKS_ENV, str(_DEFAULT_WORKER_MAX_TASKS))
    try:
        max_tasks = int(raw)
    except ValueError:
        logger.warning(
            "Ignoring invalid %s=%r; using %d.",
            _WORKER_MAX_TASKS_ENV,
            raw,
            _DEFAULT_WORKER_MAX_TASKS,
        )
        max_tasks = _DEFAULT_WORKER_MAX_TASKS
    orig_pool_init = process.PoolExecutor.__init__

    @functools.wraps(orig_pool_init)
    def pool_init(self: Any, max_workers: int, **kwargs: Any) -> None:
        if max_tasks > 0:
            kwargs.setdefault("max_tasks_per_child", max_tasks)
        orig_pool_init(self, max_workers=max_workers, **kwargs)

    setattr(process.PoolExecutor, "__init__", pool_init)


def replace_file_atomically(src: Any, dst_dir: Any) -> None:
    """Copy ``src`` into ``dst_dir`` so readers see the old or new file whole."""
    tmp = os.path.join(dst_dir, f".{os.path.basename(src)}.{os.getpid()}.tmp")
    try:
        shutil.copy(src, tmp)
        os.replace(tmp, os.path.join(dst_dir, os.path.basename(src)))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


#: Directory under ``~/.sky`` holding gbserver's per-instance kubeconfigs
#: (``gbserver.environment.skypilot_kube``). Defined here so the server side
#: never imports ``gbserver.environment``.
GBSERVER_KUBE_DIR = "gbserver-kube"

#: How the credential-upload refusal starts (:func:`_refuse_instance_credential_upload`).
#: gbserver matches it to treat the refusal as permanent: SkyPilot re-raises it
#: as ``ResourcesUnavailableError``, which would otherwise be retried as a
#: capacity error (``skypilot._NON_TRANSIENT_PROVISION_SUBSTRINGS``).
KUBE_CREDENTIAL_UPLOAD_REFUSED = "kube_configs credentials are never uploaded"

#: Why this process's ``kube_configs`` patches failed, or None if applied.
#: Reported by :func:`kubeconfig_forwarding_endpoint`, so a failure refuses
#: ``kube_configs`` only, instead of stopping the server for every build.
_KUBE_PATCH_ERROR: Optional[str] = None


def carries_instance_kubeconfig(kubeconfig: Optional[str]) -> bool:
    """Whether a ``KUBECONFIG`` value includes a gbserver instance kubeconfig."""
    for entry in (kubeconfig or "").split(os.pathsep):
        parent = Path(entry).parent
        if entry and parent.name == GBSERVER_KUBE_DIR and parent.parent.name == ".sky":
            return True
    return False


def _refuse_instance_credential_upload() -> None:
    """Never upload a kubeconfig that includes a gbserver instance kubeconfig.

    SkyPilot uploads the request's kubeconfig to a cluster when the effective
    ``remote_identity`` is ``LOCAL_CREDENTIALS``, for a controller, and to a VM
    on another cloud (it skips that only for ``NO_UPLOAD``), flattening several
    files into a temporary file it never removes. That
    setting can come from the host-shared ``~/.sky/config.yaml`` (another
    environment's ``cloud_config``, read again for each request), a workspace or
    a per-context block, so checking it beforehand can't be complete. This is
    the one place the credentials leave, so the refusal goes here.
    """
    from sky.clouds import kubernetes as kube_cloud

    orig = kube_cloud.Kubernetes.get_credential_file_mounts

    @functools.wraps(orig)
    def get_credential_file_mounts(self: Any) -> dict:
        if carries_instance_kubeconfig(os.environ.get("KUBECONFIG")):
            raise exceptions.InvalidCloudConfigs(
                f"{KUBE_CREDENTIAL_UPLOAD_REFUSED}: this launch would "
                "copy the request's kubeconfig to the cluster (remote_identity "
                "resolves to LOCAL_CREDENTIALS, the cluster is a controller, or "
                "the launch targets a cloud other than Kubernetes). Use the default "
                "SERVICE_ACCOUNT remote_identity and launch kube_configs "
                "environments on Kubernetes only."
            )
        return orig(self)

    setattr(
        kube_cloud.Kubernetes, "get_credential_file_mounts", get_credential_file_mounts
    )


#: Modules whose request-scoped caches hold Kubernetes clients or per-context
#: lookups (``sky.adaptors.kubernetes``, ``sky.provision.kubernetes.utils``).
_KUBE_CACHE_MODULE_MARKER = "kubernetes"


def _kubeconfig_keyed(cached: Any) -> Callable:
    """A copy of a request-scoped ``lru_cache`` keyed by ``KUBECONFIG`` too.

    SkyPilot keys these by their arguments only (a context name), and clears
    them when a request starts. That is enough in a worker process, which runs
    one request at a time, but not for the requests the API server runs on
    shared threads in its main process (``/validate`` before every launch,
    ``/logs``): one request could get a client another built from a different
    kubeconfig. ``os.environ`` is per request there (SkyPilot's
    ``ContextualEnviron``), so adding ``KUBECONFIG`` to the key keeps each
    request's clients its own. Registered for SkyPilot's per-request clearing,
    like the original.
    """
    inner = cached.__wrapped__
    params = cached.cache_parameters()
    keyed = functools.lru_cache(maxsize=params["maxsize"], typed=params["typed"])(
        # Private name: a cached function called with its own ``kubeconfig=``
        # keyword must not clash with the key.
        lambda _gb_kubeconfig, *args, **kwargs: inner(*args, **kwargs)
    )

    @functools.wraps(inner)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return keyed(os.environ.get("KUBECONFIG"), *args, **kwargs)

    wrapper.cache_clear = keyed.cache_clear  # type: ignore[attr-defined]
    wrapper.cache_info = keyed.cache_info  # type: ignore[attr-defined]
    wrapper.cache_parameters = keyed.cache_parameters  # type: ignore[attr-defined]
    wrapper.gbserver_kubeconfig_keyed = True  # type: ignore[attr-defined]
    register = (
        annotations._register_functions_need_reload_cache  # pylint: disable=protected-access
    )
    register(wrapper)
    return wrapper


def _rebind(cached: Any, replacement: Callable) -> None:
    """Point every binding of ``cached`` at ``replacement``.

    The binding is the module or class attribute named by its ``__qualname__``:
    the cache itself, a ``classmethod`` around it, or an outer decorator whose
    closure holds it (SkyPilot's ``_api_logging_decorator``).

    :raises RuntimeError: If no binding is found, so an upgrade that changes
        how a cache is bound refuses ``kube_configs`` instead of leaving it
        unkeyed (:func:`_patch_for_kube_configs`).
    """
    owner: Any = sys.modules[cached.__module__]
    *path, name = cached.__qualname__.split(".")
    for part in path:
        owner = getattr(owner, part)
    bound = inspect.getattr_static(owner, name)
    if bound is cached:
        setattr(owner, name, replacement)
        return
    if isinstance(bound, classmethod) and bound.__func__ is cached:
        setattr(owner, name, classmethod(replacement))
        return
    outer = bound.__func__ if isinstance(bound, (classmethod, staticmethod)) else bound
    for cell in getattr(outer, "__closure__", None) or ():
        if cell.cell_contents is cached:
            cell.cell_contents = replacement
            setattr(outer, "__wrapped__", replacement)
            return
    raise RuntimeError(
        f"sky_patches: can't rebind request-scoped cache "
        f"{cached.__module__}.{cached.__qualname__}; re-check the Kubernetes "
        "cache patch against this SkyPilot release"
    )


def import_kube_modules() -> None:
    """Import every SkyPilot Kubernetes module, so each request cache is registered.

    Caches register when their module is imported; one in a module imported
    lazily (after ``apply()``) would otherwise stay unkeyed.
    """
    import pkgutil

    import sky.provision.kubernetes as kube_provision

    names = ["sky.adaptors.kubernetes", "sky.clouds.kubernetes", "sky.clouds.ssh"]
    names += [
        f"{kube_provision.__name__}.{m.name}"
        for m in pkgutil.iter_modules(kube_provision.__path__)
    ]
    for name in names:
        importlib.import_module(name)


def kube_request_caches() -> list:
    """SkyPilot's request-scoped caches in Kubernetes modules, as registered."""
    # pylint: disable=protected-access
    registry = annotations._FUNCTIONS_NEED_RELOAD_CACHE
    lru_wrapper = functools._lru_cache_wrapper
    # pylint: enable=protected-access
    found = []
    for ref in list(registry):
        func = ref()
        module = getattr(func, "__module__", "") or ""
        if (
            func is not None
            and _KUBE_CACHE_MODULE_MARKER in module.split(".")
            and isinstance(func, lru_wrapper)
        ):
            found.append(func)
    return found


def _patch_kube_caches_by_kubeconfig() -> None:
    """Key SkyPilot's request-scoped Kubernetes caches by ``KUBECONFIG`` too.

    gbserver's ``kube_configs`` gives each environment instance its own
    kubeconfig, carried per request, and two instances may define the same
    context name with different credentials (see :func:`_kubeconfig_keyed`).
    """
    import_kube_modules()
    for cached in kube_request_caches():
        _rebind(cached, _kubeconfig_keyed(cached))


def _patch_for_kube_configs() -> None:
    """The patches ``kube_configs`` needs; a failure refuses only ``kube_configs``.

    Recorded in :data:`_KUBE_PATCH_ERROR` and logged rather than raised: these
    run in every API server process, and raising would stop every SkyPilot
    build (SLURM, AWS, Kubernetes), not just the ones using
    ``kube_configs``. A partly applied cache patch is harmless for the rest:
    without ``kube_configs``, keying by ``KUBECONFIG`` returns what the
    original cache would.
    """
    global _KUBE_PATCH_ERROR  # pylint: disable=global-statement
    try:
        _refuse_instance_credential_upload()
        _patch_kube_caches_by_kubeconfig()
    except Exception as e:  # pylint: disable=broad-exception-caught
        _KUBE_PATCH_ERROR = f"{type(e).__name__}: {e}"
        logger.error(
            "sky_patches: the kube_configs patches failed, so kube_configs "
            "environments will be refused: %s",
            _KUBE_PATCH_ERROR,
        )


@functools.cache
def apply() -> None:
    """Apply every fix once per process. Raises if SkyPilot is not the pin."""
    # The fork also reports the pinned version, so pip leaves it installed.
    direct_url = importlib.metadata.distribution("skypilot").read_text(
        "direct_url.json"
    )
    if direct_url and '"vcs_info"' in direct_url:
        raise RuntimeError(
            "SkyPilot is installed from a git checkout, not the PyPI release. "
            "Run `pip install --force-reinstall --no-deps "
            f"skypilot=={PINNED_SKYPILOT_VERSION}`, then `sky api stop`."
        )
    if sky.__version__ != PINNED_SKYPILOT_VERSION:
        raise RuntimeError(
            f"sky_patches targets SkyPilot {PINNED_SKYPILOT_VERSION}, found "
            f"{sky.__version__}; re-check each fix against the new release."
        )
    _patch_slurm_provision()
    _patch_backend()
    _patch_aws_host_image()
    _patch_misc()
    _patch_for_kube_configs()


def ensure_plugin_config(gb_home: str) -> None:
    """Point the API server gbserver starts at a plugins config under ``gb_home``.

    Sets ``SKYPILOT_SERVER_PLUGINS_CONFIG`` (inherited by the spawned server), so
    servers started outside gbserver never load ``SkyPatchesPlugin``. Keeps any
    other plugins in that file. Call before starting the server, which loads
    plugins only at startup.
    """
    path = os.path.join(gb_home, "sky_plugins.yaml")
    os.environ[PLUGINS_CONFIG_ENV] = path
    config: dict[str, Any] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    plugins = config.setdefault("plugins", [])
    if any(isinstance(p, dict) and p.get("class") == _PLUGIN_CLASS for p in plugins):
        return
    plugins.append({"class": _PLUGIN_CLASS})
    os.makedirs(gb_home, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)


def server_has_patches() -> bool:
    """Whether the running API server loaded ``SkyPatchesPlugin``."""
    response = server_common.make_authenticated_request(
        "GET", "/api/plugins", retry=False
    )
    if not response.ok:  # an old server without /api/plugins
        return False
    return any(
        p.get("name") == _PLUGIN_NAME for p in response.json().get("plugins", [])
    )


#: Endpoint the plugin adds, reporting whether this server keeps a forwarded
#: ``KUBECONFIG`` (``gbserver.environment.skypilot_kube``).
KUBECONFIG_FORWARDING_ROUTE = "/gbserver/kubeconfig-forwarding"


def kubeconfig_forwarding_endpoint() -> dict[str, Any]:
    """Server side: whether this API server applies a forwarded ``KUBECONFIG`` safely.

    ``executor._sanitize_request_env_vars`` keeps ``KUBECONFIG`` from a loopback
    request only when mount containment isn't enforced (a non-deployed server
    bound to loopback, unless an operator forces it). It is also not safe when
    the ``kube_configs`` patches failed (:func:`_patch_for_kube_configs`).

    :returns: ``{"forwarded": bool}``, plus ``"reason"`` when False.
    """
    if server_common.should_enforce_mount_containment():
        return {
            "forwarded": False,
            "reason": "the server enforces mount containment (deployed, not bound "
            "to loopback, or SKYPILOT_SERVER_ENFORCE_MOUNT_CONTAINMENT set)",
        }
    if _KUBE_PATCH_ERROR is not None:
        return {
            "forwarded": False,
            "reason": f"gbserver's kube_configs patches failed ({_KUBE_PATCH_ERROR})",
        }
    return {"forwarded": True}


class SkyPatchesPlugin(sky_plugins.BasePlugin):
    """Applies the fixes in every SkyPilot server process context."""

    name = _PLUGIN_NAME  # type: ignore[assignment]

    def install(self, extension_context: Any) -> None:
        apply()
        app = getattr(extension_context, "app", None)
        if app is not None:
            # Lets gbserver refuse kube_configs on a server that would drop each
            # request's KUBECONFIG (gbserver.environment.skypilot_kube).
            app.add_api_route(
                KUBECONFIG_FORWARDING_ROUTE,
                kubeconfig_forwarding_endpoint,
                methods=["GET"],
            )
