#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
The environment type.
"""

import logging
import os
from typing import Any, Dict, List, Optional

from pydantic import Field, model_validator

from gbserver.types.config import Config

# Module-local logger (standard logging) to avoid a types -> gbserver.utils import cycle.
logger = logging.getLogger(__name__)

ENVIRONMENT_FILENAME = "environment.yaml"


def is_lsf_cloud(value: Any) -> bool:
    """Whether a SkyPilot cloud or infra string selects LSF.

    :param value: a cloud name (``lsf``) or infra string (``lsf/<cluster>``).
    :returns: True when its first ``/`` segment is ``lsf``, in any case.
    """
    if not isinstance(value, str):
        return False
    return value.strip().split("/", 1)[0].strip().lower() == "lsf"


def skypilot_lsf_fields(subtype: Optional[str], config: Any) -> List[str]:
    """The fields of a SkyPilot environment that name the LSF cloud.

    Checked: ``subtype``, ``config.default_cloud``, an ``lsf`` key in
    ``config.cloud_config`` or in one of its ``workspaces``, and ``lsf`` in
    ``config.cloud_config.allowed_clouds``.

    :param subtype: the environment's ``subtype``.
    :param config: the environment's ``config`` block.
    :returns: the dotted paths of the fields that name LSF; empty when none do.
    """
    fields: List[str] = []
    if is_lsf_cloud(subtype):
        fields.append("subtype")
    cfg = config if isinstance(config, dict) else {}
    if is_lsf_cloud(cfg.get("default_cloud")):
        fields.append("config.default_cloud")
    cloud_config = cfg.get("cloud_config")
    if not isinstance(cloud_config, dict):
        return fields
    if any(is_lsf_cloud(key) for key in cloud_config):
        fields.append("config.cloud_config.lsf")
    allowed = cloud_config.get("allowed_clouds")
    if isinstance(allowed, list) and any(is_lsf_cloud(c) for c in allowed):
        fields.append("config.cloud_config.allowed_clouds")
    workspaces = cloud_config.get("workspaces")
    if isinstance(workspaces, dict):
        for ws_name, ws in workspaces.items():
            if isinstance(ws, dict) and any(is_lsf_cloud(key) for key in ws):
                fields.append(f"config.cloud_config.workspaces.{ws_name}.lsf")
    return fields


class ClusterSshConfigs(Config):
    """Inline cluster SSH configs keyed by cloud.

    Each cloud holds a list of ``Host`` entries rendered verbatim into
    ``~/.<cloud>/config`` (the OpenSSH file SkyPilot's slurm provisioner
    reads). Each entry is a mapping whose keys are the **exact OpenSSH directive
    names** from that file — ``Host``, ``HostName``, ``User``, ``Port``,
    ``IdentityFile``, ``IdentitiesOnly``, etc. — so the environment.yaml mirrors
    the config file 1:1 with no key translation.

    The ``Host`` value is the cluster alias SkyPilot references and is always
    literal; every other directive value is resolved by exact-name lookup against
    the environment's secrets, falling back to the literal when no secret matches.
    Multiple hosts per cloud are supported, so one environment can describe
    several clusters.

    ``HostName`` may be a single value (the classic single login node) **or** a list
    of interchangeable candidate login hostnames for one cluster. gbserver picks one
    at random per launch (spreading load) and, if a transient SSH control-plane error
    stalls provisioning, fails over to the next candidate on retry. The chosen
    hostname is rendered as a normal scalar ``HostName`` directive, so all candidates
    share this entry's ``User``/``Port``/``IdentityFile``/etc. A ``HostName`` item
    may also name a secret (resolved before candidate selection); such a secret may
    hold one login node or several comma-/whitespace-separated ones, all of which
    become failover candidates.

    ``IdentityStepCert`` (the step-certificate check toggle) must be a YAML
    *boolean* — an unquoted ``true``/``false`` (or ``yes``/``no``). A quoted
    ``"no"`` is a truthy non-empty string and would enable the check instead of
    disabling it, so any non-boolean value is rejected at load time.

    Attributes:
        slurm: Host entries rendered into ``~/.slurm/config``.
    """

    slurm: Optional[List[Dict[str, Any]]] = None

    @model_validator(mode="before")
    @classmethod
    def _warn_ignored_lsf(cls, data: Any) -> Any:
        """Warn that an ``lsf`` section is ignored."""
        if isinstance(data, dict) and "lsf" in data:
            logger.warning(
                "cluster_ssh_configs.lsf is ignored: SkyPilot environments "
                "do not run on LSF."
            )
        return data

    @model_validator(mode="after")
    def _validate_identity_step_cert_bool(self) -> "ClusterSshConfigs":
        """Reject a non-boolean ``IdentityStepCert`` when the environment loads.

        In YAML an unquoted ``yes``/``no``/``true``/``false`` parses as a bool,
        but a quoted ``"no"`` is a truthy non-empty *string* — it would
        silently enable the step-cert check instead of disabling it. Reject
        anything that is not a boolean or unset, the same treatment
        ``slurm_gpu_sbatch_directives`` gets on ``EnvironmentConfig``.
        """
        for host in self.slurm or []:
            value = host.get("IdentityStepCert")
            if value is None or isinstance(value, bool):
                continue
            raise ValueError(
                f"cluster_ssh_configs.slurm host {host.get('Host')!r}: "
                "IdentityStepCert must be a YAML boolean (true/false, "
                f"unquoted), got {value!r}; a quoted 'no' is a truthy "
                "string and would enable the check instead of disabling it"
            )
        return self


class AwsCredentialProfile(Config):
    """One profile in ``~/.aws/credentials``.

    Credential values are secret-resolved (secret-name-or-literal) so only
    secret *names* ever appear in environment.yaml. Materialized so the SkyPilot
    API server's boto3 can provision AWS and SkyPilot can upload the file to
    remote nodes for S3 access.

    Attributes:
        profile: The INI section name (e.g. ``default``).
        aws_access_key_id: Access key id (secret-name-or-literal).
        aws_secret_access_key: Secret access key (secret-name-or-literal).
        aws_session_token: Optional session token (secret-name-or-literal).
    """

    profile: str = "default"
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_session_token: Optional[str] = None


class KubeConfigEntry(Config):
    """One Kubernetes context whose credentials a Skypilot environment supplies.

    gbserver writes the context (with its cluster and user) from the named
    kubeconfig secret into a kubeconfig file of the environment instance's own,
    which only that instance's SkyPilot requests carry (see
    ``gbserver.environment.skypilot_kube``). The context must also be pinned in
    the environment's ``cloud_config`` ``allowed_contexts`` (or set to ``all``).

    Attributes:
        context: The context name, as it appears in the kubeconfig secret.
        kubeconfig: Name of the space secret holding a kubeconfig (YAML) that
            defines ``context``. Only the secret *name* appears in
            environment.yaml.
    """

    context: str
    kubeconfig: str


class StoreLoad(Config):
    # Type of the ``pull`` entries on an assetstore (the input side). ``mode``
    # is advisory: every environment dispatches by store *type* and ignores
    # ``mode``. The preferred value is ``"default"`` (or unset); non-default
    # values (e.g. legacy ``hf_pull``) are accepted for backwards compatibility,
    # and outside k8s they log a deprecation warning
    # (see Environment._warn_non_default_mode).
    mode: Optional[str] = None
    config: Dict = Field(default_factory=dict)


class StorePush(Config):
    # See StoreLoad.mode: meaningful only in k8s; non-k8s environments ignore it
    # (prefer ``"default"``; legacy values warn but are accepted).
    mode: Optional[str] = None
    config: Dict = Field(default_factory=dict)


class AssetStoreEnvironmentConfig(Config):
    store_uri: str = ""
    # ``pull`` (input) pairs with ``push`` (output) and matches the
    # ``pullasset_*``/``pushasset_*`` handler names. The key was formerly ``load``;
    # see ``_accept_legacy_load_key`` for the deprecated alias.
    pull: List[StoreLoad] = Field(default_factory=list)
    push: List[StorePush] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_load_key(cls, data: Any) -> Any:
        """Accept the pre-rename ``load`` key as a deprecated alias for ``pull``.

        The assetstore input key was renamed ``load`` -> ``pull``. Existing space
        configs may still use ``load``; map it onto ``pull`` and warn, rather than
        failing, so those configs keep working.

        :param data: the raw input for this model (a dict when parsed from YAML).
        :returns: the (possibly rewritten) input.
        """
        if isinstance(data, dict) and "load" in data:
            if "pull" not in data:
                data["pull"] = data.pop("load")
            else:
                # Both given: prefer the explicit ``pull`` and drop the legacy key.
                data.pop("load")
            logger.warning(
                "assetstores entry '%s': the 'load' key is deprecated; rename it to "
                "'pull' ('load' still works for now).",
                data.get("store_uri", ""),
            )
        return data


class EnvironmentConfig(Config):
    """The environment.yaml file.

    Attributes:
        name: The user-facing name of the environment.
        type: The environment class identifier (e.g. ``Skypilot``, ``K8s``).
        config: Free-form environment-class-specific config block.
        assetstores: Per-environment assetstore mappings.
        subtype: Optional free-form discriminator distinguishing environments
            that share the same ``type`` (e.g. the skypilot endpoints are all
            class ``Skypilot`` but differ by ``kubernetes``/``slurm``/
            ``aws``).  Used by the ``SpaceURI`` resolver to gate steps that
            declare a ``subtypes`` list on their ``environment_configs``: a step
            with a non-empty list matches only environments whose ``subtype`` is
            in it (exact string match).  Any string is accepted — there is no
            predefined set.  When unset, the environment matches only steps that
            declare no ``subtypes`` (steps with an empty list are universal).
        variables: Optional string values a build's step config can reference as
            ``{{ environment.variables.NAME }}``, like a space's ``variables``. They
            let a build name site values (a partition, a GPU type) without hard-coding
            them. A reference to a name the environment doesn't define fails the
            target before launch.
    """

    name: str
    type: str
    config: Dict = Field(default_factory=dict)
    assetstores: List[AssetStoreEnvironmentConfig] = Field(default_factory=list)
    subtype: Optional[str] = None
    variables: Optional[Dict[str, str]] = Field(default=None)

    @model_validator(mode="after")
    def _validate_slurm_image_cache(self) -> "EnvironmentConfig":
        """Reject a malformed ``slurm_image_cache`` block when the environment
        loads, rather than at launch, where it would only log a warning and
        quietly launch every image from the registry."""
        raw = (self.config or {}).get("slurm_image_cache")
        if raw:
            # Inside the method to avoid an import cycle at module load.
            from gbserver.environment._slurm_image_cache import parse_cache_config

            parse_cache_config(raw)
        return self

    @model_validator(mode="after")
    def _reject_skypilot_lsf(self) -> "EnvironmentConfig":
        """Reject a SkyPilot environment that names the LSF cloud.

        The pinned SkyPilot has no LSF cloud, so such an environment fails at
        launch, with an unknown-cloud error or ``Found unsupported field
        'lsf'``. Failing at load names the cause and the replacements. The
        fields checked are listed in :func:`skypilot_lsf_fields`. The native
        ``type: Lsf`` environment is not affected.
        """
        if (self.type or "").strip().lower() not in ("skypilot", "skypilot_managed"):
            return self
        fields = skypilot_lsf_fields(self.subtype, self.config)
        if fields:
            raise ValueError(
                f"environment {self.name!r}: SkyPilot environments do not run on LSF "
                f"(LSF is named in {', '.join(fields)}). Use a native `type: Lsf` "
                "environment or a SkyPilot SLURM environment."
            )
        return self

    @model_validator(mode="after")
    def _validate_slurm_gpu_sbatch_directives(self) -> "EnvironmentConfig":
        """Reject a non-boolean ``slurm_gpu_sbatch_directives`` at load time.

        The key is optional (off by default; the ``skypilot-slurm`` environment
        template sets it true), but when set it must be a bool — a typo like ``flase`` would
        otherwise silently never opt the environment in.
        """
        raw = (self.config or {}).get("slurm_gpu_sbatch_directives")
        if raw is not None and not isinstance(raw, bool):
            raise ValueError(
                "slurm_gpu_sbatch_directives must be a boolean (true/false), "
                f"got {raw!r}"
            )
        return self

    @model_validator(mode="after")
    def _gate_shared_filesystem(self) -> "EnvironmentConfig":
        cfg = self.config or {}
        sf = cfg.get("shared_filesystem")
        if not sf:
            return self
        if self.type != "Skypilot" or self.subtype != "aws":
            raise ValueError(
                "shared_filesystem is only supported on a Skypilot/aws environment "
                f"(got type={self.type!r}, subtype={self.subtype!r})"
            )
        # Keep the import inside the method to avoid a circular import at module
        # load (shared_fs imports environmentconfig types).
        from gbserver.environment.shared_fs import resolve_workdir_mount
        from gbserver.environment.shared_fs.config import parse_shared_filesystems

        mounts = parse_shared_filesystems(sf)  # validates each + unique/non-nested
        workdir = cfg.get("shared_workdir")
        if not workdir:
            raise ValueError(
                "shared_filesystem requires 'shared_workdir' (an absolute path "
                "under one mount's mount_point)"
            )
        if not os.path.isabs(workdir):
            raise ValueError(f"shared_workdir {workdir!r} must be absolute")
        if resolve_workdir_mount(self) is None:
            raise ValueError(
                f"shared_workdir {workdir!r} is not under any shared_filesystem "
                f"mount_point ({[m.mount_point for m in mounts]})"
            )
        # The EFS mount targets and the teardown VM are AWS-only, and both the
        # per-run mount and teardown launch key on ``default_cloud`` (skypilot's
        # ``_get_cloud``, which defaults to ``k8s`` when unset) -- NOT on
        # ``subtype``. A ``subtype: aws`` env whose ``default_cloud`` is anything
        # other than aws (including unset -> k8s) would pass the subtype gate yet
        # mount/teardown on the wrong cloud, where no mount target exists. Require
        # them to agree so the misconfiguration is caught at config load.
        default_cloud = cfg.get("default_cloud")
        if default_cloud != "aws":
            raise ValueError(
                "shared_filesystem requires 'default_cloud: aws' (the EFS mount "
                "targets and the teardown VM are AWS-only); got "
                f"default_cloud={default_cloud!r}"
            )
        mount_points = [m.mount_point for m in mounts]
        for store in self.assetstores:
            if "hf" not in (store.store_uri or ""):
                continue
            for pull in store.pull:
                pcfg = pull.config or {}
                cache_path = pcfg.get("cache_path")
                cp = str(cache_path) if cache_path else ""
                # Boundary-safe "under a mount" test: a bare startswith would
                # treat /mnt/efs-data as under mount /mnt/efs. Match the mount
                # itself or a path strictly below it (mirrors the mount_point
                # nesting check in parse_shared_filesystems).
                local_cache = cache_path and not any(
                    cp == mp or cp.startswith(mp.rstrip("/") + "/")
                    for mp in mount_points
                )
                if pcfg.get("inline") or local_cache:
                    logger.warning(
                        "environment '%s': shared_filesystem is set but the hf assetstore "
                        "uses %s; hfpull will not cache to the shared filesystem. Remove "
                        "'inline: true' and any instance-local 'cache_path'.",
                        self.name,
                        (
                            "inline: true"
                            if pcfg.get("inline")
                            else f"cache_path={cache_path!r}"
                        ),
                    )
        return self
