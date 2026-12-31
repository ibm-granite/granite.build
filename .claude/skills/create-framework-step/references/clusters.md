# Build-test cluster catalogue

Offer these to the user as a multi-select. Each row is one `test/<cluster>/` dir.
For a variant on the same cluster, suffix the dir: `slurm-pii`, `aws-tok`.

## SkyPilot steps (`steps/<path>/skypilot/`)

| Cluster dir | `environment_uri` | `space_uri` | `pytestmark` | Skip gate | Setup | Notes |
|---|---|---|---|---|---|---|
| `slurm` | `space://environments/skypilot/slurm/local` | `../../space` | `pytest.mark.skypilot_integration` | `_slurm_cluster_reachable()` from `integration.environment.test_skypilot_slurm_e2e` | `test-setup` → `$(MAKE) -C $(REPO_ROOT) slurm-setup` | Local Docker SLURM. **No Pyxis**: custom-image steps can't run. `hf://` input is a separate hfpull step (+1 `step_count`). Each step is its own node, so cross-step paths must be shared (`env:///shared/...`). |
| `aws` | `space://home/environments/skypilot-aws` | `../../space` | `[pytest.mark.skypilot_integration, pytest.mark.templated_cluster]` | `aws_credentials_present()` from `gbserver.environment.skypilot`, plus `@requires_templated_env("skypilot-aws", check=aws_form_is(AWS_EC2))` from `libgbtest.templated_envs` | `make templated-envs ENV_PARAMS_DIR=<dir>` with `<dir>/skypilot-aws.yaml` (`EFS_FILE_SYSTEM_ID` empty), and export AWS creds | Real EC2 (costs money). `hf://` pull is **inline** (no extra step). Custom-image steps OK (image must be in a pullable registry). |
| `kube` | `space://environments/skypilot/kubernetes/local` | `../../space` | `pytest.mark.skypilot_integration` | `kind_cluster_reachable()`, reason `kind_skip_reason()`, plus `@KUBE_XDIST_GROUP` (all from `libgbtest.kube`) | `test-setup-kube` → `$(MAKE) -C $(REPO_ROOT) kube-setup` | Local kind cluster. Shared volume at `/shared`. hfpull is separate. |
| `slurm-templated` | `space://home/environments/skypilot-slurm` (or `file:.` for a custom copy, see below) | `../../space` | `[pytest.mark.skypilot_integration, pytest.mark.templated_cluster]` | `@requires_templated_env("skypilot-slurm")` from `libgbtest.templated_envs`: skips until the environment is rendered, and in SPS CI. **No** `xdist_group` (`skypilot_integration` already serializes it, and another group is a `UsageError` under `--dist=loadgroup`) | `make templated-envs ENV_PARAMS_DIR=<dir>` with your `<dir>/skypilot-slurm.yaml`, and the space secret its `SSH_KEY_SECRET` names | Your SLURM cluster, described by your parameter file. The step resolves from **your source**. To test environment changes, ship a copy as a custom test environment. GPU targets use `accelerators: "{{ environment.variables.GPU_TYPE }}:N"`. CPU-only targets use `zone: "{{ environment.variables.CPU_PARTITION }}"` (a GPU partition may reject GPU-less jobs), and nothing else: the template puts the GPU constraint on the GPU partition only, and `test/unit/test_slurm_build_tests_use_env_variables.py` rejects a literal zone or any `constraint`. Shared partitions queue, so use a long `timeout_minutes` and the timeout override. hfpull is separate. |

**`hf://` outputs, on every cluster.** Each one is pushed by its own hfpush step, so the
run needs an `HF_TOKEN` that can write `GBTEST_HF_PUSH_ORG` (required; the test skips
when it is unset; locally set it to your own HF user). Gate the test with
`@requires_env("HF_TOKEN")` (`libgbtest.live_env`), so it skips without a token. On aws, no step fixture in this repo
pushes `hf://` yet (dpk's aws fixtures use `env://`), so treat aws push counts as
unverified until calibrated.

Gate imports, exactly as the existing tests write them:

```python
from integration.environment.test_skypilot_slurm_e2e import _slurm_cluster_reachable  # slurm
from gbserver.environment.skypilot import aws_credentials_present                     # aws
from libgbtest.templated_envs import AWS_EC2, aws_form_is, requires_templated_env  # aws
from libgbtest.kube import KUBE_XDIST_GROUP, kind_cluster_reachable, kind_skip_reason  # kube
```

**Memory-tracking sites.** Some SLURM sites enforce per-job memory. On SLURM gbserver sends
`compute_config.total_memory_per_node` as `--mem` only on clusters that track memory; without it SkyPilot defaults to 1 GB per CPU (4 GB per CPU
with GPUs). LSF never applies it. Pin the request in the fixture's step config, which wins on every cluster:
`launcher_config: {resources: {memory: "16"}}` (bare GiB, as a string). See
`docs/environments/skypilot-slurm.md#step-memory-total_memory_per_node`.

The gate used by existing templated-cluster tests (skips until `make templated-envs` has
rendered the environment, and in CI/CD):

```python
from libgbtest.templated_envs import requires_templated_env

@requires_templated_env("skypilot-slurm")  # or "lsf" (native LSF)
```

The environment authenticates with the space secret its parameter file's `SSH_KEY_SECRET`
names (`CLUSTER_SSH_PRIVATE_KEY` in the example parameters), so the space the test runs in
must hold it.

## Docker steps (`steps/<path>/docker/`)

| Cluster dir | `environment_uri` | `space_uri` | `pytestmark` | Skip gate |
|---|---|---|---|---|
| `docker` | `space://environments/docker` | `../../space` | `pytest.mark.docker_required` | `RUNNING_IN_CICD` skip (image pulling isn't automatic in CI) |

## Bash steps (`steps/<path>/bash/`)

| Cluster dir | `environment_uri` | `space_uri` | `pytestmark` | Skip gate |
|---|---|---|---|---|
| `bash` | `space://environments/bash` | `../../space` | none needed | none (runs locally) |

## Custom test environment (`slurm-templated`, or any cluster that needs one)

Copy the environment into the fixture as `test-data/<cluster>/environment.yaml`, right
next to `build.yaml`, and set the target's `environment_uri: file:.`. `file:.` always
means the build's own directory, so it resolves in both test modes. Keep
`space_uri: ../../space`.

For SLURM, copy your rendered
`~/.granite.build/configurations/assets/home/environments/skypilot-slurm/environment.yaml`
(written by `make templated-envs` from the template
`configurations/templates/environments/skypilot-slurm/environment.yaml`), and
replace its header comment with one saying it's a build-test copy and where it came
from. `steps/aux/byoc/skypilot/test-data/slurm-templated/` ships such a copy as an
example, though its own `build.yaml` uses the shared environment.

## A cluster defined in a private git space

If the user gives a private git space for a cluster, use it as the `space_uri` and
apply the same rules as `slurm-templated`: mark it `templated_cluster`, so the default
suites skip it, and say the step resolves from that space.
