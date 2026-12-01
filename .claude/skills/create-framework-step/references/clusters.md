# Build-test cluster catalogue

Offer these to the user as a multi-select. Each row is one `test/<cluster>/` dir.
For a variant on the same cluster, suffix the dir: `slurm-pii`, `aws-tok`.

## SkyPilot steps (`steps/<path>/skypilot/`)

| Cluster dir | `environment_uri` | `space_uri` | `pytestmark` | Skip gate | Setup | Notes |
|---|---|---|---|---|---|---|
| `slurm` | `space://environments/skypilot/slurm/local` | `../../space` | `pytest.mark.skypilot_integration` | `_slurm_cluster_reachable()` from `integration.environment.test_skypilot_slurm_e2e` | `test-setup` → `$(MAKE) -C $(REPO_ROOT) slurm-setup` | Local Docker SLURM. **No Pyxis**: custom-image steps can't run. `hf://` input is a separate hfpull step (+1 `step_count`). Each step is its own node, so cross-step paths must be shared (`env:///shared/...`). |
| `aws` | `space://environments/skypilot/aws` | `../../space` | `pytest.mark.skypilot_integration` | `aws_credentials_present()` from `gbserver.environment.skypilot` | export AWS creds | Real EC2 (costs money). `hf://` pull is **inline** (no extra step). Custom-image steps OK (image must be in a pullable registry). |
| `kube` | `space://environments/skypilot/kubernetes/local` | `../../space` | `pytest.mark.skypilot_integration` | `kind_cluster_reachable()`, reason `kind_skip_reason()`, plus `@KUBE_XDIST_GROUP` (all from `libgbtest.kube`) | `test-setup-kube` → `$(MAKE) -C $(REPO_ROOT) kube-setup` | Local kind cluster. Shared volume at `/shared`. hfpull is separate. |
| `lsf-bluevela` | `space://environments/skypilot/lsf/ibm-bluevela` | `../../space` | `pytest.mark.ibm` | `RUNNING_IN_CICD` skip (see below) + `@pytest.mark.xdist_group(name="buildtest_bv")` | `~/.ssh/ibm-bluevela.key` locally | IBM infra through the local space, so still `ibm`. Enroot for images. |
| `slurm-site` | `file:site-env` (rendered by `make test-env SITE=<site file>`; see below) | `../../space` | `pytest.mark.skypilot_integration` | `@site_env_skip(__file__)` + the `RUNNING_IN_CICD` skip; **no** `xdist_group` (`skypilot_integration` already serializes it, and another group is a `UsageError` under `--dist=loadgroup`) | `make test-env SITE=<site file>`, or `GBTEST_SITE_FILE=<site file>` in the test's environment, + the SSH key secret the site file names in the local space (`gb secret create <name> --from-file <private key>`); run the test with `GB_ENVIRONMENT=STANDALONE` (a `file:` environment needs a standalone server) | A real SLURM cluster from a site file: the fixture and test name no cluster. The step resolves from **your source**. Hard-code only calibrated values: a typed GPU (`accelerators: "<MODEL>:<n>"`, the environment's GPU constraint pins one model), and for CPU-only targets `zone: cpu` + `launcher_config.sbatch_options.constraint: null` (a GPU partition may reject GPU-less jobs). Don't set `cluster:`, or `zone:` for the GPU partition: the environment supplies them. Shared partition queueing, so use a long `timeout_minutes` and the timeout override. hfpull is separate. `test/unit/asset/test_site_env_buildtests.py` rejects site values in the fixture and test. |

**`hf://` outputs, on every cluster.** Each one is pushed by its own hfpush step, so the
run needs an `HF_TOKEN` that can write `GBTEST_HF_PUSH_ORG` (default `ibm-research`;
locally set it to your own HF user, plus `GBTEST_SPS_ENABLE_ENV_VAR_OVERRIDE=true` so the
secret manager's token doesn't replace yours). On aws, no step fixture in this repo
pushes `hf://` yet (dpk's aws fixtures use `env://`), so treat aws push counts as
unverified until calibrated.

Gate imports, exactly as the existing tests write them:

```python
from integration.environment.test_skypilot_slurm_e2e import _slurm_cluster_reachable  # slurm
from gbserver.environment.skypilot import aws_credentials_present                     # aws
from libgbtest.kube import KUBE_XDIST_GROUP, kind_cluster_reachable, kind_skip_reason  # kube
from libgbtest.site_env import site_env_skip                                        # slurm-site
```

**BlueVela memory.** BlueVela enforces per-job memory. On SLURM gbserver sends
`compute_config.total_memory_per_node` as `--mem` only on clusters that track memory (BlueVela
does); without it SkyPilot defaults to 1 GB per CPU (4 GB per CPU with GPUs). LSF never applies
it. Pin the request in the fixture's step config, which wins on every cluster:
`launcher_config: {resources: {memory: "16"}}` (bare GiB, as a string). See
`docs/environments/skypilot-slurm.md#step-memory-total_memory_per_node`.

The BlueVela CI skip used by existing tests:

```python
@pytest.mark.skipif(
    os.environ.get("RUNNING_IN_CICD", "False").lower() == "true",
    reason="Skip in SPS CI/CD until the bluevela environment.yaml references BV_SSH_PRIVATE_KEY in the space repos",
)
```

## Docker steps (`steps/<path>/docker/`)

| Cluster dir | `environment_uri` | `space_uri` | `pytestmark` | Skip gate |
|---|---|---|---|---|
| `docker` | `space://environments/docker` | `../../space` | `pytest.mark.docker_required` | `RUNNING_IN_CICD` skip (image pulling isn't automatic in CI) |

## Bash steps (`steps/<path>/bash/`)

| Cluster dir | `environment_uri` | `space_uri` | `pytestmark` | Skip gate |
|---|---|---|---|---|
| `bash` | `space://environments/bash` | `../../space` | none needed | none (runs locally) |

## Site environment (`slurm-site`) and custom test environments

`slurm-site` fixtures set every target's `environment_uri: file:site-env`.
`make test-env SITE=<site file>` renders `test-data/slurm-site/site-env/environment.yaml`
from `recipes/environments/skypilot-slurm.template.yaml` (git-ignored; `publish-step`
doesn't copy it). Keep `space_uri: ../../space`.

For a variant environment that should be committed, copy it into the fixture as
`test-data/<cluster>/environment.yaml`, next to `build.yaml`, and set
`environment_uri: file:.`. Say in its header comment where it came from. See
"Custom test environments" in steps/README.md for both.

## Any other IBM space

If the user gives a different `github.ibm.com` space for a cluster, use it as the
`space_uri` and mark it `ibm`, and say the
step resolves from that space.
