# code-server

Serves Open-Instruct's code-execution API as a long-lived CPU SERVICE target, and
publishes its URL so another target can reach it. Its consumer is the
`openinstruct-rl` trainer: bind this step's `code_url` to the trainer's `code_url`
input and its `code` and `code_stdio` verifiers run each rollout's program through
it.

The step runs on SkyPilot over SLURM, on CPUs, from the `openinstruct-rl` image,
which carries upstream Open-Instruct's `open_instruct.code_utils.api`.

## The API

Upstream's, unchanged:

| Method | Path | Body | Answer |
|---|---|---|---|
| GET | `/health` | | `{"status": "healthy"}` |
| POST | `/test_program` | `{"program": "<python>", "tests": ["assert ...", ...], "max_execution_time": 1.0}` | `{"results": [0 or 1, ...], "runtimes": [...]}` |
| POST | `/test_program_stdio` | `{"program": ..., "tests": [{"input": "...", "output": "..."}, ...], "max_execution_time": 1.0}` | the same |

Every request but `GET /health` must carry `Authorization: Bearer <token>`, or is
answered 401 (see Security). Python only. Each test runs in its own forked process, killed after
`max_execution_time` seconds. A program that mentions certain modules (`os`,
`shutil`, `multiprocessing`, `torch`, ...) is not run and scores 0 on every test.

## Example

```yaml
targets:
  code-server:
    environment_uri: space://home/environments/skypilot-slurm
    outputs:
      # mem://, not env://: env:// would turn http://host:port into a path.
      code_url:
        uri: "mem://my-run-code-url"
      code_token_file:
        uri: "mem://my-run-code-token-file"
      cluster_name:
        uri: "mem://my-run-code-cluster"
    steps:
      - step_uri: space://steps/serve/code-server
        config:
          launcher_config:
            resources:
              zone: "{{ environment.variables.CPU_PARTITION }}"
              cpus: 16
          code_server_config:
            max_lifetime_seconds: 172800

  train:
    inputs:
      code_url:
        binding: code-server.code_url
      code_token_file:
        binding: code-server.code_token_file
      # ...
    steps:
      - step_uri: space://steps/train/openinstruct-rl
        # ...

  teardown:
    environment_uri: space://home/environments/skypilot-slurm
    inputs:
      # Binds the trainer's output only to wait for it.
      trained:
        binding: train.model
      code_cluster:
        binding: code-server.cluster_name
    steps:
      - step_uri: space://steps/skypilot-teardown
        config:
          teardown_config:
            cluster_names:
              - "{{ bindings.code_cluster.binding.state }}"
```

A consumer reads the URL as `{{ bindings.<input>.binding.state }}`. It cannot dispatch
before the binding resolves, and the step publishes it only after `/health` answers,
so the dependency graph is the readiness gate.

## Sizing

Each uvicorn worker scores one request at a time, and runs that request's tests one
after another. The trainer gives a request 30 s (at its default 1 s
`code_max_execution_time`) and scores it 0 if no answer comes in time, with only a
warning in its log. So request CPUs for the rollouts the trainer verifies at once,
and leave `workers` at 0 (one per CPU) or set it to the CPUs requested.

## Security

The server runs **model-written Python** as this job's user. Open-Instruct's guard
around it (`reliability_guard`, and the module blocklist above, which is a substring
match) is not a sandbox: its own documentation says so. The step narrows what a
program can reach, but does not isolate it:

- **Done:** the API answers only requests that carry a bearer token. The step
  writes a fresh random token at each start to a mode-0600 file,
  `code-server.token`, in this run's shared workdir (or `token_dir`), and publishes
  the file's path as `code_token_file`; the token itself is never printed or
  stored by gbserver. The openinstruct-rl trainer reads it and sends it; a consumer
  of your own reads the file and sends `Authorization: Bearer <token>`. The file is
  removed when the server ends. `GET /health` stays open (it answers only a
  status).
- **Done:** the server runs in a fresh scratch directory (its cwd, `HOME` and
  `TMPDIR`, removed when the server ends) with an emptied environment, so tokens in
  the job's environment (`HF_TOKEN`, cloud credentials) are not visible; every
  process has an address-space cap (`memory_mb`).
- **Not done:** the filesystem the container mounts stays readable and writable
  with the user's permissions, and the network is open. Anyone who can read the
  token file (you, and anyone with your file permissions) can run code as you
  while the server is up; the token travels in plain HTTP on the cluster network.

So run it only where that is acceptable, keep its lifetime short (the teardown
target, and `max_lifetime_seconds` as a backstop), and prefer training data whose
programs you have reason to trust.

## Ending the server

A SERVICE holds its allocation until something ends it:

- **The teardown target** (above) is the normal end. Gate it on the consumer's
  output, and it downs the server's cluster once the consumer succeeds; the server
  target then ends SUCCESS.
- **`max_lifetime_seconds`** is the backstop: a teardown gated on the trainer never
  runs when the trainer fails. Set it above the longest run you expect; when it
  fires, the target fails, saying so.
- **`stop_file`**: a path on storage the consumer also sees. When the file appears
  the server stops and the target fails with the file's contents as the reason. A
  stop file left from an earlier attempt is removed before the URL is published.

Every way the server ends other than the teardown fails the target, so a dead server
is never recorded as a success that a retried consumer would then try to reach.

## Configuration

`code_server_config`:

| Key | Default | Meaning |
|---|---|---|
| `port` | `1234` | The port the server listens on. |
| `workers` | `0` | uvicorn worker processes; `0` = one per CPU the job may use. |
| `memory_mb` | `4096` | Address-space cap per process (the server and each test), MiB; `0` = none. At least 1024. |
| `health_timeout_seconds` | `600` | How long to wait for `/health` before failing. |
| `health_poll_seconds` | `5` | How often to try `/health`. |
| `max_lifetime_seconds` | `0` | Release the node after this long once healthy; `0` = no cap. |
| `stop_file` | `""` | Stop when this file appears; empty = off. |
| `stop_poll_seconds` | `30` | How often to look for the stop file. |
| `token_dir` | `""` | Where `code-server.token` is written: an absolute directory on storage the consumer's node shares. Empty = this run's `$GB_BUILD_WORKDIR`. |
| `image_id` | the openinstruct-rl image | The image; it must carry Open-Instruct at `$OPEN_INSTRUCT_HOME`. |

The CPUs and the partition come from `launcher_config.resources` (`cpus`, `zone`). The
step refuses a GPU request: the server never uses one.

## Outputs

| Output | Value |
|---|---|
| `code_url` | `http://<node address>:<port>`, a `mem://` value |
| `code_token_file` | the bearer-token file's path, a `mem://` value; bind it next to `code_url` |
| `cluster_name` | the SkyPilot cluster, for the teardown target |

## Limits

- SLURM only. The node's address is read from `/etc/hosts` (then `getent`), skipping
  loopback entries, so the consumer must be able to reach compute nodes on that
  address.
- Python programs only (upstream's API).
