# rm-server

Serves a sequence-classification reward model over HTTP as a long-lived SERVICE
target, and publishes its URL so another target can reach it. Its consumer is the
`openinstruct-rl` trainer: bind this step's `rm_url` and `rm_token_file` to the
trainer's inputs of the same names, and the `general_rm` / `general_identity_rm`
verifiers score each rollout through it.

The step runs on SkyPilot over SLURM, on one GPU, from the `openinstruct-rl` image.

## The API

| Method | Path | Body | Answer |
|---|---|---|---|
| GET | `/health` | | `{"status": "ok", "model": "<dir>"}` |
| POST | `/get_scores` | `{"chats": [[{"role": ..., "content": ...}, ...], ...]}` | `{"scores": [<float>, ...]}`, one per chat |

Each chat is the full conversation, ending with the assistant reply to score. It is
formatted with the reward model's own chat template, cut from the left to
`max_length` tokens (so the reply is kept), and scored with the model's single
logit. A malformed body is refused with 400; a non-finite score with 500.

Every request but `GET /health` must carry `Authorization: Bearer <token>`; any
other is refused with 401. The step writes a fresh random token at each start to a
`0600` file, `rm-server.token`, in `token_dir` (default: the run's workdir on the
environment's shared storage), and publishes the file's path, never the token, as
`rm_token_file`. The file is removed when the server ends. A consumer reads the
token from that file, so it must run as the same user on a node that sees that
storage.

## The reward model

`model` must be a Hugging Face directory (or an `hf://` model, which an hfpull step
stages) holding:

- a `config.json` for an `AutoModelForSequenceClassification` with **one** label;
- a tokenizer with a chat template.

The head scores the last token of each chat. When the tokenizer has no pad token,
or pads with EOS, padding would be mistaken for a chat's own trailing EOS, so the
server scores one chat per forward pass instead (`batch_size` is then 1, and the log
says so). A tokenizer with its own pad token is scored in batches.

Public examples: `Skywork/Skywork-Reward-V2-Qwen3-0.6B` (used by the step's build
test), and the larger members of that family.

## Example

```yaml
targets:
  rm-server:
    environment_uri: space://home/environments/skypilot-slurm
    inputs:
      model:
        uri: hf:///Skywork/Skywork-Reward-V2-Qwen3-0.6B
    outputs:
      # mem://, not env://: env:// would turn http://host:port into a path.
      rm_url:
        uri: "mem://my-run-rm-url"
      rm_token_file:
        uri: "mem://my-run-rm-token-file"
      cluster_name:
        uri: "mem://my-run-rm-cluster"
    steps:
      - step_uri: space://steps/serve/rm-server
        config:
          launcher_config:
            resources:
              accelerators: "{{ environment.variables.GPU_TYPE }}:1"
          rm_server_config:
            max_lifetime_seconds: 172800

  train:
    inputs:
      rm_url:
        binding: rm-server.rm_url
      rm_token_file:
        binding: rm-server.rm_token_file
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
      rm_cluster:
        binding: rm-server.cluster_name
    steps:
      - step_uri: space://steps/skypilot-teardown
        config:
          teardown_config:
            cluster_names:
              - "{{ bindings.rm_cluster.binding.state }}"
```

A consumer reads the URL as `{{ bindings.<input>.binding.state }}`. It cannot dispatch
before the binding resolves, and the step publishes it only after `/health` answers,
so the dependency graph is the readiness gate.

## Ending the server

A SERVICE holds its allocation until something ends it. Plan the end:

- **The teardown target** (above) is the normal end. Gate it on the consumer's
  output, and it downs the server's cluster once the consumer succeeds; the server
  target then ends SUCCESS.
- **`max_lifetime_seconds`** is the backstop. A teardown gated on the trainer never
  runs when the trainer fails, and nothing else releases the node. Set it above the
  longest run you expect; when it fires, the target fails, saying so.
- **`stop_file`**: a path on storage the consumer also sees. When the file appears
  the server stops and the target fails with the file's contents as the reason. A
  stop file left from an earlier attempt is removed before the URL is published.

Every way the server ends other than the teardown (the cap, the stop file, a signal,
a crash) fails the target, so a dead server is never recorded as a success that a
retried consumer would then try to reach.

## Configuration

`rm_server_config`:

| Key | Default | Meaning |
|---|---|---|
| `port` | `8000` | The port the server listens on. |
| `batch_size` | `8` | Chats per forward pass (1 when the tokenizer pads with EOS; see above). |
| `max_length` | `4096` | Tokens per chat; longer chats are cut from the left. |
| `dtype` | `bfloat16` | `bfloat16`, `float16` or `float32`. |
| `health_timeout_seconds` | `1800` | How long to wait for `/health` before failing. |
| `health_poll_seconds` | `10` | How often to try `/health`. |
| `max_lifetime_seconds` | `0` | Release the node after this long once healthy; `0` = no cap. |
| `stop_file` | `""` | Stop when this file appears; empty = off. |
| `stop_poll_seconds` | `30` | How often to look for the stop file. |
| `token_dir` | `""` | An absolute directory, on storage the consumer's node shares, for `rm-server.token`; empty = the run's workdir. |
| `image_id` | the openinstruct-rl image | The image; it must carry `/opt/openinstruct-rl/rm_server.py` with token support (`oi-v0.3.0-7` or later). |

`launcher_config.resources.accelerators` must request the GPU (`"<type>:1"`); the
step refuses to render without one.

## Outputs

| Output | Value |
|---|---|
| `rm_url` | `http://<node address>:<port>`, a `mem://` value |
| `rm_token_file` | the path of the `0600` bearer-token file, a `mem://` value |
| `cluster_name` | the SkyPilot cluster, for the teardown target |

## Limits

- One GPU, one process: requests are scored one batch at a time. A trainer with
  many concurrent rollouts queues on it.
- SLURM only. The node's address is read from `/etc/hosts` (then `getent`), skipping
  loopback entries, so the consumer must be able to reach compute nodes on that
  address.
