# Vendored: gb_steps_post_training

The `gb_steps_post_training/distillation/` package under this directory is copied from
[`github.com/laminair/gb-steps-distillation`](https://github.com/laminair/gb-steps-distillation)
at commit `a5d59bc45524a8d75706e20d44ae1a254f273f23`, imported on 2026-10-21. It differs
from that commit in these ways, and in no other:

- **Formatting.** Every file is reformatted with `black` and `isort`, which CI enforces
  repo-wide. To compare against upstream, format both sides the same way first.
- **Local patches** in `custom_gold_config.py`, `custom_gold_trainer.py` and `masking.py`,
  described below: the two on-policy study patches, the ULD base-path fix, the crop for a
  teacher that reuses the student's input, the ULD alignment guard, check-config's
  `last_message_only` rule, the hybrid loss's EOS mapping, the sampled-OPD loss's
  lmbda at every step (#793), the same rule for the hybrid loss's sampled-OPD term
  (#803), the teacher's turn-suffix tail, the evaluation pass's isolation from the
  training log line (#810), and the default-CUDA-stream restore with the non-finite
  gradient guard (#869).

## Licence

The copyright holder of `gb-steps-distillation` contributes the code imported at
`a5d59bc4` to this repository under Apache-2.0, this repository's licence, so the copy
here is properly licensed. Files that carry another project's notice keep it: the
trainer files ported from the HuggingFace Team carry their notice plus a
`PORTED, not authored here` note naming this import, and `liger_losses.py` notes its
use of Liger-Kernel (BSD-2-Clause) in its header.

This is a one-time import, not a git subtree or submodule, and there is no sync mechanism
to the external repo. A trainer fix lands as a direct edit here, like any other
granite.build code; it is not re-pulled from `gb-steps-distillation`. Re-importing a later
upstream commit, if ever needed, is a deliberate, separate change.

## How the steps get it

Both shared images (`steps/train/distill/images/{gpu,cpu}/Dockerfile`, built by
`steps/train/distill/Makefile`) COPY this package to `$DISTILL_HOME/src`
(`/opt/distill/src`) and put it on `PYTHONPATH`. Nothing is cloned or mounted at job
launch: the trainer a build ran is exactly what the step's pinned image tag contains.
Changing anything here therefore means rebuilding the images and repinning their tags in
the step templates.

## History: CE anchor + entropy guard (folded in, then removed)

PR 540 folded a local patch into `custom_gold_config.py` and `custom_gold_trainer.py` that
added `ce_coef` (an additive cross-entropy anchor), `log_student_entropy` and the
`entropy_guard_*` fields (an entropy-collapse guard). #664 removed it again: a CE sweep at
four coefficients was monotone-bad on capability, the entropy collapse the guard watched
for turned out to be harmless (the real defect was the export dropping `rope_theta`), and
every recipe already ran both at zero. With them gone the trainer computes the upstream
loss, as it did with the fields at their defaults.

## Local patches folded in: linear lmbda schedule, on-policy study

Two more patches, folded in on 2026-11-09 from the on-policy study's branch
(`epic-61-onpolicy-followup`, `steps/distill/gold/skypilot/patches/`), where a recipe
applied them to its own checkout of the trainer. Applied in order on top of a5d59bc4 they
produce commit `00edb0db1978c385e1469361f8bcb9293b396222` in that patched checkout; the
files here match it apart from formatting.

- **`lmbda_linear_schedule.diff`** (2026-10-05). At a5d59bc4 the `linear` branch of
  `_get_current_lmbda` sat after the `return` of `_draw_on_policy`, so it was unreachable:
  with `lmbda_schedule: linear` the method returned `None` and `draw_on_policy` raised
  `TypeError` at the first training step. The branch is moved back, unchanged; the
  `constant` path is untouched. Upstream HEAD `59c36a2` has the same defect.
- **`onpolicy_study.diff`** (2026-10-11). Four `CustomGOLDConfig` fields, each defaulting
  to the behaviour without them:
  - `lmbda_ramp_start_step`, `lmbda_ramp_steps` -- the linear schedule ramps from
    `lmbda_ramp_start_step` for `lmbda_ramp_steps` steps (0 = until `max_steps`), so a run
    can ramp over part of its length, or a resumed run over its own steps.
  - `min_completion_length` -- a generation floor, sent as `{"min_tokens": N}` in every
    vLLM server request's `generation_kwargs` (and as `SamplingParams.min_tokens` in
    colocate mode). 0 sends nothing.
  - `stop_at_step` -- save and stop at a fixed step without changing `max_steps`, and with
    it the LR schedule's shape.

`steps/train/distill/logit-distill/skypilot/test/test_vendored_lmbda.py` runs these methods
from the source text against stubs, since the module's torch/trl imports are not in the
granite.build venv.

## Local fix: the sampled-OPD loss needs lmbda 1.0 at every step (#793)

`CustomGOLDConfig.__post_init__` refused `use_sampled_opd_loss` unless `lmbda == 1.0`.
Under the restored linear schedule, `lmbda` is the ramp's end value, so a ramp from
`lmbda_init: 0.0` to `lmbda: 1.0` passed. Every step before the ramp's end drew corpus
batches when the draw missed, and the loss's branch in `compute_loss` does not read
`inputs["on_policy"]`, so it scored corpus tokens the student never sampled. The rule is
now `lmbda` 1.0 at every step: a constant schedule, or a linear one that does not move
(`lmbda_init` equal to `lmbda`), as `render_gold_config.py` and
the distill recipe also require. `test_vendored_lmbda.py` checks it against the real
dataclass where trl is installed (the GPU image's `make test-in-image`).

## Local fix: the hybrid ULD loss's sampled-OPD term needs lmbda 1.0 at every step (#803)

The hybrid ULD loss's sampled-OPD term (`uld_hybrid_sampled_opd_weight` > 0) is the same
policy gradient on the sampled token and had the same gap as #793: `CustomULDLoss` takes no
`on_policy` argument and a corpus step carries no `vllm_logprobs`, so on a training step the
lmbda draw missed the term was computed on corpus tokens, unweighted. `CustomGOLDConfig` now
applies #793's rule to it (`lmbda` 1.0 at every step), and also refuses a positive weight
without `use_uld_loss` and `uld_use_hybrid_loss`. At lmbda 1.0 the draw always generates, so
no training step draws a corpus batch. Evaluation batches (trl's `prediction_step`, corpus
rows) still run the term under `no_grad`, so only the logged eval loss sees it. No step or
recipe key reaches the term (`render_gold_config.py` has no flag for it), so only a
hand-written gold config could set it. `TestHybridSampledOpdHasNoOnPolicyGate` in
`test_loss_numerics.py` is a tripwire that the loss itself has no gate;
`test_distill_recipe.py` runs the config's real `__post_init__` without trl for both rules.

## Local fix: an evaluation pass does not leak into the next training log line (#810)

trl's evaluation (`prediction_step`) calls `compute_loss`, and `CustomGOLDTrainer.compute_loss`
added to the accumulators `log()` reads and resets on a training line with no
`model.training` guard. `log()` skips them when evaluating, so the next training line averaged
the evaluation batches in (CPU repro: `sampled_opd_loss` -12.8612 against a training batch's
-11.4462). trl's `GOLDTrainer` keeps the modes apart with `self._metrics[mode]`, averaged and
cleared in `log()`. Here, in `compute_loss`: `_hidden_loss_*`, `_is_stats_*`,
`_uld_relaxed_boundaries` and the `_matched_*` / `_unmatched_*` / `_sampled_opd_*` sums
accumulate only when training, and an evaluation batch's matched, unmatched and sampled-OPD
values go to `self._metrics["eval"]` (logged as `eval_matched_loss`, `eval_unmatched_loss`,
`eval_sampled_opd_loss`, new keys). The counters inside `CustomULDLoss` (reward, group-type,
batch-norm and IS statistics, `_alignment_total`/`_truncated`, the `_uld_*` work counters, the
reward HTML buffer) are written where the mode is not known, so `compute_loss` snapshots
them before an evaluation call and restores them after (`CustomULDLoss._TRAIN_LOG_STATS`).
`ULDAlignmentGuard`'s counters are not in that list: its `on_evaluate` resets only
`_alignment_rows` and `_alignment_unaligned`, and `_alignment_unpredictable` deliberately
survives, so the guard refuses an evaluated position-0 completion at the next step. The
`eval_*` values are rank-local; `log()`'s eval branch averages them over ranks with one
fixed-length sum/count all-reduce (gated on the config only, so every rank makes the call).
A new accumulator that `log()` resets must join the list. What the tests check, and no more:
`test_eval_log_isolation.py` fails if an evaluation moves any numeric attribute (or number in
a flat dict attribute) of the trainer or the loss in the three configurations it runs;
`test_log_accumulator_sites.py` fails if `CustomULDLoss` writes an attribute after `__init__`
that is neither in the list nor named there as exempt, or if `compute_loss` writes `self.*`
outside `if self.model.training`. Neither catches an accumulator that is not numeric or not
reached by those configurations, and the cross-rank average is tested with a simulated second
rank in `test_eval_log_isolation.py` and, separately, with two real gloo ranks. Training lines
on a run with no evaluation are unchanged.

Two limits of trl's `log()` remain. With a dict `eval_dataset`, every dataset's line carries
the unprefixed `eval_matched_loss` etc. (trl hard-codes the `eval_` prefix, not the dataset
name), so the dict `evaluate()` returns keeps only the last dataset's value; the values on
each log line are right. And `predict()` does not call `log()`, so values from a `predict()`
call stay in `_metrics["eval"]` and are averaged into the next `evaluate()`. Nothing in the
repo calls `predict()`.

## Local fix: the default CUDA stream is restored after vLLM switches it, and a non-finite gradient refuses the step (#869)

With `use_vllm` in server mode, trl's `VLLMClient.init_communicator` builds the trainer
side of the weight-transfer group through vLLM's `PyNcclCommunicator`, whose `_init_comm`
-- and every collective run with `stream=None` -- calls vLLM's `current_stream()`
(`vllm/utils/torch_utils.py`). On first use per thread that creates a dedicated CUDA
stream, switches the thread to it through `torch.cuda.set_stream` (vLLM's patched alias,
which also records the stream in a thread-local), and nothing switches back. The
trainer's forward and backward then run on vLLM's stream, while DeepSpeed ZeRO-3 orders
its gradient bucket copy and reduce-scatter against `default_stream()` only
(`deepspeed/runtime/zero/stage3.py`, `__add_grad_to_ipg_bucket`): the copy races the
backward, reads unwritten bf16 memory, and the gradient comes out non-finite, which AdamW
turns into NaN weights even at learning rate 0. This is why every `use_vllm` run had a
step-1 grad_norm of sqrt(2) or 1e37+ where the same run without `use_vllm` had the
deterministic 6.34, and why the runs then reported loss exactly 0 forever (issue #869;
the same leak re-enters through the packed NCCL broadcast of a weight sync).

`_restore_default_cuda_stream(where)` puts the default stream back on the current device,
through the same patched alias so vLLM's thread-local agrees; a no-op without CUDA and
when the default stream is already current, so every rank may call it, and safe in
colocate mode (vLLM's engine core runs on its own threads and enters the streams it
needs per operation). Called from three places: right after `CustomGOLDTrainer.__init__`'s
`super().__init__` (which built trl's `VLLMGeneration` and called `init_communicator`),
at the end of `_init_multi_server_vllm_clients` (the multi-server block moved out of
`__init__` unchanged, so the extra clients' `init_communicator` calls are covered and
testable), and after every `vllm_generation.sync_weights()` in `_move_model_to_vllm`.
Logs once per process and site, at info level, when it actually restored.

`_get_grad_norm(model, grad_norm=None)` is overridden to raise `FloatingPointError` when
the norm transformers hands it is not finite: transformers (5.20.2, `Trainer._run_epoch`)
calls it after clipping and before `optimizer.step()` on every rank, and with DeepSpeed
the value is the engine's global all-reduced norm, so every rank raises together and no
rank hangs in the step collectives. A value that cannot be read as a float -- `None`,
which `get_global_grad_norm()` returns when DeepSpeed's own clipping is off -- passes
through untouched. `test_vllm_stream_and_grad_guard.py` lifts the helper, the guard and
the call sites out of this source and runs them against stubs (so it runs without the
torch/trl stack), and drives the real CPU trainer for the wiring: a poisoned-gradient run
fails at step 1 with the weights unstepped.

## Local port: trl 0.26.2 -> 1.18.2 (#676)

The trainer was written against trl 0.26.2's `GOLDTrainer`; the image now runs trl 1.18.2,
vLLM 0.33.0 and transformers 5.20.2. The port keeps this trainer's behaviour where trl's
changed, and uses trl's machinery where it does the same job:

- Data path (decision D-1): `_prepare_inputs`, `get_train_dataloader`,
  `_get_train_sampler` and `get_batch_samples` skip `GOLDTrainer`'s (which buffer one
  generation per gradient-accumulation window behind a `RepeatSampler`) and return to the
  Trainer's, so lambda is still drawn per micro-step and `group_by_length` and
  `overlap_generation` keep working.
- vLLM: generation and weight sync go through trl's `VLLMGeneration` (`generate`,
  `sync_weights`), with this trainer's sampling settings set on it once; weight sync runs
  from a callback, as trl 0.26.2's `GOLDVLLMSyncCallback` did. `MultiVLLMClient` fans both
  out over several servers.
- Prompts go to vLLM as the trainer's token IDs (D-5); logprobs are read as trl reads them,
  the sampled token's at index 0 of the top-k structure (D-2/D-4); a NaN logprob (None from
  trl's client) masks the token out of importance sampling (D-3).
- The non-hybrid ULD path (`CustomULDLoss._compute_base_distillation_loss`) and the
  probability merge (`_merge_probabilities_with_alignment_groups`) are trl 0.26.2's: the
  merge vendored unchanged (D-7: bit-identical numerics), the base path with the local fix
  below. trl 1.x's base path needs byte offsets this trainer does not pass, and its
  "observed" merge is unnormalised and needs `token_ids`.
- `CustomULDLoss._compute_distillation_loss` accepts trl 1.x's byte-offset keywords and
  ignores them (it aligns from token IDs).

`steps/train/distill/logit-distill/skypilot/test/test_trl1_port.py` pins each of these.

## Local fix: the ULD base path

`CustomULDLoss._compute_base_distillation_loss`, the path `loss_arm: uld` runs, is trl
0.26.2's non-hybrid `ULDLoss._compute_distillation_loss` with two fixes, both described in
its docstring and pinned in
`steps/train/distill/logit-distill/skypilot/test/test_loss_numerics.py`:

- TRL read the logits AT each completion position, one late: logits[t] predicts token
  t + 1, and nothing upstream shifts them. It now reads start-1, as the hybrid path and
  the JSD path do. trl 1.18.2 has the same default, `uld_token_merge_strategy="observed"`
  (its opt-in `"bayesian"` strategy shifts).
- A row whose alignment yields no groups reached the merge, which then returned the
  probabilities unmerged, so the L1 compared positions that were never paired: a shape
  `RuntimeError` when the completions differ in length, except when one side has a single
  position, which `F.l1_loss` broadcasts against every position of the other with only a
  `UserWarning`; and a distance between unaligned positions when they have the same
  length. Such a row now contributes no loss, as on the hybrid path, and is counted.

One branch is removed rather than fixed: TRL's loop also called the hybrid loss per row
when `use_hybrid_loss` and a vocabulary mapping were set. `_compute_distillation_loss`
dispatches exactly that case to the hybrid path, so the branch was unreachable here.

Because it reads start-1, a completion that starts at position 0 would have no predictor
and would slice from the end of the row. Both ULD paths now skip such a row and count it
(`CustomULDLoss._unpredictable_start`; on the hybrid path before every start-1 read), and
`ULDAlignmentGuard` refuses it at the optimizer step on every rank (below). A raise in the
loss would be one rank's alone, and the other ranks would wait in backward's collective
until the NCCL timeout.
The layouts the logit-distill step builds never put a completion there: the collator's spans
start after the response template or the prompt, and the single-region teacher crop keeps
`teacher_prompt_length - 1`.

## Local fix: the crop for a teacher that reuses the student's input

With `uld_reuse_student_input` (a debugging mode the step cannot reach), the teacher's
`input_ids` and labels are the student's, and `teacher_prompt_length` was
`inputs["prompts"].shape[1]`, the batch's longest prompt. The collator left-pads, so the rows
end together and, at a batch larger than 1, a row with a shorter prompt and a longer
completion starts its completion before that column: the crop cut into it, the teacher lost
its first tokens, and its labels started at position 0. With `last_message_only=false`, which
the mode is exempt from, the collator labels every assistant turn while `prompts` is everything
before the last one, so even a batch of 1 lost the earlier turns from the teacher. The mis-crop
came with the import.
`teacher_prompt_length` is now the first column any row labels, and at least 1
(`earliest_completion_column`), so every row's completion is kept whole with the logit
before it. The crop is exactly as wide as a contiguous per-row crop padded to one width: for
rows that end together, both are the longest completion plus one.

The mode's tokenizer check read `CustomULDLoss.jaccard`. That attribute is set only when the
hybrid loss builds trl's vocabulary mapping, so without `uld_use_hybrid_loss` the trainer
raised `AttributeError` at init (#785). The check now compares the two vocabularies itself.
It requires them to be equal, the same id for every token, because the teacher reads the
student's token ids as its own. A Jaccard index of 1.0 over the token strings, the old
check, also passed a teacher whose ids differ. `vocab_jaccard` computes the index, for the
message and for the hybrid loss's report, from the two vocabularies.

## Local addition: refusing a ULD run that trains on nothing

Skipping an unaligned row is right for the rare row and silent when the two renders
disagree systematically: every row is skipped, the loss and the gradient are exactly zero,
and the run checkpoints and reports success. So both ULD paths count, rank-locally, every
row (region, on the hybrid path) that reaches alignment (`CustomULDLoss._alignment_rows`)
and every one that yields no groups (`_alignment_unaligned`; the hybrid path's skip now
increments it too), and `ULDAlignmentGuard` in `custom_gold_trainer.py`, run by
`_ULDAlignmentGuardCallback` at `on_pre_optimizer_step` on every rank, drains them at each
optimizer step and sums them over ranks. It raises `RuntimeError`:

- when any row of a step, on any rank, was skipped for a completion at position 0
  (`_alignment_unpredictable`, reduced in the same all-reduce as the other two counts);
  always on, whatever the threshold. An evaluated row counts towards the next step, and
  one evaluated after the last step is reduced and refused at train end (`on_train_end`);
- when every row of a step, across all ranks, was unaligned; always on;
- when more than `uld_max_unaligned_fraction` (default 0.5; 1.0 turns it off) of the rows
  in a window of `uld_unaligned_window_steps` optimizer steps (default 0 = `logging_steps`)
  were unaligned; the final, partial window is judged at train end (`on_train_end`). Both
  are new `CustomGOLDConfig` fields.

The guard is the runtime backstop. The known systematic cause, `last_message_only=false`
under the single-region ULD teacher, is refused before training: the logit-distill step's
renderer requires `last_message_only: true` for `loss_arm: uld` and, for that arm alone,
emits it off-policy (`render_gold_config.py`, outside this package). `CustomGOLDConfig.__post_init__`
refuses `use_uld_loss` without `last_message_only=true` too, for a config that bypasses the
renderer, as it already did for `use_sampled_opd_loss`. It exempts the three modes that do not
pair the collator's labels with the last-turn teacher: `uld_per_turn_regions` (which requires
false), `uld_reuse_student_input`, and `uld_rebuild_student_input_with_teacher_template`, which
rebuilds the student's input and labels from the teacher's (prompt, last-turn completion) texts.

Every log line carries three new keys, the counts since the previous line summed over
ranks: `train/alignment_rows`, `train/alignment_unaligned_rows` and
`train/alignment_unaligned_rate`. They are identical on every rank.

## Local fix: check-config's `last_message_only` rule

`masking.check_config` (`masking.py check-config`) reported `last_message_only: true` as a
problem on every gold config, because it bypasses the response_template scan that
masking.json describes. For the two arms whose `render_gold_config.py` LOSS_ARMS entry
requires it, `uld` and `sampled_opd`, that inverted the renderer's rule. It now follows that
rule: for those arms, true is the contract and false or unset is the problem. The arms are
recognised from `loss_arm` or from the switch they render (`use_uld_loss`,
`use_sampled_opd_loss`). The `use_uld_loss` switch, which is what reaches `CustomGOLDConfig`,
takes the same three ULD exemptions: in an exempt mode either value is sound, and `true` is
not reported as the scan bypass, since `CustomGOLDConfig` accepts it; `uld_per_turn_regions`
with `true` is a problem, since `CustomGOLDConfig` refuses it. A named `loss_arm: uld` takes
none: the logit-distill step passes no `uld_*` key to its renderer, which has no `uld_*`
option, so such a mode is dropped and reported as a problem, and the renderer refuses the arm
without `true` in every case.

check-config takes the config's form explicitly (`check_config(..., form=)`, `masking.py
check-config --form trainer|step`, default `trainer`):
- A gold config gold.py reads (the renderer's output, or one written by hand) is read as
  gold.py's `TrlParser` reads a YAML config: a string through transformers'
  `string_to_bool`, any other value by its truth. A `loss_arm` key in one is a problem,
  since `TrlParser` refuses a key that is not a `CustomGOLDConfig` field.
- A step's gold_config block is read as `render_gold_config.py`'s `_bool` reads its
  rendered command line (`loss_arm` defaults to the template's `""`).
- Each of `last_message_only`, the two switches and the three ULD modes is read with that
  rule, so `"true"` and `1` satisfy a rule, and a value the parser refuses is a problem.
- In a step block, `use_uld_loss` and every `uld_*` key are dropped by the template, so
  the trainer's default applies. Each is reported as having no effect unless its value is
  null or `CustomGOLDConfig`'s default for the field: a boolean default by either parser's
  reading (`"f"` and `"off"` are false), a number by its value (`0`, `0.0` and `"0.0"` are
  0.0). The defaults are a table in masking.py (`_DROPPED_KEY_DEFAULTS`), so check-config
  needs no trl; a test compares it with the dataclass, trl's `GOLDConfig` fields included,
  where trl is installed (the GPU image's `make test-in-image`). A `uld_*` key that is not a
  field has no default and is reported for any value but null. (`use_uld_loss` and the
  modes are reported as the run starting without them, the others as no effect.)
- A step block's present value is read as the template renders it, unquoted: null becomes
  "None" and an empty value becomes nothing, and the renderer refuses both.
- A step block's `loss_arm` is passed quoted, as written, and the renderer compares it
  exactly, so a value that is not one of its `LOSS_ARMS` keys (or `""`) is reported as the
  renderer's refusal: `" uld"`, `"Uld"` and `"ULD"` included. It is not normalised (the
  distill recipe trims and lowercases `LOSS_ARM`, but a step block goes to the renderer as
  it is). The list is a table in masking.py (`_STEP_LOSS_ARMS`), kept equal to `LOSS_ARMS`
  by a test that CI runs (`test/recipes/distill/test_distill_recipe.py`). An arm the renderer
  refuses outright (`adaptive_kld`; its `REJECTED_LOSS_ARMS`, kept equal by the same test)
  is reported with the reason the renderer states, not as one more unknown value.
- A step block's `vllm_num_servers` is read as the template renders it, unquoted, and as
  argparse's `int` parses it: null, `""`, `true`, `1.5` and `"1.0"` are reported as the
  renderer's refusal. So is a negative value: the renderer refuses it in `build_config`,
  before anything that reads it as off-policy, because the step's template still
  subtracts it from the node count (`accelerate` would wait at rendezvous for a machine
  that never joins, and the inflated resume world size would move complete checkpoints
  aside as incomplete), so it is never described as off-policy (vllm_num_servers 0). When
  the renderer would refuse the block (this, or an unknown `loss_arm`), no scan-bypass or
  no-effect report is made for `last_message_only`: it is neither emitted nor dropped. A
  requiring arm's `last_message_only` problem is still reported.
- A step block's `last_message_only` is dropped off-policy except for `loss_arm: uld`
  (the renderer's `_ONLINE_ONLY`), so `true` there is not the scan bypass: the run scans as
  masking.json describes. It is reported as a setting with no effect instead, like a
  dropped `uld_*` key.

Every scanning arm (one whose `LOSS_ARMS` entry does not require `last_message_only`)
keeps the old report (the scan bypass) when the step block is on-policy (`vllm_num_servers`
above 0); off-policy it gets the no-effect report above. check-config reads no lmbda key:
the lmbda rules are `CustomGOLDConfig`'s, `render_gold_config.py`'s and the distill
recipe's.
`steps/train/distill/logit-distill/skypilot/test/test_masking_check_config.py` pins both
directions against the renderer's table, both readers against the real parsers, every ULD
form, mode and `last_message_only` value (booleans, `"true"`, `"false"`, 1, 0) against what
the step, the renderer, `TrlParser` and `CustomGOLDConfig` do with it, and every switch
value in both forms against its parser.

## Local changes: student-sft's renderer and its test

`steps/train/distill/student-sft/skypilot/src/render_sft_config.py` and
`.../test/test_render_sft_config.py` began as ports of the upstream `distill-sft` step and are
now edited here (change them here; they are not re-synced from upstream). The local changes:

- **Names.** Docstrings and messages use this repository's step names (`student-sft`,
  `logit-distill`, `tokenizer-align`, `teacher-logits`).
- **Tracking (#752).** A `--tracking-tool` argument, passed through to the config as
  `tracking_tool`.
- **`report_to` in `extra_config_yaml`.** Only `tensorboard` (or `[tensorboard]`) passes
  through; `none`, `[none]` and `[]` are accepted and normalized to `[]`; anything else (`all`,
  `wandb`, `[clearml, tensorboard]`) is refused, because the tracking block chooses the tool.
  Tests for each form are in `test_render_sft_config.py`.
- **Parity tests** that compare this renderer with `logit-distill`'s `render_gold_config.py`
  and the vendored `sft.py` instead of with upstream.

## Local fix: the hybrid loss's EOS mapping keeps the vocabularies' entry

`CustomULDLoss._initialize_vocabulary_mapping` adds the teacher's EOS -> the student's EOS
to trl's hybrid-loss mapping (every token the two vocabularies share, onto the student's
id for it), so the matched block compares the two EOS columns. It used to overwrite trl's
entry for the teacher's EOS unless that entry already pointed at the student's EOS id.
With equal vocabularies and different EOS ids (a base student and an instruct teacher of
one family, `<|endoftext|>` and `<|im_end|>`), that paired the teacher's `<|im_end|>`
column with the student's `<|endoftext|>`: the student's `<|endoftext|>` column was matched
twice and its `<|im_end|>` column not at all. The entry is now added only when the
teacher's EOS has none, that is, when its token is absent from the student's vocabulary.
Pairs whose teacher EOS token is absent from the student's vocabulary are unchanged. Pairs
whose vocabularies differ but both contain it changed too: student `["</s>", "a",
"<|im_end|>", "b"]` (EOS 0) with teacher `["a", "b", "<|im_end|>"]` (EOS 2) mapped 2 -> 0
and now maps 2 -> 2. Hybrid-loss values for affected pairs differ from earlier runs.
`TestHybridEosMapping` in `test_loss_numerics.py` pins these cases; it needs trl, so it runs
in the GPU image (`make test-in-image`). Only the hybrid loss
(`uld_use_hybrid_loss`) reads the mapping, and the logit-distill step does not render it.

## Local fix: the teacher keeps the turn suffix a base student's region ends with

In `compute_loss`, the single-region teacher render strips the template's turn suffix
(`<|im_end|>\n` for Qwen) from the completion, and the teacher's own EOS is appended in its
place when the student's row ends with the student's EOS. The student side cuts a row after
its last EOS token in `tokenize_with_original_text`. When the student's EOS is not the
turn-end token (Qwen2.5 base, EOS `<|endoftext|>`, with an instruct teacher), there is no
such token in the row: nothing is cut, `append_eos` is false, and the collator labels
`<|im_end|>` and the newline. The student's region then ended two tokens past the teacher's.
`_build_alignment_groups_from_ids` left them unconsumed, counted the row in
`_alignment_truncated`, and no ULD term covered them, so the stop position was unsupervised.
The row still had groups, so `ULDAlignmentGuard` (which counts only rows with none) did not
see it; only `train/alignment_truncation_rate` rose. The new `_strip_teacher_turn_suffix`
keeps the suffix when the row does not end in the student's EOS and the decoded labelled
student region ends with it. Rows ending in the student's EOS, rows cut short by
`max_length` (including an on-policy completion cut right after a generated suffix, which
keeps one copy), and pairs whose student EOS is the turn-end token are unchanged.

Scope: a base student and a teacher with the same newline-terminated turn-suffix text
(ChatML-style). Pairs whose suffixes differ (the suffix is only the teacher's EOS, or one
suffix is a prefix of the other) are not fixed and still show in
`train/alignment_truncation_rate`. `uld_per_turn_regions` (`teacher_turn_segments`) does not
reach the helper. Tests: `TestTeacherTurnSuffixTail` in `test_loss_numerics.py` covers the
helper's decision with a stub tokenizer (including the row index, the `append_eos` flag, a
suffix mid-region, and `skip_special_tokens`) and the alignment shapes; two tests in
`test_uld_guard_wiring.py` run the real `compute_loss` with a base-like student on a batch of
a complete row and a row cut by `max_length`, and on an on-policy row cut after a generated
suffix. They need trl, so they run in the GPU image (`make test-in-image`).

## A second copy elsewhere

`steps/aux/hf-export/skypilot/src/hf_export_state/` carries its own copies of
`step_state.py`, `export_state.py` and `tokenizer_identity.py`, so that generic step depends
on nothing in this collection. Both copies must keep writing and reading the same
`.step-done.json` marker: change the marker format in both places, together.
`steps/aux/hf-export/skypilot/test/test_step_template.py::TestResumeCompatibility` fails if
the schema or marker name drift apart.
