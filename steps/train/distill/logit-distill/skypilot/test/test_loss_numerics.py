# SPDX-License-Identifier: Apache-2.0
"""Numeric property tests for the vendored distillation losses.

These need torch (and, for the import, trl), so they skip wherever those are
absent: the repo venv does not ship them, while the GPU image and a dev
checkout with the image's pins do. They exist because config-and-plumbing
tests cannot catch a wrong loss: the ``adaptive_kld`` arm shipped
mathematically wrong for its whole life (per-entry forward/reverse KL
switching whose teacher is not a stationary point — see
``REJECTED_LOSS_ARMS`` in render_gold_config.py) and every suite was green
until these properties were checked.

Properties, from the #540 review:

- non-negative, and zero when the student equals the teacher;
- STATIONARY at the teacher: the gradient of the loss with respect to the
  student logits is ~0 at p == q — the property ``adaptive_kld`` violates;
- reference agreement: beta 0 = forward KL, beta 1 = reverse KL, the mixture
  JSD, the convex KL interpolation, DistiLLM-2's on/off-policy arms, and
  sft.py's top-K forward-KD ``_compute_loss_kd``.

The ULD arm (``CustomULDLoss``, the cross-tokenizer loss) is checked
separately in ``TestULD``: it is a sorted-distribution distance, not a
divergence over one shared vocabulary, so only some of these properties apply
to it, and its point is the EOS-only completion its parent scores at zero.
"""

import dataclasses
import math
import types

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional
pytest.importorskip("trl")  # custom_gold_trainer imports trl at module load

from gb_steps_post_training.distillation import custom_gold_trainer as cgt  # noqa: E402
from gb_steps_post_training.distillation.custom_gold_config import (  # noqa: E402
    CustomGOLDConfig,
)
from gb_steps_post_training.distillation.custom_gold_trainer import (  # noqa: E402
    CustomGOLDTrainer,
    CustomULDLoss,
)
from gb_steps_post_training.distillation.sft import CustomSFTTrainer  # noqa: E402
from trl.experimental.gold.gold_trainer import ULDLoss  # noqa: E402

# float64 throughout: the properties assert against tight tolerances, and the
# stationarity check in particular is meaningless in float32.
DTYPE = torch.float64

JSD = CustomGOLDTrainer.generalized_jsd_loss
D2 = CustomGOLDTrainer.distillm2_loss


def _logits(batch=4, seq=6, vocab=11, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, seq, vocab, generator=g, dtype=DTYPE)


def _stationarity_gap(loss_fn, **kwargs):
    """|d loss / d student logits| at p == q, max over all logits."""
    teacher = _logits(seed=1)
    student = teacher.clone().requires_grad_(True)
    loss = loss_fn(student, teacher, **kwargs)
    loss.backward()
    return student.grad.abs().max().item()


class TestNonnegativityAndMatch:
    @pytest.mark.parametrize("beta", [0.0, 0.3, 0.5, 0.8, 1.0])
    @pytest.mark.parametrize("temperature", [1.0, 2.0])
    def test_jsd_is_nonnegative(self, beta, temperature):
        loss = JSD(_logits(seed=2), _logits(seed=3), beta=beta, temperature=temperature)
        assert loss.item() >= -1e-9

    @pytest.mark.parametrize("beta", [0.0, 0.3, 0.5, 0.8, 1.0])
    def test_jsd_is_zero_when_the_student_equals_the_teacher(self, beta):
        t = _logits(seed=4)
        assert JSD(t.clone(), t, beta=beta).item() == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize("on_policy", [True, False])
    def test_distillm2_is_nonnegative_and_zero_at_match(self, on_policy):
        s, t = _logits(seed=5), _logits(seed=6)
        assert D2(s, t, on_policy=[on_policy] * 4).item() >= -1e-9
        assert D2(t.clone(), t, on_policy=[on_policy] * 4).item() == pytest.approx(
            0.0, abs=1e-9
        )


class TestStationarity:
    """At p == q every divergence here must have zero gradient in the student:
    the teacher is the optimum, so a non-zero gradient keeps training past it
    (the student sharpens its own head indefinitely). That is exactly the
    defect that got adaptive_kld refused."""

    @pytest.mark.parametrize("beta", [0.0, 0.3, 0.5, 0.8, 1.0])
    def test_jsd_is_stationary_at_the_teacher(self, beta):
        assert _stationarity_gap(lambda s, t: JSD(s, t, beta=beta)) < 1e-8

    def test_kl_interpolation_is_stationary_at_the_teacher(self):
        assert (
            _stationarity_gap(
                lambda s, t: JSD(s, t, beta=0.4, use_kl_interpolation=True)
            )
            < 1e-8
        )

    @pytest.mark.parametrize("on_policy", [True, False])
    def test_distillm2_is_stationary_at_the_teacher(self, on_policy):
        assert (
            _stationarity_gap(lambda s, t: D2(s, t, on_policy=[on_policy] * 4)) < 1e-8
        )

    def test_adaptive_kld_is_NOT_stationary_at_the_teacher(self):
        """The property the arm violates, kept as the reason it is refused.
        Random teacher logits keep both head and tail entries in the top-0.5
        mask for most vocabularies, so the per-entry switch is exercised."""
        gap = _stationarity_gap(lambda s, t: JSD(s, t, beta=0.5, use_adaptive_kld=True))
        assert gap > 1e-6, (
            f"adaptive_kld looked stationary (gap {gap:.3e}); if the arm was "
            "fixed upstream to weight whole distributions, re-enable it in "
            "render_gold_config.py and delete this test with the refusal"
        )


class TestReferences:
    """Each arm against the same math written out directly."""

    def test_beta_zero_is_forward_kl(self):
        s, t = _logits(seed=7), _logits(seed=8)
        expected = F.kl_div(
            F.log_softmax(s, dim=-1),
            F.log_softmax(t, dim=-1),
            reduction="batchmean",
            log_target=True,
        )
        assert JSD(s, t, beta=0.0).item() == pytest.approx(expected.item(), abs=1e-10)

    def test_beta_one_is_reverse_kl(self):
        s, t = _logits(seed=7), _logits(seed=8)
        sl, tl = F.log_softmax(s, dim=-1), F.log_softmax(t, dim=-1)
        expected = (torch.exp(sl) * (sl - tl)).sum() / s.size(0)
        assert JSD(s, t, beta=1.0).item() == pytest.approx(expected.item(), abs=1e-10)

    def test_mixture_jsd_matches_reference(self):
        beta = 0.3
        s, t = _logits(seed=9), _logits(seed=10)
        sl, tl = F.log_softmax(s, dim=-1), F.log_softmax(t, dim=-1)
        mixture = torch.logaddexp(sl + math.log(1 - beta), tl + math.log(beta))
        kl_teacher = (torch.exp(tl) * (tl - mixture)).sum() / s.size(0)
        kl_student = (torch.exp(sl) * (sl - mixture)).sum() / s.size(0)
        expected = beta * kl_teacher + (1 - beta) * kl_student
        assert JSD(s, t, beta=beta).item() == pytest.approx(expected.item(), abs=1e-10)

    def test_kl_interpolation_matches_reference(self):
        beta = 0.4
        s, t = _logits(seed=11), _logits(seed=12)
        sl, tl = F.log_softmax(s, dim=-1), F.log_softmax(t, dim=-1)
        fkl = (torch.exp(tl) * (tl - sl)).sum() / s.size(0)
        rkl = (torch.exp(sl) * (sl - tl)).sum() / s.size(0)
        expected = (1 - beta) * fkl + beta * rkl
        assert JSD(s, t, beta=beta, use_kl_interpolation=True).item() == (
            pytest.approx(expected.item(), abs=1e-10)
        )

    def test_distillm2_splits_kl_by_policy_class(self):
        """On-policy rows get reverse KL, off-policy rows forward KL, summed
        over tokens and divided by the token count (the batchmean the
        docstring promises)."""
        s, t = _logits(seed=13), _logits(seed=14)
        on_policy = [True, False, True, False]
        sl, tl = F.log_softmax(s, dim=-1), F.log_softmax(t, dim=-1)
        per_row_rkl = (torch.exp(sl) * (sl - tl)).sum(dim=-1).sum(dim=-1)
        per_row_fkl = (torch.exp(tl) * (tl - sl)).sum(dim=-1).sum(dim=-1)
        n_tokens = s.size(0) * s.size(1)
        expected = (
            per_row_rkl[0] + per_row_rkl[2] + per_row_fkl[1] + per_row_fkl[3]
        ) / n_tokens
        assert D2(s, t, on_policy=on_policy).item() == pytest.approx(
            expected.item(), abs=1e-10
        )

    def test_jsd_labels_mask_positions(self):
        s, t = _logits(batch=2, seed=15), _logits(batch=2, seed=16)
        labels = torch.tensor([[0, 0, -100, 0, -100, -100], [0, -100, -100, 0, 0, 0]])
        masked = JSD(s, t, labels=labels, beta=0.5)
        keep = labels != -100
        s_kept = s.reshape(-1, s.size(-1))[keep.view(-1)]
        t_kept = t.reshape(-1, t.size(-1))[keep.view(-1)]
        sl, tl = F.log_softmax(s_kept, dim=-1), F.log_softmax(t_kept, dim=-1)
        mixture = torch.logaddexp(sl + math.log(0.5), tl + math.log(0.5))
        kl_t = (torch.exp(tl) * (tl - mixture)).sum()
        kl_s = (torch.exp(sl) * (sl - mixture)).sum()
        # with labels the reduction is sum / mask.sum(): a token mean.
        expected = (0.5 * kl_t + 0.5 * kl_s) / keep.sum()
        assert masked.item() == pytest.approx(expected.item(), abs=1e-10)


class TestComputeLossKd:
    """sft.py's top-K forward-KD loss against the same math written directly,
    through a stub trainer and a model whose logits are a known parameter."""

    def test_matches_reference(self):
        B, S, V, K = 2, 5, 13, 4
        g = torch.Generator().manual_seed(0)
        # The model returns [B, S+1, V]; _compute_loss_kd drops the last
        # position (shifted labels), so the reference uses [:, :-1].
        logits = torch.randn(B, S + 1, V, generator=g, dtype=DTYPE)

        class _Model:
            training = True

            def __call__(self, **_kwargs):
                return types.SimpleNamespace(logits=logits)

        model = _Model()
        stub = types.SimpleNamespace(
            model=model,
            _total_train_tokens=0,
            kd_temperature=2.0,
            kd_weight=0.7,
            ce_weight=0.0,
            accelerator=types.SimpleNamespace(
                device=torch.device("cpu"),
                gather_for_metrics=lambda x: x,
            ),
            _metrics={"train": {"mean_token_accuracy": []}, "eval": {}},
            args=types.SimpleNamespace(logging_steps=1000),
        )

        # A top-K teacher that puts all mass on the student's argmax: the
        # renormalized top-K teacher is one-hot there, so the KL reduces to
        # -log softmax(student)[argmax] per token. The teacher tensors arrive
        # already flattened to [N, K] with N the masked token count.
        used = logits[:, :-1, :].reshape(-1, V)  # [N=B*S, V]
        top_idx = used.argmax(dim=-1)  # [N]
        k_idx = torch.zeros(used.size(0), K, dtype=torch.long)
        k_idx[:, 0] = top_idx
        k_lg = torch.full((used.size(0), K), -1e30, dtype=DTYPE)
        k_lg[:, 0] = 0.0  # softmax -> one-hot on the argmax

        inputs = {
            "input_ids": torch.zeros(B, S + 1, dtype=torch.long),
            "attention_mask": torch.ones(B, S + 1, dtype=torch.long),
            "labels": torch.zeros(B, S + 1, dtype=torch.long),
            "teacher_topk_indices": k_idx,
            "teacher_topk_logits": k_lg,
        }
        loss = CustomSFTTrainer._compute_loss_kd(stub, model, inputs)

        T = 2.0
        s_log_probs = F.log_softmax(used / T, dim=-1)
        s_at_argmax = s_log_probs.gather(-1, top_idx.unsqueeze(-1)).squeeze(-1)
        expected_kl = (-s_at_argmax).mean()  # t log t - t log s at one-hot t
        expected = 0.7 * (T * T) * expected_kl
        assert loss.item() == pytest.approx(expected.item(), abs=1e-8)


# --- ULD -----------------------------------------------------------------------------------
#
# What the reference follows. `loss_arm: uld` renders `use_uld_loss: true` and, required by
# the arm, `last_message_only: true` (render_gold_config.py LOSS_ARMS["uld"]); the latter
# shapes the collator's labels, not the loss. So every other ULD knob is a dataclass default:
# use_extended_uld True, uld_use_hybrid_loss False, cross-entropy weight 0, distillation
# weight 1, both temperatures 1. With the hybrid loss off, CustomULDLoss runs
# _compute_base_distillation_loss: TRL's non-hybrid ULD (trl 0.26.2,
# trl/experimental/gold/gold_trainer.py:325-423) with skip_*_eos forced False, its own
# _build_alignment_groups_from_ids (bodies aligned greedily, the two EOS positions appended
# as one final group), and two fixes to TRL (TestULDLogitAlignment, TestULDUnalignedRow).
# Per row:
#
#   1. takes the completion as [first label, first label + label count), and reads the
#      logits one position EARLIER, so probs[k] predicts token k. (TRL reads the logits AT
#      those positions, :367-368, which predict the token after each one.)
#   2. softmaxes each side over its own vocabulary (:371-372);
#   3. merges each alignment group into one distribution: a single position as is, several
#      as the renormalised product of their probabilities (:521-557, via log-sum-softmax);
#   4. sorts each merged distribution descending, zero-pads the narrower vocabulary, and
#      takes the L1 distance summed over groups and vocabulary, divided by the group count
#      (:405-419);
#   5. averages the rows and scales by the distillation weight (:422-423).
#
# The reference below writes the same steps out with the alignment groups spelled out by
# hand, so a regression in the class's grouping is caught rather than reproduced. TRL builds
# the merged tensor with torch.zeros and no dtype (:538), so the loss is float32 whatever the
# logits are; hence the 1e-6 tolerances here rather than the 1e-10 elsewhere in this file.

ULD_TOL = 1e-6

# Student vocabulary (7) and teacher vocabulary (9): different sizes, and different
# segmentations of the same text ("ab" is one student token, "abc" one teacher token).
S_PIECES = ["</s>", "a", "b", "c", "ab", "ca", "<pad>"]
T_PIECES = ["<pad>", "<|eos|>", "a", "b", "c", "abc", "bc", "x", "y"]
S_EOS, T_EOS = 0, 1
S_PAD, T_PAD = 6, 0
IGNORE = -100


class _PieceTokenizer:
    """What the ULD losses read from a tokenizer on the path the step uses: eos_token_id
    (CustomULDLoss.__init__) and decode over each prefix of a completion, which the
    alignment walks to recover every id's text piece. Concatenating pieces is exactly a
    decode for these vocabularies, and it needs no download."""

    def __init__(self, pieces, eos_token_id, special=()):
        self._pieces = pieces
        self.eos_token_id = eos_token_id
        self._special = set(special)

    def decode(
        self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    ):
        """`special` pieces are dropped when skip_special_tokens, as a real tokenizer does."""
        return "".join(
            self._pieces[i]
            for i in ids
            if not (skip_special_tokens and self._pieces[i] in self._special)
        )

    def get_vocab(self):
        return {p: i for i, p in enumerate(self._pieces)}


def _uld_config(**overrides):
    """The step's ULD configuration: every CustomGOLDConfig default, plus the one flag the
    uld arm sets. Read from the dataclass fields rather than by constructing the
    TrainingArguments, which would validate output dirs and devices this test has no use for.
    """
    cfg = {}
    for f in dataclasses.fields(CustomGOLDConfig):
        if f.default is not dataclasses.MISSING:
            cfg[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:
            cfg[f.name] = f.default_factory()
    cfg["use_uld_loss"] = True
    cfg.update(overrides)
    return types.SimpleNamespace(**cfg)


def _custom_uld(**overrides):
    return CustomULDLoss(
        _uld_config(**overrides),
        student_tokenizer=_PieceTokenizer(S_PIECES, S_EOS),
        teacher_tokenizer=_PieceTokenizer(T_PIECES, T_EOS),
    )


def _parent_uld(**overrides):
    return ULDLoss(
        _uld_config(**overrides),
        student_tokenizer=_PieceTokenizer(S_PIECES, S_EOS),
        teacher_tokenizer=_PieceTokenizer(T_PIECES, T_EOS),
    )


def _rows(rows, pad):
    """[(prompt ids, completion ids)] -> right-padded (input_ids, labels), prompt and pad
    unlabelled, the completion (EOS included) labelled with its own ids."""
    width = max(len(p) + len(c) for p, c in rows)
    ids, labels = [], []
    for prompt, completion in rows:
        n_pad = width - len(prompt) - len(completion)
        ids.append(prompt + completion + [pad] * n_pad)
        labels.append([IGNORE] * len(prompt) + completion + [IGNORE] * n_pad)
    return torch.tensor(ids), torch.tensor(labels)


# Two rows. Row 0 is "abcab": student ab|c|ab, teacher abc|a|b, so the greedy alignment
# groups student [0,1] with teacher [0] ("abc") and student [2] with teacher [1,2] ("ab").
# Row 1 is "cab": student ca|b, teacher c|a|b, grouping student [0] with teacher [0,1]
# ("ca") and student [1] with teacher [2] ("b"). Each row then ends with its EOS group.
# Prompt lengths differ by side and by row, so the completions start at different offsets.
S_ROWS = [([1, 2], [4, 3, 4, S_EOS]), ([3, 1, 2], [5, 2, S_EOS])]
T_ROWS = [([7], [5, 2, 3, T_EOS]), ([8, 8], [4, 2, 3, T_EOS])]
S_GROUPS = [[[0, 1], [2], [3]], [[0], [1], [2]]]
T_GROUPS = [[[0], [1, 2], [3]], [[0, 1], [2], [3]]]


def _uld_batch(seed=0):
    s_ids, s_labels = _rows(S_ROWS, S_PAD)
    t_ids, t_labels = _rows(T_ROWS, T_PAD)
    g = torch.Generator().manual_seed(seed)
    s_logits = torch.randn(*s_ids.shape, len(S_PIECES), generator=g, dtype=DTYPE)
    t_logits = torch.randn(*t_ids.shape, len(T_PIECES), generator=g, dtype=DTYPE)
    return dict(
        student_logits=s_logits,
        teacher_logits=t_logits,
        student_labels=s_labels,
        teacher_labels=t_labels,
        student_input_ids=s_ids,
        teacher_input_ids=t_ids,
    )


def _uld_reference(batch, s_groups, t_groups, at_labels=False):
    """Sorted-distribution ULD, written out (see the block comment above for each step).
    `at_labels` reads the logits at the label positions instead, as TRL does."""

    def merged(logits, labels, groups):
        # step 1-2: the logits BEFORE each label (or AT it, for TRL's indexing)
        where = (labels != IGNORE).nonzero().squeeze(-1) - (0 if at_labels else 1)
        probs = F.softmax(logits[where], dim=-1)
        out = []
        for g in groups:  # step 3: renormalised product over the group
            q = probs[g].prod(dim=0)
            out.append(q / q.sum())
        return torch.stack(out)

    row_losses = []
    for i in range(batch["student_logits"].size(0)):
        s = merged(batch["student_logits"][i], batch["student_labels"][i], s_groups[i])
        t = merged(batch["teacher_logits"][i], batch["teacher_labels"][i], t_groups[i])
        width = max(s.size(-1), t.size(-1))  # step 4: sort, zero-pad, L1 per group
        s = F.pad(s.sort(dim=-1, descending=True).values, (0, width - s.size(-1)))
        t = F.pad(t.sort(dim=-1, descending=True).values, (0, width - t.size(-1)))
        row_losses.append((s - t).abs().sum() / len(s_groups[i]))
    return torch.stack(row_losses).mean()  # step 5, at distillation weight 1


class TestULD:
    """CustomULDLoss on the configuration the uld arm renders."""

    def test_the_step_config_takes_the_sorted_path(self):
        """The reference below is the non-hybrid, extended-alignment path at unit weights.
        If a re-vendor changes any of these defaults, the arm computes something else.
        """
        loss = _custom_uld()
        assert loss.use_extended_uld is True
        assert loss.use_hybrid_loss is False and loss._vocab_mapping is None
        assert loss.crossentropy_weight == 0.0
        assert loss.distillation_weight == 1.0
        assert loss.student_temperature == loss.teacher_temperature == 1.0
        assert loss.skip_student_eos is False and loss.skip_teacher_eos is False

    def test_alignment_groups_are_the_hand_derived_ones(self):
        """The class aligns the bodies greedily and appends EOS as its own group."""
        loss = _custom_uld()
        for (_, s_c), (_, t_c), s_g, t_g in zip(S_ROWS, T_ROWS, S_GROUPS, T_GROUPS):
            assert loss._build_alignment_groups_from_ids(s_c, t_c) == (s_g, t_g)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_matches_reference(self, seed):
        batch = _uld_batch(seed)
        expected = _uld_reference(batch, S_GROUPS, T_GROUPS)
        assert _custom_uld()(**batch).item() == pytest.approx(
            expected.item(), abs=ULD_TOL
        )

    @pytest.mark.parametrize("seed", range(5))
    def test_is_nonnegative(self, seed):
        assert _custom_uld()(**_uld_batch(seed)).item() >= 0.0

    def test_is_zero_when_the_student_matches_the_teacher(self):
        """Across two vocabularies "matches" means: the same distribution up to a relabelling
        of tokens, with the teacher's surplus tokens at probability zero. That is the zero
        set of a sorted, zero-padded distance. The text "abc" is a|b|c on both sides, so
        every group is one position and no merge perturbs the probabilities."""
        s_ids, s_labels = _rows([([5], [1, 2, 3, S_EOS])], S_PAD)
        t_ids, t_labels = _rows([([7], [2, 3, 4, T_EOS])], T_PAD)
        g = torch.Generator().manual_seed(3)
        t_logits = torch.randn(1, 5, len(T_PIECES), generator=g, dtype=DTYPE)
        t_logits[..., 7:] = float("-inf")  # the two surplus teacher tokens
        relabel = torch.randperm(
            7, generator=g
        )  # student token k <- teacher token relabel[k]
        s_logits = t_logits[..., relabel].clone()
        batch = dict(
            student_logits=s_logits,
            teacher_logits=t_logits,
            student_labels=s_labels,
            teacher_labels=t_labels,
            student_input_ids=s_ids,
            teacher_input_ids=t_ids,
        )
        assert _custom_uld()(**batch).item() == pytest.approx(0.0, abs=ULD_TOL)
        # and the same pair at an unrelated student is not zero, so the check has teeth.
        batch["student_logits"] = torch.randn(
            1, 5, len(S_PIECES), generator=g, dtype=DTYPE
        )
        assert _custom_uld()(**batch).item() > 1e-3

    @pytest.mark.parametrize("side", ["student", "teacher", "both"])
    def test_is_unchanged_by_a_vocabulary_permutation(self, side):
        """Sorting discards token identity, so relabelling either vocabulary (the logit
        columns; the ids, and so the alignment, unchanged) cannot change the loss."""
        batch = _uld_batch(seed=4)
        before = _custom_uld()(**batch).item()
        g = torch.Generator().manual_seed(5)
        if side in ("student", "both"):
            perm = torch.randperm(len(S_PIECES), generator=g)
            batch["student_logits"] = batch["student_logits"][..., perm]
        if side in ("teacher", "both"):
            perm = torch.randperm(len(T_PIECES), generator=g)
            batch["teacher_logits"] = batch["teacher_logits"][..., perm]
        assert _custom_uld()(**batch).item() == pytest.approx(before, abs=ULD_TOL)


class TestULDEosOnlyCompletion:
    """The bug CustomULDLoss exists for (its docstring): when the completion is only EOS,
    TRL's ULDLoss subtracts the EOS from each answer size (uld_skip_*_eos default True,
    gold_trainer.py:338-341), every size is then 0, and it returns a constant zero
    (:343-349) -- no loss and no gradient for the student's decision to stop."""

    @staticmethod
    def _eos_only_batch():
        s_ids, s_labels = _rows([([1, 2], [S_EOS])], S_PAD)
        t_ids, t_labels = _rows([([7], [T_EOS])], T_PAD)
        g = torch.Generator().manual_seed(6)
        return dict(
            student_logits=torch.randn(1, 3, len(S_PIECES), generator=g, dtype=DTYPE),
            teacher_logits=torch.randn(1, 2, len(T_PIECES), generator=g, dtype=DTYPE),
            student_labels=s_labels,
            teacher_labels=t_labels,
            student_input_ids=s_ids,
            teacher_input_ids=t_ids,
        )

    def test_parent_scores_it_zero(self):
        """The defect, pinned on the parent, so the subclass's fix has something to fix:
        if trl stops dropping the EOS, this fails and the subclass's override can go."""
        batch = self._eos_only_batch()
        batch["student_logits"].requires_grad_(True)
        loss = _parent_uld()(**batch)
        assert loss.item() == 0.0
        loss.backward()
        assert batch["student_logits"].grad.abs().max().item() == 0.0

    def test_custom_scores_it_and_matches_reference(self):
        batch = self._eos_only_batch()
        batch["student_logits"].requires_grad_(True)
        loss = _custom_uld()(**batch)
        # One row, one group: the two EOS positions, aligned by the subclass. Pinned
        # separately because without that group the parent falls back to the unmerged
        # positions (gold_trainer.py:532-533), which for a one-token completion scores the
        # same number for the wrong reason.
        assert _custom_uld()._build_alignment_groups_from_ids([S_EOS], [T_EOS]) == (
            [[0]],
            [[0]],
        )
        expected = _uld_reference(batch, [[[0]]], [[[0]]])
        assert loss.item() > 1e-3
        assert loss.item() == pytest.approx(expected.item(), abs=ULD_TOL)
        loss.backward()
        assert batch["student_logits"].grad.abs().max().item() > 1e-6


def _single_row(s_completion, t_completion, seed, s_prompt=(5,), t_prompt=(7,)):
    s_ids, s_labels = _rows([(list(s_prompt), s_completion)], S_PAD)
    t_ids, t_labels = _rows([(list(t_prompt), t_completion)], T_PAD)
    g = torch.Generator().manual_seed(seed)
    return dict(
        student_logits=torch.randn(
            *s_ids.shape, len(S_PIECES), generator=g, dtype=DTYPE
        ),
        teacher_logits=torch.randn(
            *t_ids.shape, len(T_PIECES), generator=g, dtype=DTYPE
        ),
        student_labels=s_labels,
        teacher_labels=t_labels,
        student_input_ids=s_ids,
        teacher_input_ids=t_ids,
    )


class TestULDLogitAlignment:
    """Which logits score a completion token. The trainer passes both models' logits and
    labels in input coordinates, unshifted (compute_loss; the teacher crop keeps
    `teacher_prompt_length - 1` so the first completion token keeps its predictor), and in
    a causal LM logits[t] predict token t + 1. So the distribution for completion token p
    is logits[p - 1]: what the JSD path (logits[:, :-1] against labels[:, 1:]) and the
    hybrid ULD path (start-1) read. TRL's base path read logits[p] (gold_trainer.py:367-368),
    one position late: every token was scored by the prediction of the token after it, and
    the EOS by the prediction past the end of the completion.

    The construction makes the two readings disagree. Text "abc" is a|b|c on both sides, so
    every group is one position. At the positions that PREDICT the completion (the last
    prompt position through the one before EOS) the student is the teacher relabelled, so
    the correct reading gives exactly zero; at the EOS position, whose logits predict past
    the end, the student is unrelated, so the late reading does not."""

    @staticmethod
    def _batch():
        batch = _single_row([1, 2, 3, S_EOS], [2, 3, 4, T_EOS], seed=7)
        t_logits = batch["teacher_logits"]
        t_logits[..., 7:] = float("-inf")  # the two surplus teacher tokens
        relabel = torch.randperm(7, generator=torch.Generator().manual_seed(8))
        predictors = slice(0, 4)  # positions 0..3 predict completion tokens 1..4
        batch["student_logits"][:, predictors] = t_logits[:, predictors][..., relabel]
        return batch

    def test_each_token_is_scored_by_the_logits_before_it(self):
        batch = self._batch()
        groups = [[[0], [1], [2], [3]]]
        assert _uld_reference(batch, groups, groups).item() == pytest.approx(
            0.0, abs=ULD_TOL
        )
        assert _uld_reference(batch, groups, groups, at_labels=True).item() > 1e-3
        assert _custom_uld()(**batch).item() == pytest.approx(0.0, abs=ULD_TOL)

    def test_trl_defaults_to_the_observed_strategy_and_needs_byte_offsets(self):
        """The upstream defect, pinned on the parent with the subclass's EOS settings, so
        the override has something to fix. trl 1.x's base path aligns by byte offsets,
        which this trainer does not pass, so the parent cannot score these inputs at all;
        what is pinned is that its default strategy, "observed", is the one that reads the
        logits AT the labels (only the opt-in "bayesian" reads start-1). If trl's default
        moves to the shifted reading, this fails and fix 1 is to be re-judged."""
        batch = self._batch()
        parent = _parent_uld()
        parent.skip_student_eos = parent.skip_teacher_eos = False
        assert parent.token_merge_strategy == "observed"
        with pytest.raises(ValueError, match="Byte offsets are required"):
            parent(**batch)

    def test_an_eos_only_completion_is_scored_where_the_stop_is_predicted(self):
        """The EOS fix is only worth having at the right position: the stop decision is
        the last PROMPT position's distribution. Agree there and disagree past the end, and
        the loss must be zero; the reverse, and it must be the predictor's distance."""
        batch = _single_row([S_EOS], [T_EOS], seed=9)
        t_logits = batch["teacher_logits"]
        t_logits[..., 7:] = float("-inf")
        relabel = torch.randperm(7, generator=torch.Generator().manual_seed(10))
        agree_at_stop = {k: v.clone() for k, v in batch.items()}
        agree_at_stop["student_logits"][:, 0] = t_logits[:, 0][..., relabel]
        assert _custom_uld()(**agree_at_stop).item() == pytest.approx(0.0, abs=ULD_TOL)

        agree_past_end = {k: v.clone() for k, v in batch.items()}
        agree_past_end["student_logits"][:, 1] = t_logits[:, 1][..., relabel]
        loss = _custom_uld()(**agree_past_end).item()
        assert loss > 1e-3
        assert loss == pytest.approx(
            _uld_reference(agree_past_end, [[[0]]], [[[0]]]).item(), abs=ULD_TOL
        )


class TestULDUnalignedRow:
    """A row whose alignment yields NO groups. TRL's merge then returns the probabilities
    unmerged (gold_trainer.py:532-533), so the base path scored positions that were never
    paired: a shape RuntimeError when the completions differ in length, unless one side has
    a single position, which F.l1_loss broadcasts against the other's with only a warning;
    and unaligned positions against each other when they have the same length. The
    class's alignment returns no groups when the decoded completions differ before the
    first common boundary (a tokenizer or render mismatch: special tokens, whitespace,
    normalisation, truncation) or when matching texts reach max_alignment_group_size
    tokens on either side before one. Such a row now contributes no loss, as on the hybrid
    path, and is counted for `train/alignment_unaligned_rows`."""

    @staticmethod
    def _with_good_row(s_bad, t_bad):
        """Row 0 is the aligned "abcab" row of S_ROWS/T_ROWS; row 1 the unaligned one."""
        s_ids, s_labels = _rows([S_ROWS[0], ([1], s_bad)], S_PAD)
        t_ids, t_labels = _rows([T_ROWS[0], ([8], t_bad)], T_PAD)
        g = torch.Generator().manual_seed(11)
        return dict(
            student_logits=torch.randn(
                *s_ids.shape, len(S_PIECES), generator=g, dtype=DTYPE
            ),
            teacher_logits=torch.randn(
                *t_ids.shape, len(T_PIECES), generator=g, dtype=DTYPE
            ),
            student_labels=s_labels,
            teacher_labels=t_labels,
            student_input_ids=s_ids,
            teacher_input_ids=t_ids,
        )

    @staticmethod
    def _row0_reference(batch):
        """The aligned row on its own, i.e. the batch's row 0 with row 1 dropped."""
        return _uld_reference(
            {k: v[:1] for k, v in batch.items()}, S_GROUPS[:1], T_GROUPS[:1]
        )

    @pytest.mark.parametrize(
        "s_bad, t_bad",
        [
            # "ab" vs "abc", 3 positions vs 2: TRL's L1 raised a shape RuntimeError.
            ([1, 2, S_EOS], [5, T_EOS]),
            # "ab" vs "abc", 2 positions each: TRL compared position k with position k.
            ([4, S_EOS], [5, T_EOS]),
            # "ab" (no EOS) vs "abc", 1 position vs 2: TRL's L1 broadcast the one student
            # position against both teacher positions, with only a UserWarning.
            ([4], [5, T_EOS]),
        ],
        ids=["lengths-differ", "lengths-equal", "one-position-broadcasts"],
    )
    def test_texts_that_differ_contribute_nothing_and_are_counted(self, s_bad, t_bad):
        loss_fn = _custom_uld()
        assert loss_fn._build_alignment_groups_from_ids(s_bad, t_bad) == ([], [])
        batch = self._with_good_row(s_bad, t_bad)
        batch["student_logits"].requires_grad_(True)
        loss = loss_fn(**batch)
        # TRL's base-path mean is over rows, an empty row counting as zero (as it does
        # for a row with no completion), so the aligned row's loss is halved.
        expected = self._row0_reference(batch) / 2
        assert loss.item() == pytest.approx(expected.item(), abs=ULD_TOL)
        assert loss_fn._alignment_unaligned == 1
        assert loss_fn._alignment_rows == 2
        loss.backward()
        assert batch["student_logits"].grad[1].abs().max().item() == 0.0

    def test_the_hybrid_path_counts_an_unaligned_region(self):
        """The hybrid path skips an unaligned region the same way and must count it the
        same way, or the guard below cannot see a hybrid arm training on nothing."""
        loss_fn = _custom_uld(uld_use_hybrid_loss=True)
        assert loss_fn.use_hybrid_loss and loss_fn._vocab_mapping is not None
        batch = self._with_good_row([1, 2, S_EOS], [5, T_EOS])
        batch["student_logits"].requires_grad_(True)
        loss_fn(**batch).backward()
        assert loss_fn._alignment_unaligned == 1
        assert loss_fn._alignment_rows == 2
        assert batch["student_logits"].grad[1].abs().max().item() == 0.0
        assert batch["student_logits"].grad[0].abs().max().item() > 0.0

    def test_matching_texts_past_the_group_size_limit_contribute_nothing(self):
        """Not only a mismatch: "abcab" aligns at the default limit (S_GROUPS), but its
        first group needs two student tokens, so at max_alignment_group_size 1 no group
        closes and the row is unaligned too."""
        loss_fn = _custom_uld(max_alignment_group_size=1)
        s_c, t_c = S_ROWS[0][1], T_ROWS[0][1]
        assert loss_fn._build_alignment_groups_from_ids(s_c, t_c) == ([], [])
        batch = _single_row(s_c, t_c, seed=12)
        assert loss_fn(**batch).item() == 0.0
        assert loss_fn._alignment_unaligned == 1


class TestULDCompletionAtPositionZero:
    """Both paths read the logits at start-1. A completion at position 0 has no logit
    predicting its first token, and start-1 = -1 would slice from the end of the row, so
    each path skips it rather than scoring the wrong positions, and counts it for the
    guard, which refuses it on every rank (TestULDAlignmentGuard). A raise in the loss
    would be one rank's alone: the others would wait in backward's collective."""

    @staticmethod
    def _at_zero(side, seed=14):
        s_c, t_c = S_ROWS[0][1], T_ROWS[0][1]
        return _single_row(
            s_c,
            t_c,
            seed=seed,
            s_prompt=() if side == "student" else (5,),
            t_prompt=() if side == "teacher" else (7,),
        )

    @pytest.mark.parametrize("path", ["base", "hybrid"])
    @pytest.mark.parametrize("side", ["student", "teacher"])
    def test_is_skipped_and_counted(self, path, side):
        batch = self._at_zero(side)
        batch["student_logits"].requires_grad_(True)
        loss_fn = _custom_uld(uld_use_hybrid_loss=(path == "hybrid"))
        assert loss_fn.use_hybrid_loss is (path == "hybrid")
        loss = loss_fn(**batch)
        assert loss.item() == 0.0
        assert loss_fn._alignment_unpredictable == 1
        # Not a row that reached alignment: it is refused outright, not judged as a rate.
        assert (loss_fn._alignment_unaligned, loss_fn._alignment_rows) == (0, 0)
        loss.backward()
        assert batch["student_logits"].grad.abs().max().item() == 0.0

    def test_the_guard_refuses_it_whatever_the_threshold(self):
        loss_fn = _custom_uld()
        loss_fn(**self._at_zero("teacher"))
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=1.0)
        with pytest.raises(RuntimeError, match="ULD step 3: 1 rows .* position 0"):
            guard.end_step(loss_fn, step=3, reduce=_one_rank, window_steps=10)
        assert loss_fn._alignment_unpredictable == 0

    def test_train_end_refuses_what_no_step_judged(self):
        """A row counted after the last optimizer step (an evaluation) is refused when
        training ends, and the counter is drained."""
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=1.0)
        guard.end_train(_counts(0, 0), _one_rank)
        counts = _counts(0, 0, unpredictable=2)
        with pytest.raises(
            RuntimeError, match="ULD, at train end: 2 rows .* position 0"
        ):
            guard.end_train(counts, _one_rank)
        assert counts._alignment_unpredictable == 0

    def test_two_ranks_refuse_it_together_at_train_end(self, tmp_path):
        """The same through _uld_alignment_train_end, on two real gloo ranks: only rank 0
        counted a row after the last step, and both raise."""
        _spawn_two_ranks(_train_end_rank, tmp_path)
        for rank in (0, 1):
            assert (tmp_path / f"rank{rank}.txt").read_text() == "raised"

    def test_two_ranks_refuse_it_together(self, tmp_path):
        """Two real gloo ranks, through the real loss and _uld_alignment_step_end. Rank 0's
        row starts at position 0, rank 1's rows align. Both raise, at the same step, so
        neither is left waiting in a collective. A raise inside the loss (rank 0 alone)
        leaves rank 1 in the guard's all-reduce until the process group's timeout."""
        _spawn_two_ranks(_position_zero_rank, tmp_path)
        for rank in (0, 1):
            assert (tmp_path / f"rank{rank}.txt").read_text() == "raised"


class TestHybridEosMapping:
    """#794: the hybrid ULD loss's vocabulary mapping and the teacher's EOS. trl maps every
    token both vocabularies share onto the student's id for it; CustomULDLoss adds the
    teacher's EOS -> the student's EOS only when the teacher's EOS has no entry."""

    @staticmethod
    def _loss(s_pieces, s_eos, t_pieces, t_eos):
        return CustomULDLoss(
            _uld_config(uld_use_hybrid_loss=True),
            student_tokenizer=_PieceTokenizer(s_pieces, s_eos),
            teacher_tokenizer=_PieceTokenizer(t_pieces, t_eos),
        )

    def test_equal_vocabularies_keep_the_identity(self):
        """A base student and an instruct teacher of one family: one vocabulary, EOS ids
        <|endoftext|> (student) and <|im_end|> (teacher). The teacher's <|im_end|> keeps
        its identity entry, every student column is matched once, and the mapping tensor
        agrees with the dict."""
        pieces = ["a", "b", "<|endoftext|>", "<|im_end|>"]
        loss = self._loss(pieces, 2, pieces, 3)
        assert loss._vocab_mapping == {0: 0, 1: 1, 2: 2, 3: 3}
        # what the loss builds for the matched block: each student column once
        assert sorted(loss._student_matched_ids) == [0, 1, 2, 3]
        assert sorted(loss._teacher_matched_ids) == [0, 1, 2, 3]
        assert loss.mapping_tensor.tolist() == [0, 1, 2, 3]

    def test_a_teacher_eos_the_student_lacks_is_mapped_onto_the_student_eos(self):
        """Different vocabularies, the teacher's EOS absent from the student's: mapped
        onto the student's EOS, as before, in the dict, the id sets and the tensor."""
        s_pieces = ["a", "b", "</s>"]
        t_pieces = ["a", "b", "x", "<|end_of_text|>"]
        loss = self._loss(s_pieces, 2, t_pieces, 3)
        assert loss._vocab_mapping[3] == 2
        assert 3 in loss._teacher_matched_ids and 2 in loss._student_matched_ids
        assert loss.mapping_tensor[3].item() == 2
        assert loss._vocab_mapping[0] == 0 and loss._vocab_mapping[1] == 1

    def test_equal_eos_ids_are_unchanged(self):
        """The same EOS id on both sides: trl's identity entry is already there, so the
        mapping is what trl built, with or without the fix."""
        pieces = ["a", "b", "<eos>"]
        loss = self._loss(pieces, 2, pieces, 2)
        assert loss._vocab_mapping == {0: 0, 1: 1, 2: 2}

    def test_a_teacher_eos_token_both_vocabularies_have_keeps_its_own_entry(self):
        """Different vocabularies that both contain the teacher's EOS token: it maps onto
        the student's id for that token (2), not onto the student's EOS (0). The old rule
        gave 2 -> 0."""
        s_pieces = ["</s>", "a", "<|im_end|>", "b"]
        t_pieces = ["a", "b", "<|im_end|>"]
        loss = self._loss(s_pieces, 0, t_pieces, 2)
        assert loss._vocab_mapping[2] == 2
        assert loss._vocab_mapping[0] == 1 and loss._vocab_mapping[1] == 3
        assert loss.mapping_tensor[2].item() == 2

    @pytest.mark.parametrize("which", ["student", "teacher", "both"])
    def test_a_missing_eos_leaves_trls_mapping_untouched(self, which):
        """No EOS id on a side: nothing is added, and the mapping is trl's own. Not
        affected by the fix (the old code skipped this case too)."""
        s_pieces = ["a", "b", "<s>"]
        t_pieces = ["a", "b", "x", "<eos>"]
        s_eos = None if which in ("student", "both") else 2
        t_eos = None if which in ("teacher", "both") else 3
        loss = self._loss(s_pieces, s_eos, t_pieces, t_eos)
        assert loss._vocab_mapping == {0: 0, 1: 1}
        assert loss._teacher_matched_ids == {0, 1}
        assert loss._student_matched_ids == {0, 1}

    def test_the_hybrid_loss_of_identical_models_is_zero_across_eos_ids(self):
        """One vocabulary, EOS ids that differ (student <|endoftext|>, teacher <|im_end|>),
        student logits equal to the teacher's: the matched block compares each column with
        itself, so the loss is ~0. With the teacher's <|im_end|> forced onto the student's
        <|endoftext|> it was not."""
        pieces = ["a", "b", "c", "<|endoftext|>", "<|im_end|>", "<pad>"]
        s_eos, t_eos, pad = 3, 4, 5
        loss_fn = self._loss(pieces, s_eos, pieces, t_eos)
        s_ids, s_labels = _rows([([5], [0, 1, 2, s_eos]), ([5, 5], [2, 0, s_eos])], pad)
        t_ids, t_labels = _rows([([5], [0, 1, 2, t_eos]), ([5, 5], [2, 0, t_eos])], pad)
        g = torch.Generator().manual_seed(21)
        logits = torch.randn(*s_ids.shape, len(pieces), generator=g, dtype=DTYPE)
        loss = loss_fn(
            student_logits=logits,
            teacher_logits=logits.clone(),
            student_labels=s_labels,
            teacher_labels=t_labels,
            student_input_ids=s_ids,
            teacher_input_ids=t_ids,
        )
        assert loss_fn._alignment_unaligned == 0
        assert loss.item() == pytest.approx(0.0, abs=ULD_TOL)


class TestTeacherTurnSuffixTail:
    """#804: the student's completion region ends `<|im_end|>`, newline when its EOS is not the
    turn-end token (Qwen2.5 base, EOS `<|endoftext|>`, with an instruct teacher): the
    tokenizer cuts a row after its last EOS and there is none, so the collator labels the whole
    tail. The teacher's render had the same suffix stripped and no EOS appended, so the
    alignment left the student's last two tokens unconsumed and the row counted as truncated.
    The suffix is now kept on the teacher side for such a row.

    These call the helper with a stub tokenizer; the call site and the real tokenizer are
    covered by test_uld_guard_wiring.py, which runs the real compute_loss.
    """

    PIECES = ["<pad>", "<eos>", "a", "b", "<|im_end|>", "\n"]
    SPECIAL = ("<pad>", "<eos>", "<|im_end|>")
    SUFFIX = "<|im_end|>\n"
    IM_END, NL = 4, 5

    def _tok(self):
        return _PieceTokenizer(self.PIECES, 1, special=self.SPECIAL)

    def _strip(
        self,
        completion_ids,
        append_eos,
        suffix=SUFFIX,
        text="ab" + SUFFIX,
        rows=None,
        row=None,
        with_labels=True,
    ):
        """The helper on a batch whose row `row` has `completion_ids` labelled; other rows
        come from `rows` (a dict row -> completion ids), else a copy of the same ids."""
        batch = [completion_ids] if rows is None else rows
        ids, labels = _rows([([2], c) for c in batch], 0)
        stub = types.SimpleNamespace(
            _teacher_turn_suffix=suffix, processing_class=self._tok()
        )
        return CustomGOLDTrainer._strip_teacher_turn_suffix(
            stub,
            text,
            {"input_ids": ids, "labels": labels} if with_labels else {"input_ids": ids},
            (0 if rows is None else len(batch) - 1) if row is None else row,
            append_eos if isinstance(append_eos, list) else [append_eos],
        )

    def test_a_region_ending_with_the_suffix_keeps_it_on_the_teacher(self):
        assert self._strip([2, 3, self.IM_END, self.NL], False) == "ab<|im_end|>\n"

    def test_a_row_ending_in_the_student_eos_is_stripped(self):
        assert self._strip([2, 3, 1], True) == "ab"

    def test_a_row_flagged_for_the_teacher_eos_is_stripped_even_if_its_tail_matches(
        self,
    ):
        assert self._strip([2, 3, self.IM_END, self.NL], True) == "ab"

    def test_a_row_cut_short_is_stripped(self):
        assert self._strip([2, 3], False) == "ab"
        assert self._strip([2, 3, self.IM_END], False) == "ab"

    def test_a_suffix_inside_the_region_but_not_at_its_end_is_stripped(self):
        assert self._strip([2, self.IM_END, self.NL, 3], False) == "ab"

    def test_a_region_ending_in_a_plain_newline_is_stripped(self):
        assert self._strip([2, 3, self.NL], False) == "ab"

    def test_a_suffix_that_is_the_eos_token_follows_the_append_eos_flag(self):
        """The turn suffix is just the teacher's EOS piece."""
        text = "ab<|im_end|>"
        assert self._strip([2, 3, self.IM_END], False, "<|im_end|>", text) == text
        assert self._strip([2, 3, self.IM_END], True, "<|im_end|>", text) == "ab"

    def test_special_tokens_are_decoded_not_skipped(self):
        """With skip_special_tokens the region would read `a`, `b`, newline and the suffix
        would never match."""
        assert self._tok().decode([2, 3, self.IM_END, self.NL], True) == "ab\n"
        assert self._strip([2, 3, self.IM_END, self.NL], False) == "ab<|im_end|>\n"

    def test_a_cut_right_after_a_generated_suffix_keeps_one_copy(self):
        """On-policy: max_new_tokens ended the completion right after the student generated
        `<|im_end|>`, newline. The render then ends with that copy and the template's. The
        region ends with the suffix too, but the teacher must keep only the generated copy.
        """
        doubled = "ab" + self.SUFFIX + self.SUFFIX
        assert (
            self._strip([2, 3, self.IM_END, self.NL], False, text=doubled)
            == "ab" + self.SUFFIX
        )

    def test_no_suffix_leaves_the_text_alone(self):
        assert self._strip([2, 3, self.IM_END, self.NL], False, suffix="") == (
            "ab<|im_end|>\n"
        )

    def test_the_row_index_picks_the_row_and_its_flag(self):
        """Row 0 ends in the suffix, row 1 is cut short; asking for row 1 strips, and the
        flag of row 1, not row 0, decides."""
        rows = [[2, 3, self.IM_END, self.NL], [2, 3]]
        assert self._strip(None, [False, False], rows=rows) == "ab"
        rows = [[2, 3], [2, 3, self.IM_END, self.NL]]
        assert self._strip(None, [True, False], rows=rows) == "ab<|im_end|>\n"
        assert self._strip(None, [False, True], rows=rows) == "ab"

    def test_padding_after_the_region_is_not_part_of_it(self):
        """A shorter row in a batch is right-padded; only the labelled ids are decoded."""
        rows = [[2, 3, self.IM_END, self.NL], [2, 3, 3, 3, 3, 3]]
        assert self._strip(None, [False, False], rows=rows, row=0) == "ab<|im_end|>\n"

    def test_without_labels_the_text_is_stripped(self):
        assert self._strip([2, 3, self.IM_END, self.NL], False, with_labels=False) == (
            "ab"
        )

    def _encode(self, text):
        """The pieces of `text`, longest first: what the stub tokenizer decodes back."""
        ids, rest = [], text
        order = sorted(range(2, len(self.PIECES)), key=lambda i: -len(self.PIECES[i]))
        while rest:
            i = next(i for i in order if rest.startswith(self.PIECES[i]))
            ids.append(i)
            rest = rest[len(self.PIECES[i]) :]
        return ids

    def _groups(self, student_region, teacher_region):
        loss = CustomULDLoss(
            _uld_config(uld_use_hybrid_loss=True, last_message_only=True),
            student_tokenizer=self._tok(),
            teacher_tokenizer=_PieceTokenizer(self.PIECES, self.IM_END),
        )
        groups = loss._build_alignment_groups_from_ids(student_region, teacher_region)
        return groups, loss._alignment_truncated

    def test_the_kept_teacher_text_aligns_with_the_student_region(self):
        student = [2, 3, self.IM_END, self.NL]
        teacher = self._encode(self._strip(student, False))
        (s_groups, t_groups), truncated = self._groups(student, teacher)
        assert (s_groups, t_groups) == ([[0], [1], [2], [3]],) * 2
        assert truncated == 0

    def test_characterization_of_the_pre_fix_shape_the_stripped_teacher_left_the_tail(
        self,
    ):
        """Characterizes the defect on the alignment, not the fix: with the tail stripped
        from the teacher side the student's `<|im_end|>` and newline get no group and the
        row counts as truncated."""
        (s_groups, t_groups), truncated = self._groups(
            [2, 3, self.IM_END, self.NL], [2, 3]
        )
        assert (s_groups, t_groups) == ([[0], [1]], [[0], [1]])
        assert truncated == 1


def test_vocab_jaccard_is_the_hybrid_losss_number():
    """vocab_jaccard is what CustomULDLoss reports from trl's vocabulary mapping, which
    only the hybrid loss builds: here 4 shared tokens (a, b, c, <pad>) of 12 distinct.
    """
    loss_fn = _custom_uld(uld_use_hybrid_loss=True)
    s_vocab = _PieceTokenizer(S_PIECES, S_EOS).get_vocab()
    t_vocab = _PieceTokenizer(T_PIECES, T_EOS).get_vocab()
    assert cgt.vocab_jaccard(s_vocab, t_vocab) == loss_fn.jaccard == 4 / 12
    assert cgt.vocab_jaccard(s_vocab, dict(s_vocab)) == 1.0


class TestEarliestCompletionColumn:
    """The crop column for a teacher that reuses the student's input. The rows are
    left-padded, so they end together and their completions start at different columns;
    the crop must keep the logit before the EARLIEST one."""

    def test_is_the_first_column_any_row_labels(self):
        labels = torch.tensor(
            [
                [IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, 4, 0],  # longest prompt
                [IGNORE, IGNORE, IGNORE, 3, 4, 4, 0],  # starts 2 columns earlier
            ]
        )
        assert cgt.earliest_completion_column(labels) == 3

    def test_is_at_least_1(self):
        """A row labelled at column 0 keeps column 0 in the crop, where the loss finds it
        at position 0 and skips it for the guard to refuse; -1 would crop the last
        column only."""
        labels = torch.tensor([[2, 0, IGNORE], [IGNORE, 3, 0]])
        assert cgt.earliest_completion_column(labels) == 1

    def test_no_labels_crops_to_the_last_column(self):
        labels = torch.full((2, 5), IGNORE)
        assert cgt.earliest_completion_column(labels) == 5


def _spawn_two_ranks(fn, tmp_path):
    mp = pytest.importorskip("torch.multiprocessing")
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is not available")
    mp.spawn(fn, args=(2, str(tmp_path / "rdzv"), str(tmp_path)), nprocs=2, join=True)


def _position_zero_rank(rank, world, rendezvous, out_dir):
    """One rank of test_two_ranks_refuse_it_together (module level: spawn pickles it)."""
    import datetime
    import os
    from pathlib import Path

    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=20),
    )
    try:
        loss_fn = _custom_uld()
        trainer = types.SimpleNamespace(
            accelerator=types.SimpleNamespace(
                distributed_type=cgt.DistributedType.MULTI_CPU,
                device=torch.device("cpu"),
            ),
            args=types.SimpleNamespace(logging_steps=1),
            uld_loss_fn=loss_fn,
            _uld_alignment_guard=cgt.ULDAlignmentGuard(max_unaligned_fraction=1.0),
        )
        try:
            if rank == 0:
                loss_fn(**TestULDCompletionAtPositionZero._at_zero("student"))
            else:
                loss_fn(**_uld_batch())
            CustomGOLDTrainer._uld_alignment_step_end(
                trainer, types.SimpleNamespace(global_step=0, logging_steps=1)
            )
            outcome = "did not raise"
        except RuntimeError as e:
            ok = "ULD step 1: 1 rows" in str(e) and "position 0" in str(e)
            outcome = "raised" if ok else f"wrong: {e}"
        except Exception as e:  # the loss's own raise, on one rank
            outcome = f"wrong: {type(e).__name__}: {e}"
        Path(os.path.join(out_dir, f"rank{rank}.txt")).write_text(outcome)
    finally:
        torch.distributed.destroy_process_group()


def _train_end_rank(rank, world, rendezvous, out_dir):
    """One rank of test_two_ranks_refuse_it_together_at_train_end."""
    import datetime
    import os
    from pathlib import Path

    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=20),
    )
    try:
        trainer = types.SimpleNamespace(
            accelerator=types.SimpleNamespace(
                distributed_type=cgt.DistributedType.MULTI_CPU,
                device=torch.device("cpu"),
            ),
            uld_loss_fn=_counts(0, 0, unpredictable=1 if rank == 0 else 0),
            _uld_alignment_guard=cgt.ULDAlignmentGuard(max_unaligned_fraction=1.0),
        )
        try:
            CustomGOLDTrainer._uld_alignment_train_end(trainer)
            outcome = "did not raise"
        except RuntimeError as e:
            ok = "ULD, at train end: 1 rows" in str(e)
            outcome = "raised" if ok else f"wrong: {e}"
        Path(os.path.join(out_dir, f"rank{rank}.txt")).write_text(outcome)
    finally:
        torch.distributed.destroy_process_group()


def _counts(unaligned, rows, unpredictable=0):
    """A stand-in for the loss object's three rank-local counters, which is all the guard
    reads."""
    return types.SimpleNamespace(
        _alignment_unaligned=unaligned,
        _alignment_rows=rows,
        _alignment_unpredictable=unpredictable,
    )


def _one_rank(values):
    return list(values)


class TestULDAlignmentGuard:
    """Skipping an unaligned row is allowed; skipping every row is not. Without the guard a
    step whose rows were all unaligned trained at loss 0.0 and grad_norm 0.0, and the run
    checkpointed and reported success: what the step's defaults (last_message_only=false,
    response_template <|im_start|>assistant) do to granite-4.2 data, where the student's
    span opens with '\\n<think></think>' and the teacher's does not."""

    def test_a_step_with_every_row_unaligned_raises(self):
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=1.0)
        with pytest.raises(RuntimeError, match="all 2 rows .* no alignment groups"):
            guard.end_step(_counts(2, 2), step=7, reduce=_one_rank, window_steps=10)

    def test_an_all_unaligned_batch_through_the_loss_raises(self):
        """The same, from a real loss call rather than hand-set counters."""
        loss_fn = _custom_uld()
        loss_fn(**_single_row([4, S_EOS], [5, T_EOS], seed=13))
        assert (loss_fn._alignment_unaligned, loss_fn._alignment_rows) == (1, 1)
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=1.0)
        with pytest.raises(RuntimeError, match="all 1 rows"):
            guard.end_step(loss_fn, step=1, reduce=_one_rank, window_steps=1)

    def test_a_rare_unaligned_row_is_skipped_and_the_counters_drained(self):
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=0.5)
        counts = _counts(1, 4)
        guard.end_step(counts, step=1, reduce=_one_rank, window_steps=1)
        assert (counts._alignment_unaligned, counts._alignment_rows) == (0, 0)
        assert guard.pop_log() == {
            "train/alignment_unaligned_rows": 1,
            "train/alignment_rows": 4,
            "train/alignment_unaligned_rate": 0.25,
        }
        assert guard.pop_log() == {}

    def test_no_aligned_rows_at_all_is_not_judged(self):
        """A step with no row that reached alignment (no completions, or an arm without
        extended alignment) has no rate; it is neither all-unaligned nor logged."""
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=0.0)
        guard.end_step(_counts(0, 0), step=1, reduce=_one_rank, window_steps=1)
        assert guard.pop_log() == {}

    def test_the_window_threshold(self):
        """Two steps of 1 in 4 unaligned: 0.25 over the window. Strictly above the
        threshold raises, at the step that closes the window; at it, it does not."""
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=0.2)
        guard.end_step(_counts(1, 4), step=1, reduce=_one_rank, window_steps=2)
        with pytest.raises(RuntimeError, match=r"steps 1-2: 2 of 8 rows \(25.0%\)"):
            guard.end_step(_counts(1, 4), step=2, reduce=_one_rank, window_steps=2)

        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=0.25)
        for step in (1, 2, 3, 4):
            guard.end_step(_counts(1, 4), step=step, reduce=_one_rank, window_steps=2)

    def test_the_final_partial_window_is_judged_at_train_end(self):
        """A run shorter than one window (max_steps < logging_steps), or the steps after
        the last full window, would otherwise never be judged."""
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=0.2)
        guard.end_step(_counts(1, 4), step=1, reduce=_one_rank, window_steps=10)
        guard.end_step(_counts(1, 4), step=2, reduce=_one_rank, window_steps=10)
        with pytest.raises(RuntimeError, match=r"steps 1-2: 2 of 8 rows"):
            guard.end_train()

    def test_train_end_judges_only_what_no_window_has(self):
        """A window that closed is not judged twice, and a run with no step since is
        not judged at all."""
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=0.2)
        guard.end_train()
        guard.end_step(_counts(0, 4), step=1, reduce=_one_rank, window_steps=1)
        guard.end_train()
        guard.end_step(_counts(0, 4), step=2, reduce=_one_rank, window_steps=1)
        guard.end_step(_counts(1, 4), step=3, reduce=_one_rank, window_steps=10)
        with pytest.raises(RuntimeError, match=r"steps 3-3: 1 of 4 rows"):
            guard.end_train()

    def test_the_window_resets_and_its_own_setting_wins(self):
        """A bad window followed by a clean one: the clean one is judged on its own rows.
        And `window_steps` set on the guard (uld_unaligned_window_steps) overrides the
        logging window the trainer passes."""
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=0.5, window_steps=1)
        guard.end_step(_counts(2, 4), step=1, reduce=_one_rank, window_steps=100)
        guard.end_step(_counts(0, 4), step=2, reduce=_one_rank, window_steps=100)
        with pytest.raises(RuntimeError, match="3 of 4 rows"):
            guard.end_step(_counts(3, 4), step=3, reduce=_one_rank, window_steps=100)

    def test_the_default_threshold_passes_one_bad_row_in_a_small_step(self):
        """The default is loose on purpose: 2 rows a step, logged every step, and one of
        them unaligned is exactly 0.5, which does not stop the run."""
        assert (
            CustomGOLDConfig.__dataclass_fields__["uld_max_unaligned_fraction"].default
            == 0.5
        )
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=0.5)
        guard.end_step(_counts(1, 2), step=1, reduce=_one_rank, window_steps=1)

    def test_the_trainer_wires_the_guard_to_its_loss_and_logging_window(self):
        """CustomGOLDTrainer._uld_alignment_step_end, on a single process: it drains the
        trainer's own loss object, numbers the step being taken, and defaults the window to
        the logging window."""
        loss_fn = _counts(1, 3)
        trainer = types.SimpleNamespace(
            accelerator=types.SimpleNamespace(
                distributed_type=cgt.DistributedType.NO, device=torch.device("cpu")
            ),
            args=types.SimpleNamespace(logging_steps=2),
            uld_loss_fn=loss_fn,
            _uld_alignment_guard=cgt.ULDAlignmentGuard(max_unaligned_fraction=0.3),
        )
        state = types.SimpleNamespace(global_step=4, logging_steps=2)
        CustomGOLDTrainer._uld_alignment_step_end(trainer, state)  # window 1 of 2: 1/3
        assert (loss_fn._alignment_unaligned, loss_fn._alignment_rows) == (0, 0)
        loss_fn._alignment_unaligned, loss_fn._alignment_rows = 1, 3
        with pytest.raises(RuntimeError, match="ULD steps 5-6: 2 of 6 rows"):
            CustomGOLDTrainer._uld_alignment_step_end(
                trainer, types.SimpleNamespace(global_step=5, logging_steps=2)
            )

    def test_the_rate_is_reduced_across_ranks(self, tmp_path):
        """Two real gloo ranks, through CustomGOLDTrainer._uld_alignment_step_end with a
        distributed type other than NO. Rank 0 aligned both its rows, rank 1 neither of
        its: the step is NOT all-unaligned (2 of 4), and both ranks log the global rate
        0.5, not their own 0.0 and 1.0. Then both ranks all-unaligned: both raise,
        together, so neither is left waiting in a collective. Rank-local judging (a forced
        or inverted `distributed`) makes rank 1 raise alone at the first step: on N GPUs,
        one rank dies and the others hang."""
        mp = pytest.importorskip("torch.multiprocessing")
        if not torch.distributed.is_available():
            pytest.skip("torch.distributed is not available")
        mp.spawn(
            _guard_rank,
            args=(2, str(tmp_path / "rdzv"), str(tmp_path)),
            nprocs=2,
            join=True,
        )
        for rank in (0, 1):
            log, raised = (tmp_path / f"rank{rank}.txt").read_text().split("|")
            assert log == "2/4/0.5"
            assert raised == "raised"


def _guard_rank(rank, world, rendezvous, out_dir):
    """One rank of test_the_rate_is_reduced_across_ranks (module level: spawn pickles it)."""
    import os
    from pathlib import Path

    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world
    )
    try:
        # Through the trainer's own step-end path, with a distributed type that is not NO,
        # as accelerate reports it on N GPUs (MULTI_GPU) or N CPU processes (MULTI_CPU): what
        # _uld_alignment_step_end derives `distributed` from. Forced or inverted, the reduction
        # is skipped and each rank judges its own rows.
        guard = cgt.ULDAlignmentGuard(max_unaligned_fraction=1.0)
        trainer = types.SimpleNamespace(
            accelerator=types.SimpleNamespace(
                distributed_type=cgt.DistributedType.MULTI_CPU,
                device=torch.device("cpu"),
            ),
            args=types.SimpleNamespace(logging_steps=1),
            uld_loss_fn=_counts(0, 2) if rank == 0 else _counts(2, 2),
            _uld_alignment_guard=guard,
        )
        state = types.SimpleNamespace(global_step=0, logging_steps=1)
        CustomGOLDTrainer._uld_alignment_step_end(trainer, state)
        log = guard.pop_log()
        result = "%d/%d/%s" % (
            log["train/alignment_unaligned_rows"],
            log["train/alignment_rows"],
            log["train/alignment_unaligned_rate"],
        )
        try:
            trainer.uld_loss_fn = _counts(2, 2)
            state.global_step = 1
            CustomGOLDTrainer._uld_alignment_step_end(trainer, state)
            outcome = "did not raise"
        except RuntimeError as e:
            outcome = "raised" if "all 4 rows" in str(e) else f"wrong: {e}"
        Path(os.path.join(out_dir, f"rank{rank}.txt")).write_text(f"{result}|{outcome}")
    finally:
        torch.distributed.destroy_process_group()


class TestHybridSampledOpdHasNoOnPolicyGate:
    """Tripwire. The hybrid ULD loss's sampled-OPD term (uld_hybrid_sampled_opd_weight) is a
    policy gradient on the sampled token, and CustomULDLoss deliberately has no on-policy
    gate: its __call__ takes no flag saying whether the student sampled the batch.
    CustomGOLDConfig makes that safe by refusing the weight unless lmbda is 1.0 at every
    step (test_vendored_lmbda.py), so every training batch is student-sampled.

    If this test fails, someone gave the loss a gate. Replace this test with one of that
    gate and relax the config rule in the same change. Do NOT gate on `vllm_logprobs is
    None`: on-policy batches also pass None when importance sampling is off
    (opd_importance_sampling false), so that gate would silently zero the term on exactly
    the batches it is meant for.

    A signature check rather than a numeric one: the earlier numeric test asserted the
    ungated behaviour (a non-zero loss on a corpus-style batch) as if it were wanted, and
    would still pass after a gate that defaulted to on-policy. The signature changes
    exactly when a gate is added."""

    def test_the_loss_takes_no_on_policy_argument(self):
        import inspect

        params = set(inspect.signature(CustomULDLoss.__call__).parameters)
        assert params == {
            "self",
            "student_logits",
            "teacher_logits",
            "student_labels",
            "teacher_labels",
            "student_input_ids",
            "teacher_input_ids",
            "vllm_logprobs",
        }, params
