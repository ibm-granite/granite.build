# SPDX-License-Identifier: Apache-2.0

"""Build-time patch for upstream open-instruct finetune.py (pinned commit).

Adds ``--tokenized_data <dir>``: train on a dataset already saved with
``datasets.save_to_disk`` whose rows are tokenized (``input_ids``,
``attention_mask``, ``labels``), instead of tokenizing a dataset mixer. Upstream
only reads tokenized rows back from its own cache, keyed by a hash of the mixer
and tokenizer, so a corpus tokenized ahead of time (for example once for many
runs) has no way in. The loaded rows keep only ``dataset_target_columns``, the
columns upstream's own cache would have. A ``DatasetDict`` must hold a ``train``
split.

Exits non-zero if a target is not found exactly once, so an upstream change fails
the image build instead of silently shipping an unpatched trainer.
"""

import pathlib
import sys

# A new FlatArguments field, inserted before `packing` (any field position works;
# this one is next to the other data-shape options).
FIELD_OLD = "    packing: bool = field(\n"
FIELD_NEW = (
    "    tokenized_data: str | None = field(\n"
    "        default=None,\n"
    "        metadata={\n"
    '            "help": "A dataset saved with datasets.save_to_disk whose rows are already tokenized "\n'
    '            "(dataset_target_columns). Replaces the dataset mixer and its tokenization. "\n'
    '            "(granite.build patch)"\n'
    "        },\n"
    "    )\n"
    "    packing: bool = field(\n"
)

LOAD_OLD = """        train_dataset = get_cached_dataset_tulu(
            dataset_mixer_list=args.dataset_mixer_list,
            dataset_mixer_list_splits=args.dataset_mixer_list_splits,
            tc=tc,
            dataset_transform_fn=args.dataset_transform_fn,
            transform_fn_args=transform_fn_args,
            target_columns=args.dataset_target_columns,
            dataset_cache_mode=args.dataset_cache_mode,
            dataset_config_hash=args.dataset_config_hash,
            hf_entity=args.hf_entity,
            dataset_local_cache_dir=args.dataset_local_cache_dir,
            dataset_skip_cache=args.dataset_skip_cache,
        )
"""
LOAD_NEW = """        if args.tokenized_data is not None:
            # granite.build patch: a pre-tokenized dataset replaces the mixer.
            # Memory-mapped (the default), so the ranks on a node share the Arrow
            # files through the page cache instead of each holding a copy.
            train_dataset = datasets.load_from_disk(args.tokenized_data)
            if isinstance(train_dataset, datasets.DatasetDict):
                if "train" not in train_dataset:
                    raise ValueError(
                        f"--tokenized_data {args.tokenized_data} is a DatasetDict without a 'train' split "
                        f"(splits: {sorted(train_dataset)})."
                    )
                train_dataset = train_dataset["train"]
            missing = [c for c in args.dataset_target_columns if c not in train_dataset.column_names]
            if missing:
                raise ValueError(
                    f"--tokenized_data {args.tokenized_data} lacks column(s) {missing}; "
                    f"it has {train_dataset.column_names}."
                )
            train_dataset = train_dataset.select_columns(args.dataset_target_columns)
        else:
            train_dataset = get_cached_dataset_tulu(
                dataset_mixer_list=args.dataset_mixer_list,
                dataset_mixer_list_splits=args.dataset_mixer_list_splits,
                tc=tc,
                dataset_transform_fn=args.dataset_transform_fn,
                transform_fn_args=transform_fn_args,
                target_columns=args.dataset_target_columns,
                dataset_cache_mode=args.dataset_cache_mode,
                dataset_config_hash=args.dataset_config_hash,
                hf_entity=args.hf_entity,
                dataset_local_cache_dir=args.dataset_local_cache_dir,
                dataset_skip_cache=args.dataset_skip_cache,
            )
"""

PAIRS = ((FIELD_OLD, FIELD_NEW), (LOAD_OLD, LOAD_NEW))


def patch(path: pathlib.Path) -> None:
    """Apply the tokenized-data patch to ``path`` in place.

    :param path: open_instruct/finetune.py.
    :raises SystemExit: If a target is not found exactly once.
    """
    text = path.read_text()
    for old, new in PAIRS:
        if text.count(old) != 1:
            sys.exit(
                "openinstruct-sft: tokenized_data patch target not found exactly once in "
                f"{path}:\n{old}"
            )
        text = text.replace(old, new)
    path.write_text(text)


if __name__ == "__main__":
    patch(pathlib.Path(sys.argv[1]))
