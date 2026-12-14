# SPDX-License-Identifier: Apache-2.0

"""A leftover ``lh://`` asset store is skipped, not fatal.

Space repos may still ship a Lakehouse ``store.yaml`` (or an environment.yaml that
declares one). Loading it must not fail the whole space or environment, or every
build there breaks, including ones that never touch ``lh://``.
"""

import shutil
from pathlib import Path

import pytest

from gbcommon.uri.uri import URI, RemovedURIScheme, UnknownURIScheme
from gbserver.asset.assetstore import Assetstore

_HF_STORE = (
    Path(__file__).resolve().parents[3]
    / "configurations"
    / "assets"
    / "assetstores"
    / "hf"
    / "store.yaml"
)


@pytest.mark.parametrize("uri", ["lh://staging/", "LH://prod/ns/tables/t"])
def test_lh_scheme_raises_removed_scheme(uri):
    with pytest.raises(RemovedURIScheme, match="no longer supported"):
        URI.get_uri_class(uri)


def test_unknown_scheme_is_not_a_removed_scheme():
    with pytest.raises(UnknownURIScheme) as exc:
        URI.get_uri_class("bogus://x")
    assert not isinstance(exc.value, RemovedURIScheme)


def test_space_dir_skips_lh_store_and_loads_the_rest(tmp_path, caplog):
    lh = tmp_path / "assetstores" / "lh-prod"
    lh.mkdir(parents=True)
    (lh / "store.yaml").write_text('base_uri: "lh://prod/"\nconfig:\n  env: PROD\n')
    hf = tmp_path / "assetstores" / "hf"
    hf.mkdir(parents=True)
    shutil.copy(_HF_STORE, hf / "store.yaml")

    Assetstore._load_assetstore_types()
    Assetstore.load_assetstores_from_dir(tmp_path)

    base_uris = set(Assetstore._thread_local.assetstores)
    assert not any((u or "").lower().startswith("lh://") for u in base_uris)
    assert "hf:/" in base_uris, base_uris
    assert "Skipping asset store" in caplog.text
