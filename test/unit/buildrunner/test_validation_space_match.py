# SPDX-License-Identifier: Apache-2.0

"""Unit tests for validation's scheme-aware space-repo comparison.

Guards the regression where ``validate_stored_build`` re-derived the space config
URI with a GitHub token that was frozen empty at import time (git.py imported
before the token env var is set), dropping the ``@<config-branch>`` suffix and
mismatching the runner's ``space.uristr``. ``same_repo`` compares identity
per scheme: ``(host, owner, repo)`` for remote git (ignoring scheme, userinfo,
port, ``.git``, ``@<ref>``, ``#subdirectory``, case) and the normalized path for
local ``file://`` spaces.
"""

import pytest

from gbserver.spaces.repo_identity import same_repo


class TestSameSpaceRepo:
    """`same_repo` matches repo identity per scheme, crash-free."""

    STORED = "https://ghe.example.com/example-org/space-repo"

    @pytest.mark.parametrize(
        "other",
        [
            # The exact pair from the failing build-setup validation.
            "git+ssh://ghe.example.com/example-org/space-repo.git@space-config",
            "git+ssh://ghe.example.com/example-org/space-repo.git",  # token empty: no branch
            "git+ssh://ghe.example.com/example-org/space-repo.git@space-config#subdirectory=steps/x",
            "https://ghe.example.com/example-org/space-repo",
            # SSH userinfo + port must not defeat the match (uses hostname).
            "git+ssh://git@ghe.example.com/example-org/space-repo.git@space-config",
            "git+ssh://git@ghe.example.com:22/example-org/space-repo.git",
            # Case-insensitive host/owner/repo (GitHub treats these equal).
            "https://GHE.Example.com/Example-Org/Space-Repo",
            # scp-form git URL (the form git.py emits: git@host:org/repo.git).
            "git@ghe.example.com:example-org/space-repo.git",
            "git@ghe.example.com:example-org/space-repo",
            # Uppercase .GIT suffix must also be stripped (case-insensitive).
            "git+ssh://ghe.example.com/example-org/space-repo.GIT",
        ],
    )
    def test_same_git_repo_variants_match(self, other: str) -> None:
        """Scheme, userinfo/port, .git, @<ref>, #subdirectory, case, and scp form all match."""
        assert same_repo(self.STORED, other)

    def test_scp_form_different_repo_does_not_match(self) -> None:
        """An scp-form URL for a different repo must not match, and must not be
        mistaken for a local path (regression: urlparse read scp as a file path)."""
        assert not same_repo(self.STORED, "git@ghe.example.com:example-org/other.git")
        # scp form vs a local path for a same-looking string are not equal.
        assert not same_repo(
            "git@ghe.example.com:example-org/space-repo.git",
            "file:///example-org/space-repo",
        )

    @pytest.mark.parametrize(
        "other",
        [
            "git+ssh://ghe.example.com/example-org/other-repo.git@space-config",
            "git+ssh://ghe.example.com/someone-else/space-repo.git",
            "git+ssh://example.com/example-org/space-repo.git",
        ],
    )
    def test_different_git_repo_does_not_match(self, other: str) -> None:
        """A different host, owner, or repo must not compare equal."""
        assert not same_repo(self.STORED, other)

    def test_local_spaces_sharing_prefix_do_not_match(self) -> None:
        """Two distinct local spaces must NOT collapse to the same identity.

        Regression: the old get_uri_parts-based helper reduced
        file:///home/user/spaceA and .../spaceB both to ('', 'home', 'user').
        """
        a = "file:///home/user/spaceA"
        b = "file:///home/user/spaceB"
        assert not same_repo(a, b)
        assert same_repo(a, a)
        # Trailing-slash / redundant-segment normalization still matches.
        assert same_repo(a, "file:///home/user/spaceA/")
        assert same_repo(a, "file:///home/user/./spaceA")

    def test_local_and_git_do_not_match(self) -> None:
        """A local space and a git space are never the same space."""
        assert not same_repo("file:///home/user/gb-test", self.STORED)

    @pytest.mark.parametrize(
        "pair",
        [
            ("file:///space", "file:///other"),  # short local URIs: no IndexError
            ("", "https://ghe.example.com/o/repo"),  # empty stored URI: graceful
            # missing repo segment (only owner) must not IndexError:
            (
                "https://ghe.example.com/onlyowner",
                "https://ghe.example.com/example-org/space-repo",
            ),
        ],
    )
    def test_short_or_empty_uris_do_not_crash(self, pair: tuple) -> None:
        """Short/empty URIs return a graceful mismatch, never raise."""
        a, b = pair
        assert same_repo(a, b) is False
