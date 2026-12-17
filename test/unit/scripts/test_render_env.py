# SPDX-License-Identifier: Apache-2.0

"""scripts/render-env.sh, run against a throwaway GB_HOME_DIR.

The script renders a $${KEY}-templated environment from a private site file,
writes it to the GB home's configurations/assets (or to a private repo with
--out), which the default standalone space reads, and points the site file's
ENVIRONMENT_URI at it. It writes no space.yaml.
"""

import os
import pathlib
import stat
import subprocess
import sys

import pytest
import yaml

_REPO = pathlib.Path(__file__).resolve().parents[3]
_SCRIPT = _REPO / "scripts" / "render-env.sh"
_RENDER = _REPO / "scripts" / "render_env_template.py"

_TEMPLATE = """\
name: skypilot-local-$${NAME_SUFFIX}
type: skypilot
config:
  cluster: $${CLUSTER}
  login_hosts:
<% for h in HOSTS %>
    - $${h}
<% endfor %>
  workdir: "{{ binding.path }}"
"""

_SITE = """\
# my site
CLUSTER: c1
NAME_SUFFIX: demo
HOSTS:
  - login1
  - login2
OLD_ENVIRONMENT_URI: keep-me   # contains the key as a substring
ENVIRONMENT_URI: space://environments/old
MODEL_URI: hf://x/y
"""


def _files(tmp_path, template=_TEMPLATE, site=_SITE):
    t = tmp_path / "environment-template.yaml"
    t.write_text(template)
    s = tmp_path / "site.yaml"
    s.write_text(site)
    return t, s


def _run(tmp_path, *args):
    return _run_env(tmp_path, {}, *args)


def _run_env(tmp_path, extra_env, *args, cwd=None):
    """Run the script on a throwaway GB home with extra_env added to its environment.

    Args:
        tmp_path: The test's tmp dir; the GB home is its gbhome/ unless extra_env
            sets GB_HOME_DIR.
        extra_env: Variables added to (or overriding) the script's environment.
        *args: The script's arguments.
        cwd: The directory to run in; default the current one.

    Returns:
        The finished process, output captured.
    """
    home = tmp_path / "gbhome"
    return subprocess.run(
        ["bash", str(_SCRIPT), *map(str, args)],
        cwd=cwd,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "GB_HOME_DIR": str(home),
            "GB_PYTHON": sys.executable,
            "GBSERVER_MODE": "standalone",
        }
        | extra_env,
        capture_output=True,
        text=True,
        check=False,
    )


def _assets(tmp_path):
    """The default assets dir under the throwaway GB home."""
    return tmp_path / "gbhome" / "configurations" / "assets"


def _env_file(tmp_path, name="demo"):
    return _assets(tmp_path) / "environments/skypilot-local" / name / "environment.yaml"


def _setup(tmp_path, t, s, *extra, name="demo"):
    return _run(tmp_path, "--template", t, "--site", s, "--name", name, *extra)


def test_renders_values_lists_and_keeps_gbserver_templates(tmp_path):
    t, s = _files(tmp_path)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    text = _env_file(tmp_path).read_text()
    data = yaml.safe_load(text)
    assert data["name"] == "skypilot-local-demo"
    assert data["config"]["cluster"] == "c1"
    assert data["config"]["login_hosts"] == ["login1", "login2"]
    assert "{{ binding.path }}" in text
    assert data["config"]["workdir"] == "{{ binding.path }}"


def test_header_and_modes(tmp_path):
    t, s = _files(tmp_path)
    os.chmod(s, 0o640)
    assert _setup(tmp_path, t, s).returncode == 0
    env_file = _env_file(tmp_path)
    head = env_file.read_text().splitlines()[:5]
    joined = "\n".join(head)
    assert head[0].startswith("#")
    assert str(t) in joined and str(s) in joined
    assert "written by scripts/render-env.sh" in joined
    assert "keep it out of git" in joined
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(_assets(tmp_path).stat().st_mode) == 0o700
    # The site file keeps its own mode.
    assert stat.S_IMODE(s.stat().st_mode) == 0o640


def test_missing_key_fails_and_writes_nothing(tmp_path):
    t, s = _files(tmp_path, template=_TEMPLATE + "  extra: $${NOT_IN_SITE}\n")
    proc = _setup(tmp_path, t, s)
    assert proc.returncode != 0
    assert "NOT_IN_SITE" in proc.stderr
    env_dir = _env_file(tmp_path).parent
    assert not env_dir.exists()
    assert not (tmp_path / "gbhome").exists()
    assert s.read_text() == _SITE


def test_invalid_yaml_after_render_fails_and_writes_nothing(tmp_path):
    t, s = _files(tmp_path, template="a: [$${CLUSTER}\nb: c: d\n")
    proc = _setup(tmp_path, t, s)
    assert proc.returncode != 0
    assert "yaml" in proc.stderr.lower()
    env_dir = _env_file(tmp_path).parent
    assert not env_dir.exists()
    assert not (tmp_path / "gbhome").exists()


def test_writes_no_space_yaml(tmp_path):
    """Only the environment is written: the default standalone space reads the assets."""
    t, s = _files(tmp_path)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    written = sorted(
        str(p.relative_to(tmp_path / "gbhome"))
        for p in (tmp_path / "gbhome").rglob("*")
        if p.is_file()
    )
    assert written == [
        "configurations/assets/environments/skypilot-local/demo/environment.yaml"
    ]


def test_says_to_start_the_default_standalone_space(tmp_path):
    t, s = _files(tmp_path)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert "  gbserver standalone\n" in proc.stdout
    assert str(_assets(tmp_path)) in proc.stdout
    assert "--space-dir" not in proc.stdout
    assert f"--param-file {s}" in proc.stdout


def test_the_default_space_reads_the_home_assets():
    """configurations/spaces/local, which `gbserver standalone` serves by default,
    lists the base the script writes into."""
    local = yaml.safe_load(
        (_REPO / "configurations" / "spaces" / "local" / "space.yaml").read_text()
    )
    assert "file://$GB_HOME/configurations/assets" in local["base_uris"]


def test_space_dir_is_refused(tmp_path):
    """--space-dir is gone (#886); it fails saying why, before anything is written."""
    t, s = _files(tmp_path)
    proc = _setup(tmp_path, t, s, "--space-dir", tmp_path / "myspace")
    assert proc.returncode != 0
    assert "--space-dir was removed" in proc.stderr
    assert not (tmp_path / "gbhome").exists()
    assert not (tmp_path / "myspace").exists()


def _old_home(tmp_path, space_yaml=None):
    """Lay out a pre-#886 GB home: local-space/ with an overlay and a space.yaml.

    Args:
        tmp_path: The test's tmp dir; the home is its gbhome/.
        space_yaml: The old space.yaml's text, or None for one a setup script wrote.

    Returns:
        The old local-space/ directory.
    """
    old = tmp_path / "gbhome" / "local-space"
    other = old / "overlay/environments/skypilot-local/other/environment.yaml"
    other.parent.mkdir(parents=True)
    other.write_text("name: other\n")
    stale = old / "overlay/environments/skypilot-local/demo/environment.yaml"
    stale.parent.mkdir(parents=True)
    stale.write_text("name: stale\n")
    if space_yaml is None:
        space_yaml = (
            "# Written by scripts/setup-local-space.sh. A standalone space: the\n"
            f"name: public\nbase_uris:\n  - file://{old}/overlay\n"
        )
    (old / "space.yaml").write_text(space_yaml)
    return old


def test_old_home_layout_is_migrated(tmp_path):
    """An old local-space/ moves into the new layout and is removed, before the render."""
    t, s = _files(tmp_path)
    old = _old_home(tmp_path)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert not old.exists()
    other = _assets(tmp_path) / "environments/skypilot-local/other/environment.yaml"
    assert other.read_text() == "name: other\n"
    # The old copy of the environment being rendered is replaced by the render.
    assert (
        yaml.safe_load(_env_file(tmp_path).read_text())["name"] == "skypilot-local-demo"
    )
    assert not (tmp_path / "gbhome" / "configurations" / "spaces").exists()
    assert f"removed {old}" in proc.stderr
    assert "'gbserver standalone'" in proc.stderr


def test_a_script_written_old_space_yaml_is_saved_not_deleted(tmp_path):
    """The old space.yaml, edits and all, is kept aside as local-space.space.yaml.pre-886."""
    t, s = _files(tmp_path)
    old = _old_home(tmp_path)
    text = (old / "space.yaml").read_text() + "variables:\n  MINE: x\n"
    (old / "space.yaml").write_text(text)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    saved = tmp_path / "gbhome" / "local-space.space.yaml.pre-886"
    assert saved.read_text() == text
    assert not old.exists()
    assert str(saved) in proc.stderr


def test_an_old_space_yaml_naming_the_home_unnormalized_is_recognized(tmp_path):
    """A base spelled with a trailing slash or a doubled one, as the old AWS script
    could write it, still marks the space.yaml as script-written."""
    t, s = _files(tmp_path)
    old = _old_home(
        tmp_path,
        space_yaml=(
            "# Written by recipes/granite-switch/skypilot/aws/setup-local-space.sh. A\n"
            f"name: public\nbase_uris:\n  - file://{tmp_path}/gbhome//local-space/overlay/\n"
        ),
    )
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert not old.exists()
    assert (tmp_path / "gbhome" / "local-space.space.yaml.pre-886").is_file()


def test_a_differing_old_copy_is_kept_beside_the_new_one(tmp_path):
    """Where the new layout already has the file and the old copy differs, the old copy
    is kept as <path>.pre-886 and named, so no edit is lost."""
    t, s = _files(tmp_path)
    old = _old_home(tmp_path)
    new = _assets(tmp_path) / "environments/skypilot-local/other/environment.yaml"
    new.parent.mkdir(parents=True)
    new.write_text("name: new\n")
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert new.read_text() == "name: new\n"
    kept = new.with_name("environment.yaml.pre-886")
    assert kept.read_text() == "name: other\n"
    assert f"kept {old}/overlay/environments/skypilot-local/other/environment.yaml" in (
        proc.stderr
    )
    assert "1 differing" in proc.stderr
    assert not old.exists()


def test_a_symlinked_overlay_is_moved_as_the_link(tmp_path):
    """An overlay that is itself a symlink (to a private repo, say) is moved as the
    link, so its environments still resolve under configurations/assets."""
    t, s = _files(tmp_path)
    private = tmp_path / "private"
    env = private / "home/environments/y/environment.yaml"
    env.parent.mkdir(parents=True)
    env.write_text("name: y\n")
    old = tmp_path / "gbhome" / "local-space"
    old.mkdir(parents=True)
    (old / "overlay").symlink_to(private)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert _assets(tmp_path).is_symlink()
    assert (_assets(tmp_path) / "home/environments/y/environment.yaml").is_file()
    assert env.is_file()
    assert not old.exists()
    assert "moved the symlink" in proc.stderr


def test_a_symlinked_overlay_is_refused_when_the_assets_exist(tmp_path):
    t, s = _files(tmp_path)
    private = tmp_path / "private"
    private.mkdir()
    old = tmp_path / "gbhome" / "local-space"
    old.mkdir(parents=True)
    (old / "overlay").symlink_to(private)
    _assets(tmp_path).mkdir(parents=True)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode != 0
    assert "is a symlink" in proc.stderr
    assert (old / "overlay").is_symlink()
    assert not _env_file(tmp_path).exists()


def test_a_symlink_inside_the_overlay_is_moved_as_a_link(tmp_path):
    """A relative link keeps resolving: local-space/overlay/ and configurations/assets/
    are both two levels under the GB home, so a link in either climbs the same way."""
    t, s = _files(tmp_path)
    old = _old_home(tmp_path)
    private = tmp_path / "gbhome" / "private-env"
    private.mkdir()
    (private / "environment.yaml").write_text("name: linked\n")
    link = old / "overlay/environments/skypilot-local/linked"
    # From <two levels>/environments/skypilot-local/ up to the GB home: four levels.
    link.symlink_to("../../../../private-env")
    assert (link / "environment.yaml").is_file()
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    moved = _assets(tmp_path) / "environments/skypilot-local/linked"
    assert moved.is_symlink()
    assert (moved / "environment.yaml").read_text() == "name: linked\n"


def test_migrating_a_shipped_path_warns(tmp_path):
    """An old environment at a path the checkout ships is moved, with a warning."""
    t, s = _files(tmp_path)
    old = _old_home(tmp_path)
    shipped = old / "overlay/environments/skypilot/kubernetes/environment.yaml"
    shipped.parent.mkdir(parents=True)
    shipped.write_text("name: mine\n")
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert (
        "environments/skypilot/kubernetes/environment.yaml is also shipped"
        in proc.stderr
    )


def test_migration_with_a_relative_trailing_slash_gb_home_dir(tmp_path):
    """GB_HOME_DIR given relative and with a trailing slash still finds the old home."""
    t, s = _files(tmp_path)
    old = _old_home(tmp_path)
    proc = _run_env(
        tmp_path,
        {"GB_HOME_DIR": "gbhome/"},
        "--template",
        t,
        "--site",
        s,
        "--name",
        "demo",
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert not old.exists()
    assert (
        _assets(tmp_path) / "environments/skypilot-local/other/environment.yaml"
    ).is_file()


def test_migration_leaves_the_new_directories_private(tmp_path):
    t, s = _files(tmp_path)
    _old_home(tmp_path)
    assert _setup(tmp_path, t, s).returncode == 0
    for d in (_assets(tmp_path).parent, _assets(tmp_path)):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700, d


def test_a_hand_written_old_space_yaml_is_kept(tmp_path):
    """Only a space.yaml a setup script wrote is removed; the rest of the move goes on."""
    t, s = _files(tmp_path)
    old = _old_home(tmp_path, space_yaml="name: mine\n")
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert (old / "space.yaml").read_text() == "name: mine\n"
    assert not (old / "overlay").exists()
    assert f"kept {old / 'space.yaml'}" in proc.stderr
    assert f"left {old} in place" in proc.stderr


def test_a_kept_space_yaml_listing_the_old_overlay_warns(tmp_path):
    """A hand-written space that still lists the moved overlay is told to change it."""
    t, s = _files(tmp_path)
    old = _old_home(
        tmp_path,
        space_yaml=f"name: mine\nbase_uris:\n  - file://{tmp_path}/gbhome/local-space/overlay\n",
    )
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert (old / "space.yaml").is_file()
    assert "lists the old overlay" in proc.stderr
    assert f"file://{_assets(tmp_path)}" in proc.stderr


def test_no_inherited_variable_skips_the_migration(tmp_path):
    """Nothing in the environment turns migration off: the old GB_HOME_MIGRATED flag,
    even naming this very home, has no effect."""
    t, s = _files(tmp_path)
    old = _old_home(tmp_path)
    proc = _run_env(
        tmp_path,
        {"GB_HOME_MIGRATED": str(tmp_path / "gbhome")},
        "--template",
        t,
        "--site",
        s,
        "--name",
        "demo",
    )
    assert proc.returncode == 0, proc.stderr
    assert not old.exists()


def test_rendering_over_a_shipped_path_warns(tmp_path):
    """The spaces list the GB home's assets last, so a shipped path shadows it: say so."""
    t, s = _files(tmp_path)
    proc = _setup(tmp_path, t, s, "--path", "environments/skypilot/kubernetes")
    assert proc.returncode == 0, proc.stderr
    assert (
        "environments/skypilot/kubernetes/environment.yaml is also shipped"
        in proc.stderr
    )


def test_a_skypilot_local_path_does_not_warn(tmp_path):
    t, s = _files(tmp_path)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert "is also shipped" not in proc.stderr


def test_out_does_not_migrate(tmp_path):
    """--out never touches the GB home, an old layout included."""
    t, s = _files(tmp_path)
    old = _old_home(tmp_path)
    proc = _setup(tmp_path, t, s, "--out", tmp_path / "private-repo")
    assert proc.returncode == 0, proc.stderr
    assert (old / "space.yaml").is_file()
    assert "migrate:" not in proc.stderr


def test_no_migration_without_an_old_home(tmp_path):
    t, s = _files(tmp_path)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode == 0, proc.stderr
    assert "migrate:" not in proc.stderr


def test_site_env_uri_replaced_in_place(tmp_path):
    t, s = _files(tmp_path)
    assert _setup(tmp_path, t, s).returncode == 0
    got = s.read_text()
    old_lines = _SITE.splitlines(keepends=True)
    new_lines = got.splitlines(keepends=True)
    assert len(new_lines) == len(old_lines)
    for o, n in zip(old_lines, new_lines):
        if o.startswith("ENVIRONMENT_URI:"):
            assert yaml.safe_load(n) == {
                "ENVIRONMENT_URI": "space://environments/skypilot-local/demo"
            }
        else:
            assert o == n
    # Idempotent: a second run doesn't duplicate the line.
    assert _setup(tmp_path, t, s).returncode == 0
    assert s.read_text() == got


def test_site_env_uri_appended_when_absent(tmp_path):
    site = "CLUSTER: c1\nNAME_SUFFIX: demo\nHOSTS: [a]"  # no trailing newline
    t, s = _files(tmp_path, site=site)
    assert _setup(tmp_path, t, s).returncode == 0
    got = s.read_text()
    assert got.startswith(site + "\n")
    assert yaml.safe_load(got)["ENVIRONMENT_URI"] == (
        "space://environments/skypilot-local/demo"
    )
    assert _setup(tmp_path, t, s).returncode == 0
    assert s.read_text() == got


def test_env_key_flag(tmp_path):
    t, s = _files(tmp_path)
    assert _setup(tmp_path, t, s, "--env-key", "OTHER").returncode == 0
    data = yaml.safe_load(s.read_text())
    assert data["OTHER"] == "space://environments/skypilot-local/demo"
    assert data["ENVIRONMENT_URI"] == "space://environments/old"
    assert s.read_text().startswith(_SITE)


def test_out_writes_under_dir_only(tmp_path):
    t, s = _files(tmp_path)
    out = tmp_path / "private-repo"
    proc = _setup(tmp_path, t, s, "--out", out)
    assert proc.returncode == 0, proc.stderr
    env_file = out / "environments/skypilot-local/demo/environment.yaml"
    assert yaml.safe_load(env_file.read_text())["config"]["cluster"] == "c1"
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert not (tmp_path / "gbhome").exists()
    assert "gbserver standalone" not in proc.stdout
    assert f"--param-file {s}" in proc.stdout


def test_bad_name_rejected(tmp_path):
    t, s = _files(tmp_path)
    for bad in ["Demo", "-x", "a_b", "a/b", ""]:
        proc = _setup(tmp_path, t, s, name=bad)
        assert proc.returncode != 0, bad
        assert "name" in proc.stderr
    assert not (tmp_path / "gbhome").exists()


def test_missing_required_flags_give_usage(tmp_path):
    t, s = _files(tmp_path)
    for args in (
        ["--site", s, "--name", "demo"],
        ["--template", t, "--name", "demo"],
        ["--template", t, "--site", s],
    ):
        proc = _run(tmp_path, *args)
        assert proc.returncode != 0
        assert "usage" in proc.stderr.lower()


def test_unknown_flag_rejected(tmp_path):
    t, s = _files(tmp_path)
    proc = _setup(tmp_path, t, s, "--bogus")
    assert proc.returncode != 0
    assert "--bogus" in proc.stderr
    assert not (tmp_path / "gbhome").exists()


def _render(tmp_path, template, site=_SITE):
    t, s = _files(tmp_path, template=template, site=site)
    out = tmp_path / "out.yaml"
    proc = subprocess.run(
        [sys.executable, str(_RENDER), str(t), str(s), str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, out


def test_render_exit_codes(tmp_path):
    proc, out = _render(tmp_path, "a: $${CLUSTER}\n")
    assert proc.returncode == 0, proc.stderr
    assert yaml.safe_load(out.read_text()) == {"a": "c1"}
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    out.unlink()

    proc, out = _render(tmp_path, "a: $${MISSING}\n")
    assert proc.returncode == 2
    assert "MISSING" in proc.stderr
    assert not out.exists()

    proc, out = _render(tmp_path, "a: [$${CLUSTER}\n")
    assert proc.returncode == 3
    assert not out.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "environment-template.yaml",
        "site.yaml",
    ]


# ─── The site-file edit ───────────────────────────────────────────────────────

_URI = "space://environments/skypilot-local/demo"


def test_site_symlink_is_kept_and_its_target_updated(tmp_path):
    """A site file linked into GB_HOME/local-env from a private repo keeps its
    link: the real file is edited in place, in its own directory."""
    t, real = _files(tmp_path)
    private = tmp_path / "private-repo"
    private.mkdir()
    real = real.rename(private / "site.yaml")
    link = tmp_path / "local-env-site.yaml"
    link.symlink_to(real)
    proc = _setup(tmp_path, t, link)
    assert proc.returncode == 0, proc.stderr
    assert link.is_symlink() and link.resolve() == real.resolve()
    assert yaml.safe_load(real.read_text())["ENVIRONMENT_URI"] == _URI
    # The temporary file was made beside the real file, and is gone.
    assert sorted(p.name for p in private.iterdir()) == ["site.yaml"]


def test_trailing_comment_on_the_key_line_is_kept(tmp_path):
    site = _SITE.replace(
        "ENVIRONMENT_URI: space://environments/old\n",
        "ENVIRONMENT_URI: 'space://environments/old'   # set by the script\n",
    )
    t, s = _files(tmp_path, site=site)
    assert _setup(tmp_path, t, s).returncode == 0
    (line,) = [l for l in s.read_text().splitlines() if l.startswith("ENVIRONMENT_URI")]
    assert line == f"ENVIRONMENT_URI: '{_URI}'   # set by the script"
    assert yaml.safe_load(s.read_text())["ENVIRONMENT_URI"] == _URI
    # A '#' inside a quoted value is not a comment.
    site = _SITE.replace(
        "ENVIRONMENT_URI: space://environments/old\n",
        "ENVIRONMENT_URI: 'a # b'\n",
    )
    t, s = _files(tmp_path, site=site)
    assert _setup(tmp_path, t, s).returncode == 0
    (line,) = [l for l in s.read_text().splitlines() if l.startswith("ENVIRONMENT_URI")]
    assert line == f"ENVIRONMENT_URI: '{_URI}'"
    # An indented comment line below a one-line value does not continue it.
    site = _SITE.replace(
        "ENVIRONMENT_URI: space://environments/old\n",
        "ENVIRONMENT_URI: space://environments/old\n  # the old one\n",
    )
    t, s = _files(tmp_path, site=site)
    assert _setup(tmp_path, t, s).returncode == 0
    assert s.read_text() == site.replace("space://environments/old\n", f"'{_URI}'\n")


@pytest.mark.parametrize(
    "value",
    [
        "|\n  space://environments/old\n",  # a literal block scalar
        ">-\n  space://environments/old\n",  # a folded one
        "space://environments/\n  old\n",  # a plain scalar continued
        "\n  - a\n  - b\n",  # a block sequence
        "  # a comment, then\n  nested: x\n",  # a block mapping
    ],
)
def test_multiline_value_is_refused_and_nothing_written(tmp_path, value):
    site = _SITE.replace(
        "ENVIRONMENT_URI: space://environments/old\n", f"ENVIRONMENT_URI: {value}"
    )
    t, s = _files(tmp_path, site=site)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode != 0
    assert "ENVIRONMENT_URI" in proc.stderr and "multi-line" in proc.stderr
    assert s.read_text() == site
    assert not (tmp_path / "gbhome").exists()


def test_duplicate_key_is_refused_and_nothing_written(tmp_path):
    site = _SITE + "ENVIRONMENT_URI: space://environments/again\n"
    t, s = _files(tmp_path, site=site)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode != 0
    assert "ENVIRONMENT_URI" in proc.stderr and "more than once" in proc.stderr
    assert s.read_text() == site
    assert not (tmp_path / "gbhome").exists()


def test_an_edit_that_does_not_parse_back_is_refused(tmp_path):
    """The re-parse catches what the line scan cannot: here a flow sequence that
    opens on the key line and closes at top level."""
    site = _SITE.replace(
        "ENVIRONMENT_URI: space://environments/old\n",
        "ENVIRONMENT_URI: [a,\nb]\n",
    )
    t, s = _files(tmp_path, site=site)
    proc = _setup(tmp_path, t, s)
    assert proc.returncode != 0
    assert "ENVIRONMENT_URI" in proc.stderr
    assert s.read_text() == site
    assert not (tmp_path / "gbhome").exists()
