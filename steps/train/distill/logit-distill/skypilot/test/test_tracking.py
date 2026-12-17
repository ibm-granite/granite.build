# SPDX-License-Identifier: Apache-2.0

"""Experiment tracking for logit-distill and student-sft: one tool per run (#752).

tracking.py (steps/train/distill/src/gb_steps_post_training/distillation) decides whether
the chosen tool is on, which server it talks to, and whether credentials are present. Its
own self-test is the bulk of the coverage, and it runs here so a suite failure enforces it:
the tool choice, the default servers and user-set ones, netrc parity with wandb 0.31.2,
apply(), and the run-continuity pins.

The rest of this file pins the plumbing: the config keys exist on both trainers'
CustomArguments, this step's template passes them to the renderer only when one is set, and
the renderer emits only the ones that are set.
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from gb_steps_post_training.distillation import tracking

_HERE = Path(__file__).resolve().parent
_STEP = _HERE.parent / "step-template.yaml"
_RENDER = _HERE.parent / "src" / "render_gold_config.py"
_PKG = Path(tracking.__file__).resolve().parent
_TRACKING_KEYS = (
    "tracking_tool",
    "clearml_project",
    "clearml_run_name",
    "wandb_entity",
    "wandb_project",
    "wandb_run_name",
)


def test_the_tracking_self_test_passes(capsys):
    assert tracking.self_test() == 0, capsys.readouterr().out


@pytest.mark.parametrize(
    "rank_env,prints_ok,prints_fatal",
    [
        ({}, True, True),
        ({"RANK": "0", "LOCAL_RANK": "0"}, True, True),
        ({"RANK": "", "LOCAL_RANK": ""}, True, True),
        ({"RANK": "0", "LOCAL_RANK": " 0 "}, True, True),
        ({"RANK": "4", "LOCAL_RANK": "0"}, False, True),
        ({"RANK": "4", "LOCAL_RANK": ""}, False, True),
        ({"RANK": "4"}, False, True),
        ({"RANK": "5", "LOCAL_RANK": "1"}, False, False),
        ({"RANK": "5", "LOCAL_RANK": "3"}, False, False),
        # Whitespace counts as unset; garbage is not rank 0 (and no longer crashes).
        ({"RANK": " ", "LOCAL_RANK": " "}, True, True),
        ({"RANK": "abc", "LOCAL_RANK": "0"}, False, True),
        ({"RANK": "abc", "LOCAL_RANK": "abc"}, False, False),
    ],
)
def test_report_and_refuse_across_ranks(rank_env, prints_ok, prints_fatal):
    """What gold.py and sft.py call after resolve(): global rank 0 prints the plan, a refusal
    also prints on a node's local rank 0 (blank or unset counts as 0, like the probe's gate),
    and a refused plan exits 1 on every rank."""
    ok = tracking.Plan(lines=["tracking : off"])
    out = []
    ok.report_and_refuse(rank_env, emit=out.append)
    assert bool(out) is prints_ok, out

    refused = tracking.Plan(fatal=["no"])
    out = []
    with pytest.raises(SystemExit) as exit_:
        refused.report_and_refuse(rank_env, emit=out.append)
    assert exit_.value.code == 1
    assert bool(out) is prints_fatal, out
    # The report and the probe use one rank rule.
    local = tracking._probes_on_this_rank(rank_env)
    global_zero = (rank_env.get("RANK") or "").strip() in ("", "0")
    assert prints_fatal is (local or global_zero)


@pytest.mark.parametrize("trainer", ["gold.py", "sft.py"])
def test_the_trainers_use_the_rank_helper(trainer):
    """The trainers need torch to import, so check their source: one call, and no rank
    comparison of their own next to it."""
    src = (_PKG / trainer).read_text()
    assert src.count("\n    _track.report_and_refuse()\n") == 1
    assert 'os.environ.get("LOCAL_RANK"' not in src
    # And in the right place: after the plan is resolved, before apply() sets the env and
    # report_to, and before the distributed state is built. (The leading "\n    " keeps a
    # comment that mentions these names from matching.)
    main = src[src.index('if __name__ == "__main__":') :]
    marks = [
        "\n    _track = _resolve_tracking(\n",
        "\n    _track.report_and_refuse()\n",
        "\n    _track.apply(",
        "\n    state = PartialState()\n",
    ]
    pos = [main.index(m) for m in marks]
    assert pos == sorted(pos), dict(zip(marks, pos))


def test_a_probe_error_is_not_a_missing_credentials_message():
    plan = tracking.resolve(
        {"tracking_tool": "clearml", "clearml_project": "p"},
        environ={},
        home=Path("/nonexistent"),
        is_installed=lambda _n: True,
        clearml_probe_fn=lambda e, h: {"error": "ConfigFileError"},
    )
    (msg,) = plan.fatal
    assert "could not load its configuration (ConfigFileError)" in msg
    assert "clearml.conf / CLEARML_CONFIG_FILE" in msg
    assert "TRACKING_TOOL (recipe) or tracking.tool (step)" in msg
    assert "TRACKING_SECRETS" not in msg
    assert "tracking_tool" not in msg


def test_a_token_file_that_is_not_there_says_to_fix_it_not_to_add_a_key(tmp_path):
    """With WANDB_IDENTITY_TOKEN_FILE set, adding WANDB_API_KEY is refused as a conflict, so the
    message must not suggest it."""
    plan = tracking.resolve(
        {"tracking_tool": "wandb", "wandb_entity": "e", "wandb_project": "p"},
        environ={"WANDB_IDENTITY_TOKEN_FILE": str(tmp_path / "absent")},
        home=tmp_path,
        is_installed=lambda _n: True,
    )
    (msg,) = plan.fatal
    assert "which is not a file" in msg and "do not add WANDB_API_KEY" in msg, msg
    assert "Give the run WANDB_API_KEY" not in msg


_WB = {"tracking_tool": "wandb", "wandb_entity": "e", "wandb_project": "p"}


@pytest.mark.parametrize(
    "netrc, where",
    [
        ("garbage\n", "cannot read {p} (parse error near line"),
        (
            "machine api.wandb.ai login\n",
            "{p}: the entry for api.wandb.ai has no password",
        ),
        (
            "machine api.wandb.ai login user\n",
            "{p}: the entry for api.wandb.ai has no password",
        ),
        (None, "cannot read {p} (Is a directory)"),
    ],
    ids=["garbage", "trailing-login", "no-password", "directory"],
)
def test_a_broken_netrc_keeps_the_api_key_hint_and_names_the_file(
    tmp_path, netrc, where
):
    """A WANDB_API_KEY does fix these (wandb reads the environment before the netrc), so the
    usual hint stays, and the message names the netrc and what is wrong with it."""
    path = tmp_path / ".netrc"
    if netrc is None:
        path.mkdir()
    else:
        path.write_text(netrc)
    plan = tracking.resolve(
        _WB, environ={}, home=tmp_path, is_installed=lambda _n: True
    )
    (msg,) = plan.fatal
    assert where.format(p=path) in msg, msg
    assert "Give the run WANDB_API_KEY" in msg


def test_a_netrc_parse_error_never_quotes_the_file(tmp_path):
    """The parser's own message quotes the offending token, which can be part of a password."""
    path = tmp_path / ".netrc"
    path.write_text("machine api.wandb.ai login u password sec ret\n")
    ok, where = tracking.wandb_credentials({}, tmp_path)
    assert not ok
    assert re.fullmatch(
        rf"cannot read {re.escape(str(path))} \(parse error near line \d+\)", where
    ), where


def test_the_conflict_message_wins_over_the_token_file_one(tmp_path):
    plan = tracking.resolve(
        _WB,
        environ={
            "WANDB_API_KEY": "k",
            "WANDB_IDENTITY_TOKEN_FILE": str(tmp_path / "absent"),
        },
        home=tmp_path,
        is_installed=lambda _n: True,
    )
    (msg,) = plan.fatal
    assert "both WANDB_API_KEY and WANDB_IDENTITY_TOKEN_FILE are set" in msg, msg


@pytest.mark.parametrize("mode", ["offline", "dryrun"])
def test_an_absent_token_file_is_refused_offline_too(tmp_path, mode):
    """wandb 0.31.2 reads the token file in these modes too, and fails on a missing one."""
    plan = tracking.resolve(
        _WB,
        environ={
            "WANDB_MODE": mode,
            "WANDB_IDENTITY_TOKEN_FILE": str(tmp_path / "absent"),
        },
        home=tmp_path,
        is_installed=lambda _n: True,
    )
    assert plan.fatal and "which is not a file" in plan.fatal[0], plan.fatal


@pytest.mark.parametrize(
    "path",
    ["~/tok", "~nosuchuser_zz/tok", "/" + "a" * 5000, "DIR", "TOK ", " "],
    ids=["tilde", "tilde-nouser", "too-long", "directory", "trailing-space", "blank"],
)
def test_both_token_file_helpers_refuse_what_wandb_cannot_open(
    tmp_path, monkeypatch, path
):
    """wandb takes the path as written (no ~, no stripping) and opens a file; wandb_credentials,
    which resolve() reaches only past the first helper, must agree with it on its own.
    """
    (tmp_path / "tok").write_text("x")
    monkeypatch.setenv("HOME", str(tmp_path))
    value = {"DIR": str(tmp_path), "TOK ": str(tmp_path / "tok") + " "}.get(path, path)
    env = {"WANDB_IDENTITY_TOKEN_FILE": value}
    assert tracking.wandb_token_file_problem(env)
    ok, where = tracking.wandb_credentials(env, tmp_path)
    assert not ok and "which is not a file" in where, where


_TOKEN_LIKE = ".".join(["h" * 20, "p" * 40, "s" * 30])  # a JWT's shape: no "/"


@pytest.mark.parametrize(
    "value, shown",
    [
        (_TOKEN_LIKE, False),
        ("a" * 20 + "/" + "b" * 20 + "==", False),  # standard base64, an inner "/"
        ("https://host/path?token=" + "t" * 20, False),
        ("dir/tok", False),
        ("/" + "a" * 299, True),  # 300 characters: shown
        ("/" + "a" * 300, False),  # 301: hidden
        ("~/tok", True),
        ("./tok", True),
        ("../tok", True),
        (" /tok", True),  # a leading-space typo stays visible
    ],
    ids=[
        "token",
        "base64",
        "url",
        "relative-dir",
        "300",
        "301",
        "tilde",
        "dot",
        "dotdot",
        "leading-space",
    ],
)
def test_only_what_starts_like_a_path_is_echoed(tmp_path, value, shown):
    """A token, URL or other blob pasted into WANDB_IDENTITY_TOKEN_FILE must not reach the job
    log; a path is shown, so a typo in it can be seen. Both helpers agree."""
    env = {"WANDB_IDENTITY_TOKEN_FILE": value}
    for msg in (
        tracking.wandb_token_file_problem(env),
        tracking.wandb_credentials(env, tmp_path)[1],
    ):
        assert (repr(value) in msg) is shown, msg
        if not shown:
            assert value not in msg and f"{len(value)} characters" in msg, msg


_PW = "Not-In-The-Log-42"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("https://u:" + _PW + "@api.wandb.ai", "https://***@api.wandb.ai"),
        ("https://u@api.wandb.ai/x", "https://***@api.wandb.ai/x"),
        (
            "'https://u:pa/" + _PW + "@host' is not valid",
            "'https://***@host' is not valid",
        ),
        ("https://api.wandb.ai", "https://api.wandb.ai"),
        ("two: https://a:b@x and http://c:d@y", "two: https://***@x and http://***@y"),
    ],
    ids=["user-and-password", "user-only", "slash-in-password", "plain", "two"],
)
def test_redact_urls_replaces_the_userinfo(text, expected):
    """For text this module does not build, such as clearml's exceptions."""
    assert tracking.redact_urls(text) == expected


@pytest.mark.parametrize(
    "url, shown",
    [
        ("https://u:" + _PW + "@h", "'https://***@h'"),
        ("https://u:p@" + _PW + "@h", "'https://***@h'"),  # an "@" in the password
        ("https://u:" + _PW + "＠h", "'https://***@h'"),  # fullwidth, NFKC "@"
        ("https://u:" + _PW + "%40h", "'https://***@h'"),
        ("u:" + _PW + "@h", f"an address of {len(_PW) + 4} characters"),  # no scheme
        ("https://h?" + _PW + "@v2", "'https://***@v2'"),  # a "?" in the password
        ("https://h/team@v2", "'https://***@v2'"),  # an "@" anywhere counts
        ("https://h", "'https://h'"),
        (" https://h ", "' https://h '"),
        ("https://u:p'q\"r<s> t@h", "'https://***@h'"),
    ],
    ids=[
        "scheme",
        "at-in-password",
        "fullwidth",
        "percent-40",
        "no-scheme",
        "query-in-password",
        "path-at",
        "plain",
        "spaces",
        "quotes-and-space",
    ],
)
def test_an_address_is_shown_only_without_what_may_be_a_password(url, shown):
    assert tracking._shown_url(url) == shown


_LEAKY_ADDRESSES = [
    "https://user:" + _PW + "@api.wandb.ai",  # valid for wandb, which prints it
    "https://" + _PW + "@wandb.corp.example",  # a user only
    "https://user:p@" + _PW + "@wandb.corp.example",  # an "@" in the password
    "http://user:" + _PW + "@api.wandb.ai",
    "https://user:" + _PW + "@api.wandb.ai:99999",
    "https://user:" + _PW + "/rest@api.wandb.ai",  # the secret before a raw "/"
    "https://user:pa'" + _PW + "@api.wandb.ai",  # a quote
    "https://user:pa " + _PW + "@api.wandb.ai",  # whitespace
    "user:" + _PW + "@api.wandb.ai",  # no scheme
    "https://user:"
    + _PW
    + "@"
    + "x" * 60
    + ".example:99999/path",  # past pydantic's 50
    "ftp://user:" + _PW + "@wandb.corp.example",
    "https://user:" + _PW + "@forge.coreweave.com",
    "https://user:" + _PW + "＠wandb.corp.example",  # fullwidth "＠"
    "https://user:" + _PW + "%40wandb.corp.example",
    "https:/4A#" + _PW + "_B'?@h:99999:443/x",  # "#" and "?" in the password
    "ftp://user:/1: [" + _PW + "A&~)2\uff20h:99999/p",
]


def _plan_text(plan):
    out = []
    plan.report(out.append)
    return "\n".join([*plan.lines, *plan.fatal, *out])


@pytest.mark.parametrize(
    "use_wandb", [True, False], ids=["wandb-validator", "own-rules"]
)
@pytest.mark.parametrize("base_url", _LEAKY_ADDRESSES)
def test_an_address_with_a_user_or_password_is_refused_and_never_printed(
    tmp_path, monkeypatch, base_url, use_wandb
):
    """wandb prints the address it is given, so one with credentials in it is refused before
    anything prints it: with a key, with only a netrc entry, and with neither."""
    monkeypatch.setattr(tracking, "USE_WANDB_VALIDATOR", use_wandb)
    monkeypatch.chdir(tmp_path)
    for netrc, env in (
        (False, {"WANDB_BASE_URL": base_url, "WANDB_API_KEY": "k" * 40}),
        (True, {"WANDB_BASE_URL": base_url}),
        (False, {"WANDB_BASE_URL": base_url}),
    ):
        home = tmp_path / ("netrc" if netrc else "bare")
        home.mkdir(exist_ok=True)
        if netrc:
            (home / ".netrc").write_text("default login u password k\n")
        plan = tracking.resolve(
            _WB, environ=env, home=home, is_installed=lambda _n: True
        )
        text = _plan_text(plan)
        assert plan.fatal and "may hold a user or password" in text, text
        assert "from WANDB_BASE_URL" in text and "would refuse it" not in text, text
        assert _PW not in text, text


@pytest.mark.parametrize(
    "base_url",
    ["https://wandb.corp.example/team@v2", "https://wandb.corp.example/?next=a@b"],
    ids=["path", "query"],
)
def test_an_at_sign_anywhere_is_refused(tmp_path, monkeypatch, base_url):
    """A password may hold "/", "?" or "#", so no position of an "@" can be trusted; an "@"
    in a path or query is refused too, by choice."""
    monkeypatch.chdir(tmp_path)
    env = {"WANDB_BASE_URL": base_url, "WANDB_API_KEY": "k" * 40}
    plan = tracking.resolve(
        _WB, environ=env, home=tmp_path, is_installed=lambda _n: True
    )
    assert any("may hold a user or password" in f for f in plan.fatal), plan.fatal


@pytest.mark.parametrize(
    "use_wandb", [True, False], ids=["wandb-validator", "own-rules"]
)
def test_no_hostile_address_leaks_its_password(tmp_path, monkeypatch, use_wandb):
    """Seeded fuzz: passwords made of URL delimiters, quotes, spaces and lookalike "@"s, in
    WANDB_BASE_URL (with and without a key) and WANDB_APP_URL. None may reach any line.
    """
    import random

    monkeypatch.setattr(tracking, "USE_WANDB_VALIDATOR", use_wandb)
    monkeypatch.chdir(tmp_path)
    rng = random.Random(7)
    alphabet = "abc:/@?#%40'\" <>\\.-_~+=;,!$&()*[]\uff20AB12"
    mark = "ZQXJMARKQZ"
    for _ in range(400):
        noise = [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 6)))
            for _ in "ab"
        ]
        url = "".join(
            [
                rng.choice(["https://", "http://", "", "ftp://", "https:/", "//"]),
                rng.choice(["u:", "", "user:", "a@b:"]),
                noise[0] + mark + noise[1],
                rng.choice(["@", "\uff20", "%40", "@@"]),
                rng.choice(["api.wandb.ai", "wandb.corp.example", "h:99999", "x" * 60]),
                rng.choice(["", "/p", "/a@b", "?q=1", ":443/x"]),
            ]
        )
        for env in (
            {"WANDB_BASE_URL": url, "WANDB_API_KEY": "k" * 40},
            {"WANDB_BASE_URL": url},
            {"WANDB_APP_URL": url, "WANDB_API_KEY": "k" * 40},
        ):
            plan = tracking.resolve(
                _WB, environ=env, home=tmp_path, is_installed=lambda _n: True
            )
            assert mark not in _plan_text(plan), (url, _plan_text(plan))


def test_wandb_app_url_with_a_password_is_refused(tmp_path, monkeypatch):
    """wandb builds its run links from WANDB_APP_URL and prints them."""
    monkeypatch.chdir(tmp_path)
    env = {
        "WANDB_APP_URL": "https://user:" + _PW + "@app.example",
        "WANDB_API_KEY": "k" * 40,
    }
    plan = tracking.resolve(
        _WB, environ=env, home=tmp_path, is_installed=lambda _n: True
    )
    text = _plan_text(plan)
    assert "WANDB_APP_URL: 'https://***@app.example'" in text and _PW not in text, text


def _settings(tmp_path, body):
    (tmp_path / ".config" / "wandb").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".config" / "wandb" / "settings").write_text(body)


@pytest.mark.parametrize(
    "body, needle",
    [
        (
            "[default]\nbase_url = https://user:" + _PW + "@wandb.corp.example\n",
            "its base_url: 'https://***@wandb.corp.example' has an '@' in it",
        ),
        (
            "[default]\napp_url = https://user:" + _PW + "@app.example\n",
            "its app_url: 'https://***@app.example' has an '@' in it",
        ),
        (
            "[default]\nbase_url = https://user:p%40" + _PW + "@wandb.corp.example\n",
            "its base_url has a '%' in it",
        ),
        (
            "base_url = https://user:" + _PW + "@wandb.corp.example\n",
            "cannot be parsed",
        ),
    ],
    ids=["base-url", "app-url", "percent", "unparsable"],
)
@pytest.mark.parametrize(
    "env_url", [None, "https://api.wandb.ai"], ids=["no-env", "env-set"]
)
def test_a_settings_file_that_would_print_a_secret_is_refused(
    tmp_path, monkeypatch, body, needle, env_url
):
    """wandb reads both settings files on every run, whatever WANDB_BASE_URL says, and prints
    a line it cannot parse or a value it cannot interpolate."""
    monkeypatch.chdir(tmp_path)
    _settings(tmp_path, body)
    env = {"WANDB_API_KEY": "k" * 40}
    if env_url:
        env["WANDB_BASE_URL"] = env_url
    plan = tracking.resolve(
        _WB, environ=env, home=tmp_path, is_installed=lambda _n: True
    )
    text = _plan_text(plan)
    assert needle in text and _PW not in text, text


def test_a_workspace_settings_file_is_checked_too(tmp_path, monkeypatch):
    work = tmp_path / "work"
    (work / "wandb").mkdir(parents=True)
    (work / "wandb" / "settings").write_text(
        "[default]\nbase_url = https://user:" + _PW + "@wandb.corp.example\n"
    )
    monkeypatch.chdir(work)
    plan = tracking.resolve(
        _WB,
        environ={"WANDB_API_KEY": "k" * 40},
        home=tmp_path,
        is_installed=lambda _n: True,
    )
    text = _plan_text(plan)
    assert "may hold a user or password" in text and _PW not in text, text


class _Args:
    report_to: list = []

    def __init__(self, out):
        self.output_dir = str(out)


def _url_error(**_k):
    raise RuntimeError("login to https://user:" + _PW + "@clearml.corp.example failed")


def test_clearml_task_errors_are_shown_without_userinfo(tmp_path, capsys):
    out = tmp_path / "ckpt"
    out.mkdir()
    env = {"CLEARML_PROJECT": "p", "CLEARML_TASK": "t"}
    assert (
        tracking.Plan._continue_clearml_task(_Args(out), env, task_init=_url_error)
        is False
    )
    text = capsys.readouterr().out
    assert _PW not in text and "https://***@clearml.corp.example" in text, text


def test_clearml_continue_errors_are_shown_without_userinfo(tmp_path, capsys):
    out = tmp_path / "ckpt"
    out.mkdir()
    (out / tracking.Plan.CLEARML_ID_FILE).write_text("task-prior\n")
    env = {"CLEARML_PROJECT": "p", "CLEARML_TASK": "t"}
    tracking.Plan._continue_clearml_task(_Args(out), env, task_init=_url_error)
    text = capsys.readouterr().out
    assert "could not continue clearml task task-prior" in text, text
    assert _PW not in text, text


def test_clearml_import_errors_are_shown_without_userinfo(
    tmp_path, capsys, monkeypatch
):
    out = tmp_path / "ckpt"
    out.mkdir()

    class _Broken:
        def __getattr__(self, name):
            raise ImportError(
                "clearml: cannot reach https://user:" + _PW + "@clearml.corp.example"
            )

    monkeypatch.setitem(sys.modules, "clearml", _Broken())
    env = {"CLEARML_PROJECT": "p", "CLEARML_TASK": "t"}
    assert tracking.Plan._continue_clearml_task(_Args(out), env) is False
    text = capsys.readouterr().out
    assert "clearml import failed" in text and _PW not in text, text


def _resolve(tmp_path, env=None):
    return tracking.resolve(
        _WB,
        environ={"WANDB_API_KEY": "k" * 40, **(env or {})},
        home=tmp_path,
        is_installed=lambda _n: True,
    )


def _write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


@pytest.mark.parametrize("where", ["global", "workspace"])
@pytest.mark.parametrize("key", ["app_url", "app_url_override"])
def test_every_address_key_of_every_file_is_refused(tmp_path, monkeypatch, where, key):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    target = (
        work / "wandb" / "settings"
        if where == "workspace"
        else tmp_path / ".config" / "wandb" / "settings"
    )
    _write(target, f"[default]\n{key} = https://user:{_PW}@app.example\n")
    text = _plan_text(_resolve(tmp_path))
    assert f"its {key}: 'https://***@app.example' has an '@' in it" in text, text
    assert _PW not in text, text


@pytest.mark.parametrize("where", ["global", "workspace"])
def test_every_file_is_checked_for_interpolation_and_parse_errors(
    tmp_path, monkeypatch, where
):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    target = (
        work / "wandb" / "settings"
        if where == "workspace"
        else tmp_path / ".config" / "wandb" / "settings"
    )
    _write(target, "[default]\nentity = 100%" + _PW + "\n")
    text = _plan_text(_resolve(tmp_path))
    assert "has a '%' in it" in text and _PW not in text, text


def test_an_unparsable_file_without_an_at_sign_is_not_refused(tmp_path, monkeypatch):
    """wandb warns and ignores such a file; nothing in it can be a password."""
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".config" / "wandb" / "settings",
        "base_url = https://wandb.corp.example\n",
    )
    plan = _resolve(tmp_path)
    assert not plan.fatal, plan.fatal


def test_an_unparsable_file_with_a_fullwidth_at_sign_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".config" / "wandb" / "settings",
        f"base_url = https://user:{_PW}\uff20wandb.corp.example\n",
    )
    text = _plan_text(_resolve(tmp_path))
    assert "cannot be parsed" in text and _PW not in text, text


def test_the_app_url_is_checked_next_to_a_base_url(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {
        "WANDB_BASE_URL": "https://wandb.corp.example",
        "WANDB_APP_URL": f"https://user:{_PW}@app.example",
    }
    text = _plan_text(_resolve(tmp_path, env))
    assert "WANDB_APP_URL" in text and _PW not in text, text


@pytest.mark.parametrize(
    "url, shown",
    [
        (
            "https://u:p@sec ret",
            "an address of 19 characters",
        ),  # what follows the last "@" is not a host
        ("https://u:p@h:abc", "an address of 17 characters"),
        ("u:" + _PW + "/x://h@h", None),  # text before "://" is not a scheme
    ],
)
def test_the_shown_form_falls_back_to_the_length(url, shown):
    got = tracking._shown_url(url)
    assert got == (shown or f"an address of {len(url)} characters"), got
    assert _PW not in got


def test_the_hidden_workspace_file_is_the_one_wandb_reads(tmp_path, monkeypatch):
    """wandb reads <cwd>/.wandb/settings, and not <cwd>/wandb/settings, when <cwd>/.wandb exists."""
    work = tmp_path / "work"
    (work / ".wandb").mkdir(parents=True)
    monkeypatch.chdir(work)
    _write(
        work / ".wandb" / "settings",
        f"[default]\nbase_url = https://user:{_PW}@wandb.corp.example\n",
    )
    _write(work / "wandb" / "settings", "[default]\nmode = online\n")
    text = _plan_text(_resolve(tmp_path))
    assert "may hold a user or password" in text and _PW not in text, text


@pytest.mark.parametrize("name", ["WANDB_APP_URL_OVERRIDE", "WANDB_app_url_override"])
def test_the_other_names_wandb_reads_for_the_app_url(tmp_path, monkeypatch, name):
    """Settings.update_from_env_vars maps WANDB_<setting> in any case onto a setting."""
    monkeypatch.chdir(tmp_path)
    text = _plan_text(_resolve(tmp_path, {name: f"https://user:{_PW}@app.example"}))
    assert "may hold a user or password" in text and _PW not in text, text


def test_a_mistyped_key_cannot_carry_an_address_with_an_at_sign(tmp_path, monkeypatch):
    """`base_url https://...` (no "=") is the key `base_url https`; wandb prints its value as an unknown setting."""
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".config" / "wandb" / "settings",
        f"[default]\nbase_url https://user:{_PW}@wandb.corp.example\n",
    )
    text = _plan_text(_resolve(tmp_path))
    assert "a line that is not `key = value` has an '@' in it" in text, text
    assert "missing '='" in text and _PW not in text, text


@pytest.mark.parametrize("name", ["WANDB_Base_Url", "WANDB_base_url", "WANDB_BASE_url"])
@pytest.mark.parametrize("delim", ["@", "＠", "%40"])
def test_the_other_names_wandb_reads_for_the_server(tmp_path, monkeypatch, name, delim):
    monkeypatch.chdir(tmp_path)
    plan = _resolve(tmp_path, {name: f"https://user:{_PW}{delim}wandb.corp.example"})
    text = _plan_text(plan)
    assert f"{name}: 'https://***@wandb.corp.example' has an '@' in it" in text, text
    assert _PW not in text, text
    assert "WANDB_API_KEY or in the netrc" in text and "app's host" not in text, text
    assert "wandb prints the address it is given" in text, text
    assert not plan.enabled and not plan.lines, (plan.enabled, plan.lines)


@pytest.mark.parametrize("name", ["WANDB_APP_URL", "WANDB_APP_URL_OVERRIDE"])
@pytest.mark.parametrize("delim", ["@", "＠", "%40"])
def test_the_app_url_names_get_the_app_advice(tmp_path, monkeypatch, name, delim):
    monkeypatch.chdir(tmp_path)
    plan = _resolve(tmp_path, {name: f"https://user:{_PW}{delim}app.example"})
    text = _plan_text(plan)
    assert "Name the app's host only" in text and "WANDB_API_KEY" not in text, text
    assert _PW not in text and not plan.enabled and not plan.lines, text


@pytest.mark.parametrize(
    "key, advice, other",
    [
        ("base_url", "WANDB_API_KEY or in the netrc", "app's host"),
        ("app_url", "Name the app's host only", "WANDB_API_KEY"),
        ("app_url_override", "Name the app's host only", "WANDB_API_KEY"),
    ],
)
def test_the_advice_in_a_settings_refusal_fits_the_key(
    tmp_path, monkeypatch, key, advice, other
):
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".config" / "wandb" / "settings",
        f"[default]\n{key} = https://u:{_PW}@h.example\n",
    )
    text = _plan_text(_resolve(tmp_path))
    assert advice in text and other not in text and _PW not in text, text


def test_a_key_that_is_not_an_address_may_hold_an_at_sign(tmp_path, monkeypatch):
    """wandb does not print a valid proxy or an email; refusing them would break working configs."""
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".config" / "wandb" / "settings",
        "[default]\nhttps_proxy = http://user:pw@proxy.example:3128\nemail = a@b.example\n",
    )
    plan = _resolve(tmp_path)
    assert not plan.fatal, plan.fatal


def test_an_odd_key_is_never_echoed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".config" / "wandb" / "settings",
        f"[default]\nodd key {_PW}! = 100%\n",
    )
    text = _plan_text(_resolve(tmp_path))
    assert "has a '%' in it" in text and _PW.lower() not in text.lower(), text


def test_a_file_without_a_default_section_is_ignored(tmp_path, monkeypatch):
    """wandb reads only [default]; a base_url under another section is not used and not printed."""
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".config" / "wandb" / "settings",
        f"[other]\nbase_url = https://u:{_PW}@h.example\n",
    )
    plan = _resolve(tmp_path)
    assert not plan.fatal, plan.fatal


def test_wandb_credentials_does_not_echo_an_address_with_credentials(tmp_path):
    ok, where = tracking.wandb_credentials(
        {"WANDB_BASE_URL": f"https://u:{_PW}@h.example"}, tmp_path
    )
    assert not ok and _PW not in where and "***" in where, where


@pytest.mark.parametrize("key", ["baseurl", "server", "api_key_url"])
def test_an_unknown_key_with_an_at_sign_is_refused(tmp_path, monkeypatch, key):
    """wandb prints a key it does not know with its value ("Extra inputs are not permitted")."""
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".config" / "wandb" / "settings",
        f"[default]\n{key} = https://u:{_PW}@h.example\n",
    )
    text = _plan_text(_resolve(tmp_path))
    assert f"its {key}: 'https://***@h.example' has an '@' in it" in text, text
    assert _PW not in text, text


@pytest.mark.parametrize(
    "value",
    ["http://user:" + _PW + "@proxy.example:99999", "user:" + _PW + "@proxy"],
    ids=["bad-port", "no-scheme"],
)
@pytest.mark.parametrize("where", ["env", "file"])
def test_an_invalid_proxy_with_a_password_is_refused(
    tmp_path, monkeypatch, value, where
):
    """wandb prints a proxy only when its validator rejects it, and then quotes the value."""
    monkeypatch.chdir(tmp_path)
    env = {}
    if where == "env":
        env["WANDB_HTTPS_PROXY"] = value
    else:
        _write(
            tmp_path / ".config" / "wandb" / "settings",
            f"[default]\nhttps_proxy = {value}\n",
        )
    plan = _resolve(tmp_path, env)
    text = _plan_text(plan)
    assert "rejects it as a proxy" in text and _PW not in text, text


@pytest.mark.parametrize("where", ["env", "file"])
def test_a_valid_proxy_with_a_password_is_kept(tmp_path, monkeypatch, where):
    """An authenticated proxy is a working setup, and wandb does not print a valid one."""
    monkeypatch.chdir(tmp_path)
    value = "http://user:pw@proxy.example:3128"
    env = {}
    if where == "env":
        env["WANDB_HTTP_PROXY"] = value
    else:
        _write(
            tmp_path / ".config" / "wandb" / "settings",
            f"[default]\nhttp_proxy = {value}\n",
        )
    assert not _resolve(tmp_path, env).fatal


def test_a_server_name_wandb_reads_but_this_check_does_not_is_refused(
    tmp_path, monkeypatch
):
    """wandb takes WANDB_Base_Url as its server; the check reads WANDB_BASE_URL, so the two
    would not agree on which server is checked."""
    monkeypatch.chdir(tmp_path)
    plan = _resolve(tmp_path, {"WANDB_Base_Url": "https://wandb.corp.example"})
    assert plan.fatal and "Unset WANDB_Base_Url" in plan.fatal[0], plan.fatal


def test_a_lowercase_prefix_is_not_a_wandb_name(tmp_path, monkeypatch):
    """wandb maps only names that start with WANDB_ exactly."""
    monkeypatch.chdir(tmp_path)
    plan = _resolve(tmp_path, {"wandb_base_url": "https://u:" + _PW + "@h.example"})
    assert not plan.fatal, plan.fatal


def test_report_to_message_names_the_switch(capsys):
    class _A:
        report_to = ["tensorboard", "wandb"]
        output_dir = ""

    tracking.Plan().apply(_A(), environ={})
    out = capsys.readouterr().out
    assert (
        "chosen by TRACKING_TOOL (recipe) or tracking.tool (step), which is none now; "
        "set it there instead." in out
    ), out


def test_the_switch_is_named_by_what_a_user_sets(tmp_path):
    def installed(_n):
        return True

    msgs = [
        tracking.resolve({"tracking_tool": "mlflow"}, environ={}, home=tmp_path).fatal[
            0
        ],
        tracking.resolve({"wandb_project": "p"}, environ={}, home=tmp_path).fatal[0],
        tracking.resolve(
            {**_WB, "clearml_project": "c"},
            environ={},
            home=tmp_path,
            is_installed=installed,
        ).fatal[0],
        tracking.resolve(
            _WB, environ={}, home=tmp_path, is_installed=lambda _n: False
        ).fatal[0],
    ]
    for m in msgs:
        assert "TRACKING_TOOL (recipe) or tracking.tool (step)" in m, m
        assert "tracking_tool" not in m, m
    off = tracking.resolve({}, environ={}, home=tmp_path).lines[0]
    assert "no tracking tool set" in off and "tracking_tool" not in off


class _StubTask:
    """clearml's StubObject: every attribute is the stub itself, so its id is no str."""

    def __call__(self, *a, **k):
        return self

    def __getattr__(self, name):
        return self


@pytest.mark.parametrize("prior", [None, "task-prior"])
def test_a_stub_task_is_a_refusal_and_leaves_the_id_file_alone(tmp_path, prior, capsys):
    out = tmp_path / "ckpt"
    out.mkdir()
    id_file = out / tracking.Plan.CLEARML_ID_FILE
    if prior:
        id_file.write_text(prior + "\n")

    class _Args:
        report_to: list = []
        output_dir = str(out)

    env = {"CLEARML_PROJECT": "p", "CLEARML_TASK": "t"}
    ok = tracking.Plan._continue_clearml_task(
        _Args(), env, task_init=lambda **_k: _StubTask()
    )
    assert ok is False
    assert (id_file.read_text().strip() if id_file.exists() else None) == prior
    text = capsys.readouterr().out
    assert "returned no usable task (_StubTask)" in text, text
    assert "CLEARML_IGNORE_MISSING_CONFIG" in text, text
    # On the prior path the continue attempt is reported first, then the fresh call's error.
    assert ("could not continue clearml task task-prior" in text) is bool(prior), text


def test_no_wandb_credentials_still_get_the_api_key_hint(tmp_path):
    plan = tracking.resolve(
        {"tracking_tool": "wandb", "wandb_entity": "e", "wandb_project": "p"},
        environ={},
        home=tmp_path,
        is_installed=lambda _n: True,
    )
    (msg,) = plan.fatal
    assert "Give the run WANDB_API_KEY" in msg and "could not read" not in msg


def test_no_credentials_says_where_to_set_them_and_that_the_run_is_refused():
    plan = tracking.resolve(
        {"tracking_tool": "clearml", "clearml_project": "p"},
        environ={},
        home=Path("/nonexistent"),
        is_installed=lambda _n: True,
        clearml_probe_fn=lambda e, h: {
            "public": True,
            "token": False,
            "access": False,
            "secret": False,
        },
    )
    (msg,) = plan.fatal
    assert "TRACKING_SECRETS" in msg and "could not load" not in msg
    assert "refused" in msg and "tracking_tool" not in msg


def test_the_key_list_is_trackings_own():
    assert tracking.ALL_CONFIG_FIELDS == _TRACKING_KEYS


def _custom_arguments_fields(path):
    tree = ast.parse(path.read_text())
    [cls] = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "CustomArguments"
    ]
    return {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)}


@pytest.mark.parametrize("trainer", ["gold.py", "sft.py"])
def test_every_tracking_key_is_a_trainer_field(trainer):
    """TrlParser rejects an unknown top-level key, so a key the renderer emits must be a field.
    Read from the source, since the trainers need torch and trl to import."""
    missing = set(tracking.ALL_CONFIG_FIELDS) - _custom_arguments_fields(_PKG / trainer)
    assert not missing, f"{trainer} CustomArguments lacks {sorted(missing)}"


def _render_run(tracking_block):
    from jinja2 import Template

    step = yaml.safe_load(_STEP.read_text())
    script = step["environment_configs"]["Skypilot"]["launchers"]["gold"]["config"][
        "run"
    ]
    config = dict(step["config"])
    config["tracking"] = dict(config["tracking"], **tracking_block)
    bindings = {
        "student": {"binding": {"path": "/models/student"}},
        "teacher": {"binding": {"path": "/models/teacher"}},
        "corpus": {"binding": {"path": "/data/corpus/train.jsonl"}},
    }
    return Template(script).render(config=config, bindings=bindings)


class TestTemplate:
    def test_tracking_defaults_to_off(self):
        step = yaml.safe_load(_STEP.read_text())
        assert step["config"]["tracking"] == {
            "tool": "",
            "clearml_project": "",
            "clearml_run_name": "",
            "wandb_entity": "",
            "wandb_project": "",
            "wandb_run_name": "",
        }

    def test_nothing_set_passes_no_tracking_flag(self):
        assert "--tracking-tool" not in _render_run({})
        assert "--wandb-project" not in _render_run({})

    def test_a_chosen_tool_passes_every_tracking_flag(self):
        script = _render_run(
            {"tool": "wandb", "wandb_entity": "ibm", "wandb_project": "kd"}
        )
        for flag, value in (
            ("--tracking-tool", "wandb"),
            ("--wandb-entity", "ibm"),
            ("--wandb-project", "kd"),
            ("--clearml-project", ""),
        ):
            assert f'{flag} "{value}"' in script

    @pytest.mark.parametrize("step", ["logit-distill", "student-sft"])
    @pytest.mark.parametrize(
        "block,needle",
        [
            ({"clearml_project": "d"}, "tracking.tool is not"),
            ({"tool": "none", "wandb_project": "p"}, "tracking.tool is not"),
            ({"tool": "mlflow"}, "must be wandb, clearml or none"),
            (
                {
                    "tool": "wandb",
                    "wandb_entity": "e",
                    "wandb_project": "p",
                    "clearml_project": "d",
                },
                "clearml keys",
            ),
            (
                {"tool": "clearml", "clearml_project": "d", "wandb_entity": "e"},
                "wandb keys",
            ),
            ({"tool": "wandb", "wandb_project": "p"}, "needs tracking.wandb_entity"),
            ({"tool": "clearml"}, "needs tracking.clearml_project"),
            # Every key that reaches the shell, with every refused character.
            *[
                (
                    {
                        **(
                            {"tool": "wandb", "wandb_entity": "e", "wandb_project": "p"}
                            if _k.startswith("wandb")
                            else {"tool": "clearml", "clearml_project": "d"}
                        ),
                        _k: "x" + bad,
                    },
                    f"tracking.{_k} must not contain",
                )
                for _k in (
                    "clearml_project",
                    "clearml_run_name",
                    "wandb_entity",
                    "wandb_project",
                    "wandb_run_name",
                )
                for bad in ('"', "$HOME", "`id`", "\\", "\n")
            ],
        ],
    )
    def test_a_bad_tracking_block_is_refused_when_gbserver_renders_it(
        self, step, block, needle
    ):
        """Breaking in #752: a block with keys and no tool, as every block before it was, fails
        when gbserver renders the run block (strict, with its raise_error), before any launch.
        """
        # gbserver is in the repo venv (the step suite), not in the image (test-in-image).
        fill_template = pytest.importorskip("gbserver.utils.template").fill_template

        template = _HERE.parent.parent.parent / step / "skypilot" / "step-template.yaml"
        doc = yaml.safe_load(template.read_text())
        launchers = doc["environment_configs"]["Skypilot"]["launchers"]
        (launcher,) = launchers.values()
        config = dict(doc["config"])
        config["tracking"] = dict(config["tracking"], **block)
        with pytest.raises(RuntimeError) as err:
            fill_template(
                launcher["config"]["run"],
                {"config": config, "bindings": {}},
                strict=True,
            )
        # fill_template wraps the template's own error; gbserver logs the cause as the reason.
        assert isinstance(err.value.__cause__, ValueError), err.value.__cause__
        assert needle in str(err.value.__cause__), err.value.__cause__

    @pytest.mark.parametrize("step", ["logit-distill", "student-sft"])
    @pytest.mark.parametrize(
        "block",
        [
            {},
            {"tool": "none"},
            {"tool": "wandb", "wandb_entity": "e", "wandb_project": "p"},
            {"tool": "ClearML", "clearml_project": "d"},
        ],
    )
    def test_a_good_tracking_block_passes_the_render_guard(self, step, block):
        from jinja2 import Environment

        template = _HERE.parent.parent.parent / step / "skypilot" / "step-template.yaml"
        doc = yaml.safe_load(template.read_text())
        (launcher,) = doc["environment_configs"]["Skypilot"]["launchers"].values()
        run = launcher["config"]["run"]
        guard = run[: run.index('{% if _tool == "clearml" and not')]
        guard += run[len(guard) :].split("\n", 1)[0]
        config = dict(doc["config"])
        config["tracking"] = dict(config["tracking"], **block)

        def refuse(msg):
            raise AssertionError(msg)

        env = Environment()
        env.globals["raise_error"] = refuse
        env.from_string(guard).render(config=config)

    def test_the_rendered_script_is_still_valid_bash(self):
        script = _render_run({"tool": "clearml", "clearml_project": "d"})
        result = subprocess.run(
            ["bash", "-n"], input=script, capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr


class TestRenderer:
    _REQUIRED = [
        "--model-name-or-path",
        "/m/student",
        "--teacher-model-name-or-path",
        "/m/teacher",
        "--dataset-name",
        "/d/train.jsonl",
    ]

    def _render(self, tmp_path, *extra):
        out = tmp_path / "gold.yaml"
        cmd = [sys.executable, str(_RENDER), "--output", str(out), "--total-nodes", "1"]
        result = subprocess.run(
            cmd + self._REQUIRED + list(extra),
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return yaml.safe_load(out.read_text())

    def test_no_tracking_key_is_emitted_when_none_is_set(self, tmp_path):
        cfg = self._render(tmp_path)
        assert not set(_TRACKING_KEYS) & set(cfg)

    def test_set_keys_are_emitted_stripped_and_empty_ones_are_not(self, tmp_path):
        cfg = self._render(
            tmp_path,
            "--tracking-tool",
            " clearml ",
            "--clearml-project",
            "distill",
            "--wandb-entity",
            "  ",
        )
        assert cfg["tracking_tool"] == "clearml"
        assert cfg["clearml_project"] == "distill"
        assert "wandb_entity" not in cfg and "clearml_run_name" not in cfg


# ─── Against the real libraries (the GPU image; skipped where they are not installed) ─────────

_CORP = "https://corp:8008"
_KEYS = 'credentials { access_key: "AK", secret_key: "SK" }'

# (case, files under HOME (or under the config dir), environment, clearml's API server, credentials)
_CLEARML_CASES = [
    ("nothing", {}, {}, "https://api.clear.ml", False),
    (
        "nested api_server and keys",
        {"clearml.conf": f"api {{\n  api_server: {_CORP}\n  {_KEYS}\n}}\n"},
        {},
        _CORP,
        True,
    ),
    (
        "dotted keys",
        {
            "clearml.conf": f'api.api_server: "{_CORP}"\napi.credentials.access_key: "AK"\napi.credentials.secret_key: "SK"\n'
        },
        {},
        _CORP,
        True,
    ),
    (
        "one-line block",
        {"clearml.conf": f'api {{ api_server: "{_CORP}", {_KEYS} }}\n'},
        {},
        _CORP,
        True,
    ),
    (
        "UI layout, quoted names and =",
        {
            "clearml.conf": f'api {{\n  web_server: https://corp:8080\n  api_server: {_CORP}\n  credentials {{\n    "access_key" = "AK"\n    "secret_key" = "SK"\n  }}\n}}\n'
        },
        {},
        _CORP,
        True,
    ),
    (
        "legacy api.host",
        {"clearml.conf": f"api {{\n  host: {_CORP}\n  {_KEYS}\n}}\n"},
        {},
        _CORP,
        True,
    ),
    (
        "commented-out server and keys",
        {
            "clearml.conf": f'api {{\n  # api_server: {_CORP}\n  credentials {{\n    # access_key: "AK"\n    # secret_key: "SK"\n  }}\n}}\n'
        },
        {},
        "https://api.clear.ml",
        False,
    ),
    (
        "empty keys",
        {
            "clearml.conf": 'api {\n  credentials { access_key: "", secret_key: "" }\n}\n'
        },
        {},
        "https://api.clear.ml",
        False,
    ),
    (
        "one key only",
        {"clearml.conf": 'api {\n  credentials { access_key: "AK" }\n}\n'},
        {},
        "https://api.clear.ml",
        False,
    ),
    (
        "an S3 host is not the API server",
        {
            "clearml.conf": f'api {{ {_KEYS} }}\nsdk {{ aws {{ s3 {{ credentials: [ {{ host: "minio:9000", key: "k", secret: "s" }} ] }} }} }}\n'
        },
        {},
        "https://api.clear.ml",
        True,
    ),
    (
        "trains.conf",
        {"trains.conf": f"api {{\n  api_server: {_CORP}\n  {_KEYS}\n}}\n"},
        {},
        _CORP,
        True,
    ),
    (
        "~/.clearml.conf is not read",
        {".clearml.conf": f"api {{\n  api_server: {_CORP}\n  {_KEYS}\n}}\n"},
        {},
        "https://api.clear.ml",
        False,
    ),
    (
        "keys in the environment",
        {},
        {"CLEARML_API_ACCESS_KEY": "a", "CLEARML_API_SECRET_KEY": "b"},
        "https://api.clear.ml",
        True,
    ),
    (
        "TRAINS_ key aliases",
        {},
        {"TRAINS_API_ACCESS_KEY": "a", "TRAINS_API_SECRET_KEY": "b"},
        "https://api.clear.ml",
        True,
    ),
    (
        "CLEARML_AUTH_TOKEN",
        {},
        {"CLEARML_AUTH_TOKEN": "t"},
        "https://api.clear.ml",
        True,
    ),
    (
        "mixed: server from the file, keys from the environment",
        {"clearml.conf": f"api {{\n  api_server: {_CORP}\n}}\n"},
        {"CLEARML_API_ACCESS_KEY": "a", "CLEARML_API_SECRET_KEY": "b"},
        _CORP,
        True,
    ),
    (
        "mixed: CLEARML_API_HOST over the file's server",
        {"clearml.conf": f"api {{\n  api_server: {_CORP}\n  {_KEYS}\n}}\n"},
        {"CLEARML_API_HOST": "https://env-host:8008"},
        "https://env-host:8008",
        True,
    ),
    (
        "CLEARML_CONFIG_FILE replaces the home files",
        {
            "clearml.conf": f"api {{\n  api_server: {_CORP}\n  {_KEYS}\n}}\n",
            "other.conf": 'api { credentials { access_key: "AK" } }\n',
        },
        {"CLEARML_CONFIG_FILE": "{home}/other.conf"},
        "https://api.clear.ml",
        False,
    ),
    (
        "CLEARML_CONFIG_PATH",
        {
            "cfg/default/api.conf": f'api_server: {_CORP}\ncredentials {{ access_key: "AK", secret_key: "SK" }}\n'
        },
        {"CLEARML_CONFIG_PATH": "{home}/cfg"},
        _CORP,
        True,
    ),
]


_RESOLVE_HOST = (
    "from clearml.config import config_obj as c; "
    "from clearml.backend_api.session.session import Session; "
    "print(Session.get_api_server_host(c))"
)


def _clearml_api_host(environ, home):
    """The API server clearml itself resolves, read directly (the test may see URLs; the probe
    may not print them)."""
    import subprocess

    result = subprocess.run(
        [sys.executable, "-I", "-c", _RESOLVE_HOST],
        env={**environ, "HOME": str(home)},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip().splitlines()[-1]


def _home_with(tmp_path, files):
    home = tmp_path / "home"
    home.mkdir()
    for rel, text in files.items():
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text(text)
    return home


@pytest.mark.parametrize(
    "name,files,env,api,keyed", _CLEARML_CASES, ids=[c[0] for c in _CLEARML_CASES]
)
def test_clearml_server_and_credentials_follow_clearml(
    tmp_path, name, files, env, api, keyed
):
    """clearml_probe() is clearml's own loader; tracking must report what it resolves (public
    or self-hosted), set no ClearML server of its own (a set CLEARML_API_HOST would override a
    self-hosted one), and call it credentials exactly when clearml can log in."""
    pytest.importorskip("clearml")
    home = _home_with(tmp_path, files)
    environ = {k: v.format(home=home) for k, v in env.items()}
    environ["PATH"] = "/usr/bin:/bin"
    assert _clearml_api_host(environ, home) == api
    probe = tracking.clearml_probe(environ, home)
    assert probe and "error" not in probe, probe
    assert probe["public"] is (api == "https://api.clear.ml"), probe
    plan = tracking.resolve(
        {"tracking_tool": "clearml", "clearml_project": "p"}, environ=environ, home=home
    )
    assert not any(
        k in plan.env
        for k in ("CLEARML_API_HOST", "CLEARML_WEB_HOST", "CLEARML_FILES_HOST")
    )
    assert (plan.enabled == ("clearml",)) is keyed, plan.lines
    # A chosen tool without credentials is refused, and says which server it looked at.
    assert bool(plan.fatal) is (not keyed), plan.fatal
    where = "public ClearML server" if api == "https://api.clear.ml" else "self-hosted"
    assert any(where in line for line in plan.lines + plan.fatal), plan.lines


def test_the_probe_prints_booleans_only(tmp_path):
    """A server URL can carry userinfo, and an error message can quote the config: the probe's
    output is booleans, or an exception's type name, and nothing else."""
    pytest.importorskip("clearml")
    import subprocess

    home = _home_with(
        tmp_path,
        {
            "clearml.conf": 'api.api_server: "https://leakuser:leakpass@corp:8008"\n'
            'api.credentials.access_key: "AKSECRETVALUE"\napi.credentials.secret_key: "SKSECRETVALUE"\n'
        },
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", tracking._CLEARML_PROBE],
        env={"PATH": "/usr/bin:/bin", "HOME": str(home)},
        capture_output=True,
        text=True,
        check=False,
    )
    for secret in ("leakuser", "leakpass", "corp", "AKSECRETVALUE", "SKSECRETVALUE"):
        assert secret not in result.stdout, result.stdout
    probe = tracking.clearml_probe({"PATH": "/usr/bin:/bin"}, home)
    assert set(probe) == {"public", "token", "access", "secret"}, probe
    assert all(isinstance(v, bool) for v in probe.values()), probe

    (home / "clearml.conf").write_text('api { api_server: "https://leakuser@corp" \n')
    probe = tracking.clearml_probe({"PATH": "/usr/bin:/bin"}, home)
    assert set(probe) == {"error"} and "leak" not in probe["error"], probe
    assert probe["error"].isidentifier(), probe


def test_a_chosen_but_missing_clearml_is_fatal_on_the_real_path():
    """Where clearml is not installed there is no probe at all; resolve() must still refuse,
    not report 'off'."""
    import importlib.util

    if importlib.util.find_spec("clearml") is not None:
        pytest.skip("clearml is installed here")
    plan = tracking.resolve(
        {"tracking_tool": "clearml", "clearml_project": "p"},
        environ={"CLEARML_API_ACCESS_KEY": "a", "CLEARML_API_SECRET_KEY": "b"},
        home=Path("/nonexistent"),
    )
    assert not plan.enabled and any(
        "not installed" in f for f in plan.fatal
    ), plan.lines


def test_a_self_hosted_server_keeps_its_server_through_apply(tmp_path):
    """The review's reproduction: a dotted self-hosted config keeps its server after apply()."""
    pytest.importorskip("clearml")
    home = _home_with(
        tmp_path,
        {
            "clearml.conf": f'api.api_server: "{_CORP}"\napi.credentials.access_key: "AK"\napi.credentials.secret_key: "SK"\n'
        },
    )
    environ = {"PATH": "/usr/bin:/bin"}
    plan = tracking.resolve(
        {"tracking_tool": "clearml", "clearml_project": "p"}, environ=environ, home=home
    )

    class Args:
        report_to = []
        run_name = "x"

    env = dict(environ)
    plan.apply(Args(), env, task_init=lambda **kw: type("T", (), {"id": "t1"})())
    assert _clearml_api_host(env, home) == _CORP


_URLS = [
    "https://api.wandb.ai",
    "https://api.wandb.ai/",
    "https://api.forge.coreweave.com",
    "https://forge.coreweave.com/api/wandb",
    "https://forge.coreweave.com/api/wandb/",
    "https://api.forge.coreweave.com:443",
    "http://forge.coreweave.com/api/wandb",
    "https://forge.coreweave.com",
    "https://forge.coreweave.com:443/api/wandb",
    "https://wandb.corp.example:8080",
    "http://wandb.corp.example",
    "https://API.WANDB.AI",
    "https://user@wandb.corp.example",
    "https://wandb.corp.example:99999",
    "https://wandb corp.example",
    "https://api.wandb.ai:443",
    "ftp://wandb.corp.example",
    " https://wandb.corp.example ",
    "https://wandb.corp.example ",
    "https://wandb.corp.example/path",
    "https://api.wandb.ai.evil.com",
    "https://app.wandb.ai",
    "http://api.wandb.ai",
    "api.wandb.ai",
]


@pytest.mark.parametrize("url", _URLS)
def test_the_server_check_matches_wandbs_own(url):
    """Both of this module's validators -- wandb's Settings, used where wandb is installed, and
    the fallback written against 0.31.2 -- give wandb 0.31.2's verdict and normalised URL.
    """
    wandb = pytest.importorskip("wandb")
    if wandb.__version__ != "0.31.2":
        pytest.skip(f"written against wandb 0.31.2, not {wandb.__version__}")
    from wandb.sdk.wandb_settings import Settings

    try:
        want = Settings(base_url=url).base_url
    except Exception:  # noqa: BLE001
        want = None
    if "@" in url:
        # The one deliberate difference: wandb accepts a user in the address, and prints the
        # address it is given, so this module refuses it (#823).
        want = None
    for use_wandb in (True, False):
        tracking.USE_WANDB_VALIDATOR = use_wandb
        try:
            got = tracking.wandb_normalize_base_url(url)
        except ValueError:
            got = None
        finally:
            tracking.USE_WANDB_VALIDATOR = True
        assert got == want, (use_wandb, url, got, want)


def test_the_netrc_lookup_matches_wandbs_own(tmp_path):
    """The self-test's parity table, against wandb 0.31.2's own wbnetrc rather than letters."""
    wandb = pytest.importorskip("wandb")
    if wandb.__version__ != "0.31.2":
        pytest.skip(f"written against wandb 0.31.2, not {wandb.__version__}")
    import os

    from wandb.sdk.lib.wbauth import wbnetrc
    from wandb.sdk.lib.wbauth.host_url import HostUrl

    pw = "0123456789abcdef0123456789abcdef01234567"
    netrcs = [
        f"machine api.wandb.ai\n  login user\n  password {pw}\n",
        f"machine api.forge.coreweave.com login u password {pw}\n",
        f"default login u password {pw}\n",
        f'machine "api.wandb.ai" login u password {pw}\n',
        "machine api.forge.coreweave.com login u\nmachine github.com login x password y\n",
        f"machine api.forge.coreweave.com login u\ndefault login u password {pw}\n",
        f"machine API.WANDB.AI login u password {pw}\n",
        f"# a comment\nmachine api.wandb.ai login u password {pw}\n",
        f"machine api.wandb.ai login u password {pw}\nmacdef init\ncd /\n\n",
    ]
    bases = [
        None,
        "https://api.forge.coreweave.com",
        "https://api.forge.coreweave.com:443",
        "https://forge.coreweave.com/api/wandb",
        "https://wandb.corp.example",
    ]
    saved = os.environ.get("NETRC")
    try:
        for text in netrcs:
            (tmp_path / "netrc").write_text(text)
            os.environ["NETRC"] = str(tmp_path / "netrc")
            for base in bases:
                env = {"NETRC": str(tmp_path / "netrc")}
                if base:
                    env["WANDB_BASE_URL"] = base
                theirs = (
                    wbnetrc.read_netrc_auth_with_source(
                        host=HostUrl(base or tracking.WANDB_DEFAULT_BASE_URL)
                    )
                    is not None
                )
                ours = tracking.wandb_credentials(env, tmp_path)[0]
                assert ours == theirs, (text, base, ours, theirs)
    finally:
        if saved is None:
            os.environ.pop("NETRC", None)
        else:
            os.environ["NETRC"] = saved


@pytest.mark.parametrize(
    "value",
    ["https://user:" + _PW + "@h.example", "user:" + _PW + "@h", "x" * 129 + "@" + _PW],
    ids=["url", "no-scheme", "too-long"],
)
def test_a_project_name_wandb_rejects_is_refused_when_it_has_an_at_sign(
    tmp_path, monkeypatch, value
):
    """wandb prints an invalid project name (its UsageError quotes the value); an "@" alone is fine."""
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".config" / "wandb" / "settings", f"[default]\nproject = {value}\n"
    )
    text = _plan_text(_resolve(tmp_path))
    assert "its project:" in text and "project name" in text and _PW not in text, text
