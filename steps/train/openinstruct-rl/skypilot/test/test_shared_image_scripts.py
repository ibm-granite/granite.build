# SPDX-License-Identifier: Apache-2.0

"""steps/train/shared's image scripts, offline: compile_overrides.py's parsing and
scan_baseline.py's report reading. They serve both trainer images; the tests live
here, next to the image that runs vLLM.

compile_overrides.py's resolution needs uv, GitHub and PyPI; `make overrides` runs it,
and test_dockerfile.py checks its committed output.
"""

import datetime
import importlib.util
import json
import pathlib

import pytest

_SHARED = pathlib.Path(__file__).resolve().parents[3] / "shared"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _SHARED / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


co = _load("compile_overrides")
sb = _load("scan_baseline")


class TestCompileOverrides:
    def test_read_pins(self, tmp_path):
        p = tmp_path / "r.in"
        p.write_text("# c\nPyJWT==2.14.0  # why\n\nopentelemetry_api==1.43.0\n")
        assert co.read_pins(p) == {"pyjwt": "2.14.0", "opentelemetry-api": "1.43.0"}

    @pytest.mark.parametrize("line", ["litellm>=1.95.0", "litellm", "-e ."])
    def test_read_pins_refuses_a_range(self, tmp_path, line):
        p = tmp_path / "r.in"
        p.write_text(line + "\n")
        with pytest.raises(SystemExit, match="not a name==version pin"):
            co.read_pins(p)

    def test_locked_keeps_the_x86_linux_line(self):
        export = "\n".join(
            [
                "torch==2.10.0 ; sys_platform == 'darwin'",
                "torch==2.10.0+cu128 ; platform_machine == 'x86_64' and sys_platform == 'linux'",
                "torch==2.10.0+cu130 ; platform_machine == 'aarch64' and sys_platform == 'linux'",
                "Pillow==12.1.0 ; (platform_machine == 'aarch64' and sys_platform == 'linux')"
                " or (platform_machine == 'x86_64' and sys_platform == 'linux')",
                "six==1.17.0",
                "    # via foo",
            ]
        )
        assert co.locked(export) == {
            "torch": "2.10.0+cu128",
            "pillow": "12.1.0",
            "six": "1.17.0",
        }

    @pytest.mark.parametrize(
        "marker,holds",
        [
            ("", True),
            ("platform_machine == 'x86_64' and sys_platform == 'linux'", True),
            ("python_version >= '3.12'", True),
            ("sys_platform != 'win32'", True),
            # A substring match takes these as linux x86_64; they are not.
            ("platform_machine != 'x86_64'", False),
            ("sys_platform == 'darwin' and python_version >= '3.12'", False),
            ("python_version < '3.12'", False),
            ("platform_machine == 'aarch64' or sys_platform == 'win32'", False),
        ],
    )
    def test_x86_linux_evaluates_the_marker(self, marker, holds):
        assert co.x86_linux(marker) is holds

    def test_a_hashing_failure_names_a_local_version(self, monkeypatch, tmp_path):
        class Failed:
            returncode, stderr = 1, "no matching distribution"

        monkeypatch.setattr(co, "uv", lambda *a, **k: Failed())
        with pytest.raises(SystemExit) as e:
            co.hash_delta(tmp_path, {"torch": "2.10.0+cu128", "six": "1.17.0"})
        assert "torch==2.10.0+cu128" in str(e.value)
        assert "PyPI" in str(e.value)

    def test_commit_must_be_a_full_sha(self, tmp_path, capsys):
        with pytest.raises(SystemExit):
            co.main(["--commit", "26de996", "--in", "a", "--out", "b"])
        assert "full 40-character sha" in capsys.readouterr().err


class TestScanBaseline:
    _TRIVY = {
        "Results": [
            {
                "Vulnerabilities": [
                    {
                        "VulnerabilityID": "CVE-2026-1",
                        "PkgName": "libfoo",
                        "InstalledVersion": "1.0",
                        "PkgIdentifier": {
                            "PURL": "pkg:deb/ubuntu/libfoo@1.0?arch=amd64&distro=ubuntu-22.04"
                        },
                    },
                    {
                        "VulnerabilityID": "CVE-2026-1",
                        "PkgName": "libfoo2",
                        "InstalledVersion": "2.0",
                    },
                ]
            },
            {"Vulnerabilities": None},
        ]
    }
    _OSV = {
        "results": [
            {
                "packages": [
                    {
                        "package": {
                            "name": "Some_Pkg",
                            "version": "1.2",
                            "ecosystem": "PyPI",
                        },
                        "groups": [
                            {
                                "ids": ["GHSA-aaaa"],
                                "aliases": ["CVE-2026-9", "GHSA-aaaa"],
                                "max_severity": "7.5",
                            },
                            {"ids": ["GHSA-low"], "max_severity": "5.0"},
                            {"ids": ["GHSA-unscored"], "max_severity": ""},
                        ],
                    },
                    {
                        "package": {"name": "x", "version": "1", "ecosystem": "npm"},
                        "groups": [{"ids": ["GHSA-npm"], "max_severity": "9.8"}],
                    },
                ]
            }
        ]
    }

    def test_trivy_findings_drop_qualifiers(self):
        assert sb.trivy_findings(self._TRIVY) == {
            "CVE-2026-1": {
                "pkg:deb/ubuntu/libfoo@1.0",
                "pkg:generic/libfoo2@2.0",
            }
        }

    def test_osv_findings_high_and_unscored_pypi_only(self):
        purl = "pkg:pypi/some-pkg@1.2"
        assert sb.osv_findings(self._OSV) == {
            "GHSA-aaaa": {purl},
            "CVE-2026-9": {purl},
            "GHSA-unscored": {purl},
        }

    def test_render_is_scan_ignore_format(self):
        text = sb.render(
            {"B-1": {"pkg:pypi/b@1", "pkg:pypi/a@1"}, "A-1": {"pkg:pypi/a@1"}},
            "img:tag",
            datetime.date(2026, 12, 16),
        )
        body = [ln for ln in text.splitlines() if not ln.startswith("#")]
        assert body == ["A-1 pkg:pypi/a@1", "B-1 pkg:pypi/a@1 pkg:pypi/b@1"]
        assert "from img:tag on 2026-12-16" in text

    def test_main_merges_both_reports(self, tmp_path):
        (tmp_path / "t.json").write_text(json.dumps(self._TRIVY))
        (tmp_path / "o.json").write_text(json.dumps(self._OSV))
        out = tmp_path / "scan-baseline"
        sb.main(
            [
                "--trivy",
                str(tmp_path / "t.json"),
                "--osv",
                str(tmp_path / "o.json"),
                "--image",
                "img",
                "--out",
                str(out),
            ]
        )
        ids = [ln.split()[0] for ln in out.read_text().splitlines() if ln[:1] != "#"]
        assert ids == ["CVE-2026-1", "CVE-2026-9", "GHSA-aaaa", "GHSA-unscored"]

    def test_the_baseline_parses_as_scan_ignore(self, tmp_path):
        # The gate feeds scan-ignore + scan-baseline to trivy-ignore.py.
        gen = _SHARED.parents[1] / "eval" / "scripts" / "trivy-ignore.py"
        tig = importlib.util.spec_from_file_location("trivy_ignore", gen)
        mod = importlib.util.module_from_spec(tig)
        tig.loader.exec_module(mod)
        baseline = tmp_path / "scan-baseline"
        baseline.write_text(
            sb.render(sb.osv_findings(self._OSV), "img", datetime.date(2026, 12, 16))
        )
        assert "GHSA-aaaa" in mod.render(baseline)
