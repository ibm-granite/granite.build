#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# Run the arbitrary command supplied by the build.yaml step config
# (config.command_config.command) as this LSF job. The step's exit status is the
# command's exit status, so a failing command (e.g. "exit 1") hard-FAILS the target.
#
# gbserver renders this file (Jinja) before staging it. The command is read from a
# QUOTED heredoc, so the shell takes it verbatim: its quotes, $VARs and backquotes
# are interpreted only when bash -c runs it below, not when this script is parsed.
# `read -d ''` (not a command substitution) keeps unbalanced parentheses in the
# command, e.g. a `case` arm, from confusing the parser.
IFS= read -r -d '' LLMB_COMMAND <<'GB_LSF_COMMAND_EOF' || true
{{ config.command_config.command }}
GB_LSF_COMMAND_EOF

# The command text itself is NOT echoed: the LSF monitor's artifact rules are not
# anchored to the start of a line, so a GB_ARTIFACT_ID/GB_ARTIFACT_PATH marker inside
# an echoed command would register a second, bogus artifact.
if [[ -z "${LLMB_COMMAND//[[:space:]]/}" ]]; then
    echo "command step: no command given (config.command_config.command is empty)" >&2
    exit 2
fi
echo "command step start"
exec bash -c "${LLMB_COMMAND}"
