#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# Run the arbitrary command supplied by the build.yaml step config
# (config.command_config.command) as this LSF job. The command's exit status is this
# script's, so a failing command (e.g. "exit 1") hard-FAILS the target.
#
# gbserver renders this file (Jinja) before staging it. The command arrives
# base64-encoded and is decoded here, so no text in it (quotes, $VARs, backquotes,
# unbalanced parentheses, a line that looks like a heredoc terminator) is seen by the
# shell until bash -c runs it below.
LLMB_COMMAND="$(printf '%s' '{{ config.command_config.command | b64encode }}' | base64 -d)"

# The command text itself is NOT echoed: the LSF monitor's artifact rules are not
# anchored to the start of a line, so a GB_ARTIFACT_ID/GB_ARTIFACT_PATH marker inside
# an echoed command would register a second, bogus artifact.
if ! [[ "${LLMB_COMMAND}" =~ [^[:space:]] ]]; then
    echo "command step: no command given (config.command_config.command is empty)" >&2
    exit 2
fi
echo "command step start"
exec bash -c "${LLMB_COMMAND}"
