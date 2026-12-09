#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# Run the arbitrary command supplied by the build.yaml step config
# (config.command_config.command) as this LSF job. The step's exit status is the
# command's exit status, so a failing command (e.g. "exit 1") hard-FAILS the target.
#
# gbserver renders this file (Jinja) before staging it. The command is placed in a
# QUOTED heredoc, so the shell takes it verbatim: its quotes, $VARs and backquotes
# are interpreted only when bash -c runs it below, not when this script is parsed.
LLMB_COMMAND="$(cat <<'GB_LSF_COMMAND_EOF'
{{ config.command_config.command }}
GB_LSF_COMMAND_EOF
)"
echo "command step start: ${LLMB_COMMAND:-<no command set>}"
exec bash -c "${LLMB_COMMAND}"
