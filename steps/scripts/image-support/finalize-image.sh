#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# The last root step of every published step image: write /licenses from a scan of the
# finished filesystem. Run from the image's final stage, after everything is installed,
# with Syft and this directory bind-mounted (neither stays in the image):
#
#   FROM ghcr.io/anchore/syft:<pin> AS syft
#   ...
#   RUN --mount=type=bind,from=syft,source=/syft,target=/tmp/gb-syft \
#       --mount=type=bind,from=image-support,target=/tmp/gb-image-support \
#       sh /tmp/gb-image-support/finalize-image.sh <image-name> <notices-name>...
#
# <image-name> heads the license files (e.g. steps/aux/hf-export). EXTRA_NOTICES.md is
# notices/<notices-name>.md for each name given, in order: the hand-kept notes for what
# the scan cannot see; several images share a file. The `image-support` build context is
# steps/scripts/image-support (the Makefiles pass --build-context image-support=...).
# PYTHON names the interpreter (default python3). The tests also set GB_IMAGE_SUPPORT,
# GB_SYFT, GB_LICENSES_OUT and GB_SCAN_ROOT; a build leaves them unset.
set -eu

if [ $# -lt 2 ]; then
	echo "usage: finalize-image.sh <image-name> <notices-name>..." >&2
	exit 2
fi
image=$1
shift
src=${GB_IMAGE_SUPPORT:-/tmp/gb-image-support}
syft=${GB_SYFT:-/tmp/gb-syft}
out=${GB_LICENSES_OUT:-/licenses}
root=${GB_SCAN_ROOT:-/}
python=${PYTHON:-python3}

# The notices names become make_licenses.py's --extra-notices, in the positional
# parameters (each name is replaced by its option pair).
require_notices_file() {
	if [ ! -f "$src/notices/$1.md" ]; then
		echo "finalize-image: no $src/notices/$1.md; add steps/scripts/image-support/notices/$1.md" >&2
		exit 1
	fi
}
for name; do
	require_notices_file "$name"
	set -- "$@" --extra-notices "$src/notices/$name.md"
	shift
done
command -v "$python" >/dev/null 2>&1 || {
	echo "finalize-image: $python not found in the image; set PYTHON" >&2
	exit 1
}

# The inventory and Syft's cache (it would otherwise create ~/.cache/syft) live in one
# temporary directory, removed on exit, so the layer holds only what this step adds.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
inv=$work/inventory.json
# $out is not removed first: an image built FROM one that has /licenses (the eval
# family images on their base) overwrites its files in place. Removing the directory
# would leave an overlay whiteout in this layer, which Pyxis cannot apply.
# Only the image's own filesystem: not the kernel's, the build's bind mounts, or /tmp.
# The image catalogers, as for a scan of the image (the SBOM's): installed packages
# only. A directory scan's defaults would also list every lockfile entry (uv.lock,
# requirements files), installed or not.
SYFT_CHECK_FOR_APP_UPDATE=false SYFT_CACHE_DIR=$work/cache XDG_CACHE_HOME=$work/cache \
	"$syft" scan "dir:$root" -q -o "syft-json=$inv" --override-default-catalogers image \
	--exclude './proc/**' --exclude './sys/**' --exclude './dev/**' \
	--exclude './run/**' --exclude './tmp/**' --exclude './licenses/**'
# (./licenses is the image's /licenses; make_licenses.py also skips $out itself, which
# the tests point elsewhere.)
"$python" -I "$src/make_licenses.py" "$inv" "$out" --image "$image" \
	--license "$src/LICENSE" --root "$root" "$@"
