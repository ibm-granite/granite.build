#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# The JavaScript, Java and Rust toolchains for MultiPL-E, from the projects'
# own release builds instead of Debian's packages. Debian's nodejs, JDK and
# rustc pull in node-undici, libharfbuzz/libglib, libnss3/libsqlite3 and
# libllvm14/libxml2, all with CRITICAL advisories Debian has not fixed (and a
# registry scanner reports every advisory against an installed Debian
# package, fixed or not). Each download is pinned by the sha256 its project
# publishes (Node SHASUMS256.txt, the Adoptium API, the Rust channel
# manifest). Bump the version and its sha256 together.
#
# Installed under /opt/toolchains, each tool linked into /usr/local/bin (the
# executor finds them on PATH). Licenses: Node.js MIT (LICENSE lists the
# bundled third-party code), Eclipse Temurin GPL-2.0 WITH
# Classpath-exception-2.0 (legal/ kept), Rust MIT OR Apache-2.0.
set -euo pipefail

NODE_VERSION=26.15.0
NODE_SHA256=8cca2e7a67e8e7d21ba7929638b18c5ad1c77a3229c1105b687dd1522b7c3fc6
TEMURIN_RELEASE=jdk-25.0.5.1+2
TEMURIN_FILE=OpenJDK25U-jdk_x64_linux_hotspot_25.0.5.1_2.tar.gz
TEMURIN_SHA256=760f91b22c3efc9bd1b64ff950598231be82928cc807e30691a0e7a2995a62c0
RUST_VERSION=1.100.1
RUST_DATE=2026-11-27
RUSTC_SHA256=e8e8f0a79da23a7526aea34f2da59e96ea8f51e4ef5e5a3831f71f41e63a495e
RUST_STD_SHA256=27c6ff8ce7d6a968dc98c74e0c214a92a1e7b61d7c2b027189040bc649a4bdc1

PREFIX=/opt/toolchains
WORK=$(mktemp -d)
mkdir -p "$PREFIX"

fetch() { # url sha256 dest
    curl -fsSL --retry 5 -o "$3" "$1"
    echo "$2  $3" | sha256sum -c -
}

# Node.js: the binary and its license only. npm and corepack (lib/node_modules)
# are not needed to run a program, and their vendored packages are scanned too.
fetch "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz" \
    "$NODE_SHA256" "$WORK/node.tar.xz"
NODE_HOME="$PREFIX/node-v${NODE_VERSION}"
mkdir -p "$NODE_HOME/bin"
tar -xJf "$WORK/node.tar.xz" -C "$NODE_HOME" --strip-components=1 \
    "node-v${NODE_VERSION}-linux-x64/bin/node" "node-v${NODE_VERSION}-linux-x64/LICENSE"
ln -s "$NODE_HOME/bin/node" /usr/local/bin/node

# Eclipse Temurin JDK (javac + java). src.zip is the JDK's own sources.
fetch "https://github.com/adoptium/temurin25-binaries/releases/download/${TEMURIN_RELEASE/+/%2B}/${TEMURIN_FILE}" \
    "$TEMURIN_SHA256" "$WORK/jdk.tar.gz"
JDK_HOME="$PREFIX/${TEMURIN_RELEASE}"
mkdir -p "$JDK_HOME"
tar -xzf "$WORK/jdk.tar.gz" -C "$JDK_HOME" --strip-components=1
rm -f "$JDK_HOME/lib/src.zip"
ln -s "$JDK_HOME/bin/java" /usr/local/bin/java
ln -s "$JDK_HOME/bin/javac" /usr/local/bin/javac

# Rust: the compiler and the x86_64 standard library (no cargo; programs are
# single files built with rustc). Links with the system cc (gcc).
RUST_HOME="$PREFIX/rust-${RUST_VERSION}"
for comp in "rustc:$RUSTC_SHA256" "rust-std:$RUST_STD_SHA256"; do
    name=${comp%%:*}
    dir="${name}-${RUST_VERSION}-x86_64-unknown-linux-gnu"
    fetch "https://static.rust-lang.org/dist/${RUST_DATE}/${dir}.tar.xz" "${comp#*:}" "$WORK/${dir}.tar.xz"
    tar -xJf "$WORK/${dir}.tar.xz" -C "$WORK"
    "$WORK/${dir}/install.sh" --prefix="$RUST_HOME" --disable-ldconfig >/dev/null
done
ln -s "$RUST_HOME/bin/rustc" /usr/local/bin/rustc

rm -rf "$WORK"
chmod -R a+rX "$PREFIX"
node --version
java -version
javac -version
rustc --version
