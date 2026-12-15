## OLMES and the MultiPL-E toolchains (olmes image)

- OLMES (https://github.com/allenai/olmes), `Apache-2.0`: the pinned tree at
  `/opt/olmes/<commit>/`, with its `LICENSE`; granite.build's patches to it are under
  the image's `LICENSE`. Its side venv is in the same directory.
- `rouge-score` (in the OLMES venv): names no license the scan can read. Its upstream
  project (https://github.com/google-research/google-research/tree/master/rouge) is
  `Apache-2.0`.
- Node.js (https://nodejs.org), the `node` binary only: `MIT`, with the licenses of the
  libraries built into it, in `/opt/toolchains/node-v*/LICENSE`.
- Eclipse Temurin JDK (https://adoptium.net), listed by the scan as `openjdk` and
  `jrt-fs`: `GPL-2.0-only WITH Classpath-exception-2.0`, with the notices of its bundled
  libraries, in `/opt/toolchains/jdk-*/legal/`. The source is the OpenJDK release
  Adoptium builds from.
- Rust (https://www.rust-lang.org), `rustc` and the x86_64 standard library, which the
  scan does not list: `MIT OR Apache-2.0`; the copyright notices and license texts of
  the compiler and the library are in `/opt/toolchains/rust-*/share/doc/rust/`
  (`COPYRIGHT.html`, `COPYRIGHT-library.html`, `licenses/`).
- javatuples 1.2 (https://www.javatuples.org), `/opt/olmes/lib/javatuples-1.2.jar`:
  `Apache-2.0`, whose text the jar does not carry; it is the same `Apache-2.0` as the
  image's `LICENSE`.
