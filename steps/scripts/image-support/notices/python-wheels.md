## Python packages: missing license names, and what some wheels bundle

Each item applies where the package is in this image.

- `loguru` (https://github.com/Delgan/loguru), `sentencepiece`
  (https://github.com/google/sentencepiece) and `flash-attn-3` (built from
  https://github.com/Dao-AILab/flash-attention): some releases name no license the scan
  can read. Their upstream projects publish them under `MIT`, `Apache-2.0` and
  `BSD-3-Clause` respectively.
- `beaker-py`: names no license and ships no license file. Its earlier public
  repository, https://github.com/allenai/beaker-py, is under `Apache-2.0`.
- `cuda-toolkit`: a metadata-only package that pulls in NVIDIA's CUDA wheels
  (`nvidia-*`); it installs no files of its own. Most `nvidia-*` wheels carry their
  license text in their `.dist-info`. Those that declare `NVIDIA Proprietary Software`
  without one (such as `nvidia-cusparselt`) are under NVIDIA's license for that library.
- FFmpeg libraries inside wheels, which the scan lists as the binary `ffmpeg`:
  PyNvVideoCodec's `PyNvVideoCodec/libav*.so` and OpenCV's
  `opencv_python_headless.libs/libav*.so`. FFmpeg's license (LGPL) and those of the
  libraries built with it are in `NOTICES.txt` in PyNvVideoCodec's `.dist-info` and in
  `LICENSE-3RD-PARTY.txt` in OpenCV's.
- imageio-ffmpeg's `imageio_ffmpeg/binaries/ffmpeg-linux-*`: a static FFmpeg build from
  https://johnvansickle.com/ffmpeg/, under `GPL-3.0-or-later`
  (https://www.gnu.org/licenses/gpl-3.0.txt). The wheel carries its own license
  (`BSD-2-Clause`, for imageio-ffmpeg) but no FFmpeg license text. FFmpeg's source is
  at https://ffmpeg.org/download.html.
- compressed-tensors' `compressed_tensors/transform/utils/hadamards.safetensors`, which
  the scan lists as the model `utils`: data that is part of compressed-tensors, under
  its license (`Apache-2.0`), whose text is in its `.dist-info`.
- Ray's Java jar, `ray/jars/ray_dist.jar`: it bundles the Java libraries the scan lists
  as `java-archive`, each with the license it declares. Ray's own license file reads
  `Apache 2.0`. The jar's `META-INF` carries the Apache-2.0 text and notices for Log4j,
  FastDoubleParser and fast_float, not the texts of every bundled library.
