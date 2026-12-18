## NVIDIA CUDA base image

The image is built on NVIDIA's CUDA container image (nvidia/cuda, from nvcr.io or
Docker Hub). NVIDIA's container license, which covers the image as NVIDIA ships it,
is at `/NGC-DL-CONTAINER-LICENSE`. The CUDA packages in it are under the NVIDIA CUDA
Toolkit End User License Agreement (https://docs.nvidia.com/cuda/eula/), whose text
is each package's `/usr/share/doc/<package>/copyright`; THIRD_PARTY_LICENSES.md lists
those packages. The NVIDIA Python wheels (`nvidia-*`, the CUDA runtime libraries
torch uses) carry their license in their `.dist-info` directories.
