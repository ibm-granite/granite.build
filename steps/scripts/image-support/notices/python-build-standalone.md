## CPython from python-build-standalone (cpython-*-linux-x86_64-gnu)

The interpreters under /opt/uv-python, /opt/uv/python or /app/python: builds of CPython from
python-build-standalone, https://github.com/astral-sh/python-build-standalone.
CPython is under the PSF License Agreement (`PSF-2.0`); its text, with the licenses
of the code CPython includes, is in `lib/python3.*/LICENSE.txt` under each
interpreter's directory. The builds also link libraries that are not part of CPython
(among them OpenSSL, SQLite, libffi, xz, zlib, bzip2, ncurses, libedit, mpdecimal,
expat and Tcl/Tk). Their license texts are not in this install; python-build-standalone
publishes them in the `python/licenses/` directory of its full release archives.
