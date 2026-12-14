#!/bin/bash
set -euo pipefail

runtime=$1
if [[ -f "$runtime/.ready" ]]; then
    exit 0
fi

umask 077
mkdir -p "$runtime"/{bin,lib64,lib}
cp /usr/bin/python3.11 "$runtime/bin/"
cp -L /lib64/libpython3.11.so.1.0 "$runtime/lib64/"
for lib in lib lib64; do
    if [[ -d "/usr/$lib/python3.11" ]]; then
        tar -C "/usr/$lib" --exclude=__pycache__ --exclude=python3.11/test \
            --exclude=python3.11/site-packages -cf - python3.11 | tar -xf - -C "$runtime/$lib"
    fi
done
for lib in libffi.so.6 libcrypt.so.1 libssl.so.1.1 libcrypto.so.1.1 libmpdec.so.2 \
    libreadline.so.6 libncursesw.so.5 libtinfo.so.5 libbz2.so.1 libexpat.so.1 libsqlite3.so.0; do
    if [[ -f "/lib64/$lib" ]]; then
        cp -L "/lib64/$lib" "$runtime/lib64/"
    fi
done
touch "$runtime/.ready"
