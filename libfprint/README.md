# FT9201 libfprint Prototype

This directory contains a minimal `libfprint` image-driver prototype for the
FT9201 reader.

It is not an upstream-ready driver yet. It exists to move the proven `libusb`
probe sequence into libfprint's `FpImageDevice` model:

- open USB device `2808:93a9`
- claim interface `0`
- replay the known initialization/upload sequence
- poll request `0x43` for finger presence
- capture one `c5 c5` framed bulk image
- submit a `64x80` grayscale `FpImage`

## Blob Requirement

The current initialization still depends on the proprietary upload blob
extracted from the Windows driver. The prototype loads it from:

```text
FT9201_INIT_BLOB
```

or, if that environment variable is unset:

```text
/usr/lib/firmware/ft9201/ft9201-init-blob.bin
```

This dependency must be resolved before upstreaming. Keep the blob local and
untracked.

## Import Into libfprint

Fetch libfprint, then copy the driver into its driver directory:

```sh
git clone https://gitlab.freedesktop.org/libfprint/libfprint.git
cp /path/to/this/repo/libfprint/ft9201.c libfprint/libfprint/drivers/ft9201.c
cd libfprint
patch -p1 < /path/to/this/repo/libfprint/meson-ft9201.patch
```

Configure a small development build:

```sh
meson setup build -Ddrivers=ft9201 -Dintrospection=false
ninja -C build
```

On Arch Linux, the local build check needs at least:

```sh
sudo pacman -S --needed meson libgusb glib2-devel gtk-doc
```

Run with the local blob:

```sh
FT9201_INIT_BLOB=/path/to/ft9201-init-blob.bin \
  FT9201_DEBUG_RAW=/tmp/ft9201.raw \
  FP_DEBUG=ft9201 \
  ./build/examples/img-capture
```

The exact libfprint example/test command may vary by checkout. The important
part is that the environment variable points at the local blob and that the
driver list includes `ft9201`.

`FT9201_DEBUG_RAW` is optional. When set, the driver writes the exact 5120-byte
image submitted to libfprint so it can be compared with `ft9201_probe` captures.

## Current Limitations

- The long initialization sequence runs synchronously in `img_open`.
- The proprietary upload blob is loaded from disk.
- Cancellation during initialization is not fine-grained.
- No image normalization is applied beyond stripping the two-byte frame header.
- Enrollment/verification quality behavior is delegated to libfprint/NBIS.

Once the prototype captures through libfprint, the next cleanup step is to split
initialization and capture into finer asynchronous SSM states.
