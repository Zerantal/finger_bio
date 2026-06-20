# FT9201 Firmware/Config Blob

This directory is for local firmware/configuration blobs extracted from the Windows driver package.

The binary files in this directory are intentionally ignored by git because they are proprietary driver data. Keep them local unless redistribution rights are clarified.

## Extracted Blob

Local filename:

```text
ft9201-init-blob.bin
```

Source file:

```text
/home/z/tmp/FT9201 Drivers/ftUsbWbioDriver.dll
```

Extraction:

```sh
dd if="/home/z/tmp/FT9201 Drivers/ftUsbWbioDriver.dll" \
  of="firmware/ft9201-init-blob.bin" \
  bs=1 skip=102112 count=10432 status=none
```

Properties:

```text
file offset: 0x18ee0 / 102112
length:      10432 bytes
section:     .data
RVA:         0x1a2e0
```

The first 10408 bytes match the main bulk OUT upload body observed in the Windows USB capture. The final bytes differ from the pcap because the captured tail appears to contain relocated or runtime-adjacent data.
