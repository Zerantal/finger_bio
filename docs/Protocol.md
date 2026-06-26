# FT9201 Protocol Notes

These notes track observed behavior for the FT9201 USB fingerprint reader while moving from the experimental kernel module toward a user-space `libusb` implementation.

## Phase 1: USB Descriptor Snapshot

Captured on `2026-06-13T15:36:40+10:00`.

Commands run:

```sh
lsusb -d 2808:93a9
lsusb -d 2808:93a9 -v
lsusb -t
```

The first sandboxed `lsusb` attempt failed with:

```text
unable to initialize libusb: -99
```

The commands were then rerun with direct USB bus access.

## Device Identity

```text
Bus 003 Device 005: ID 2808:93a9 Focal-systems.Corp FT9201Fingerprint.
```

Observed sysfs device path:

```text
/sys/bus/usb/devices/3-2
```

Sysfs values:

```text
busnum=3
devnum=5
speed=12
```

The device is operating at Full Speed:

```text
Negotiated speed: Full Speed (12Mbps)
```

## Device Descriptor

```text
bcdUSB               2.00
bDeviceClass            0 [unknown]
bDeviceSubClass         0 [unknown]
bDeviceProtocol         0
bMaxPacketSize0         8
idVendor           0x2808 Focal-systems.Corp
idProduct          0x93a9 FT9201Fingerprint.
bcdDevice            1.00
iManufacturer           1 Focal-systems.Corp
iProduct                2 FT9201Fingerprint.
iSerial                 0
bNumConfigurations      1
```

`lsusb -v` reported:

```text
Couldn't open device, some information will be missing
```

This means the descriptor snapshot is useful, but string/control-level details may be incomplete until the interface is opened with suitable permissions.

## Configuration Descriptor

```text
bNumInterfaces          1
bConfigurationValue     1
bmAttributes         0xa0
  Bus Powered
  Remote Wakeup
MaxPower              200mA
```

## Interface Descriptor

```text
bInterfaceNumber        0
bAlternateSetting       0
bNumEndpoints           2
bInterfaceClass       255 Vendor Specific Class
bInterfaceSubClass    255 Vendor Specific Subclass
bInterfaceProtocol    255 Vendor Specific Protocol
iInterface              0
```

The device exposes a single vendor-specific interface. This matches the expectation that a user-space `libusb` driver can claim interface `0`.

## Endpoints

Bulk OUT endpoint:

```text
bEndpointAddress     0x02  EP 2 OUT
bmAttributes            2  Bulk
wMaxPacketSize     0x0010  16 bytes
bInterval               0
```

Bulk IN endpoint:

```text
bEndpointAddress     0x83  EP 3 IN
bmAttributes            2  Bulk
wMaxPacketSize     0x0020  32 bytes
bInterval               0
```

The current kernel module uses the first bulk-in endpoint for image transfer. From this descriptor snapshot, that endpoint is `0x83`.

The bulk-out endpoint `0x02` exists but is not used by the current image-capture path. It may be needed for firmware/configuration upload or other protocol stages.

## Kernel Driver Binding

USB topology:

```text
Bus 003.Port 002: Dev 005, If 0, Class=Vendor Specific Class, Driver=[none], 12M
```

No kernel driver is currently bound to interface `0`.

This is favorable for a `libusb` prototype because the tool should be able to claim the interface directly, once device-node permissions are handled.

## Initial Implications for `libusb`

The prototype should start with:

```text
vendor_id        = 0x2808
product_id       = 0x93a9
interface_number = 0
bulk_out_ep      = 0x02
bulk_in_ep       = 0x83
max_packet_out   = 16
max_packet_in    = 32
```

Expected setup:

1. Open device `2808:93a9`.
2. Claim interface `0`.
3. Use vendor-specific control transfers for register/status operations.
4. Use bulk IN endpoint `0x83` for image reads.
5. Keep endpoint `0x02` available for later investigation.

## Open Questions

- Why could `lsusb -v` not open the device in the initial verbose run?
- Are extra permissions or udev rules needed for non-root `libusb` access?
- Is bulk OUT endpoint `0x02` used by the Windows driver for firmware/config upload?
- Are image dimensions fixed for this device or chip-variant dependent?
- Is the image frame always `width * height + 2` bytes?
- What do the first 2 image bytes represent?
- Does the device require a reset or cleanup command after failed captures?

## Windows Capture: Insert Reader + Register First Fingerprint

Analyzed capture:

```text
/home/z/tmp/ft9201 - Insert Reader + Register First Fingerprint.pcapng
```

Capture summary:

```text
pcapng size:       208996 bytes
packet count:      1496
paired transfers:  748
control pairs:     544
bulk pairs:        204
duration:          about 65.9 seconds
```

The capture contains fingerprint image data. Treat the pcapng as sensitive and do not commit it to git.

### Control Requests Observed

Vendor-specific control request counts:

```text
bmRequestType=0xc0 request=0x43 count=255
bmRequestType=0xc0 request=0x3a count=134
bmRequestType=0x40 request=0x3b count=47
bmRequestType=0x40 request=0x34 count=43
bmRequestType=0x40 request=0x35 count=22
bmRequestType=0x40 request=0x22 count=6
bmRequestType=0x40 request=0x64 count=6
bmRequestType=0xc0 request=0x60 count=5
bmRequestType=0x40 request=0x57 count=4
bmRequestType=0xc0 request=0x65 count=3
bmRequestType=0x40 request=0x66 count=3
bmRequestType=0x40 request=0x69 count=3
bmRequestType=0xc0 request=0x68 count=3
bmRequestType=0x40 request=0x40 count=2
bmRequestType=0x40 request=0x03 count=1
bmRequestType=0xc0 request=0x30 count=1
bmRequestType=0xc0 request=0x1a count=1
```

Standard USB setup also appears at the start:

```text
GET_DESCRIPTOR device
GET_DESCRIPTOR configuration
GET_STATUS
SET_CONFIGURATION 1
```

### Confirmed Register Access Pattern

AFE/register read:

```text
bmRequestType = 0xc0
bRequest      = 0x3a
wValue        = 0x0000
wIndex        = register index
wLength       = 0x0004
response      = 4 bytes
```

AFE/register write:

```text
bmRequestType = 0x40
bRequest      = 0x3b
wValue        = value
wIndex        = register index
wLength       = 0
```

This confirms the direction used by the existing `ft9201_get_afe_state()` and `ft9201_set_afe_state()` code.

### Initialization Sequence

The first part of the capture performs descriptor reads and configuration, then begins vendor initialization.

Early sequence:

```text
c0 3a index=0x20 -> 00 00 00 00
40 22 value=0x70 index=0x70
40 22 value=0x70 index=0x70
c0 3a index=0x20 -> 00 00 00 00
c0 3a index=0x16 -> 00 00 00 00
c0 3a index=0x17 -> 00 00 00 00
```

The driver then performs several currently unknown setup requests:

```text
40 64 value=0x9001 index=0x0000
c0 60 value=0x0000 index=0x0000 -> 00 60 00 00
40 64 value=0x9001 index=0x0000
c0 60 value=0x0000 index=0x0000 -> 00 60 00 00
40 64 value=0x9001 index=0x0000
c0 60 value=0x0000 index=0x0000 -> 00 60 00 00
40 64 value=0x9001 index=0x0000
c0 60 value=0x0000 index=0x0000 -> 00 60 00 00
40 64 value=0x9001 index=0x0000
c0 60 value=0x0000 index=0x0000 -> 00 60 00 00
40 64 value=0x0603 index=0x00f9
```

Observed SUI version read:

```text
c0 1a value=0x0000 index=0x0000 length=4 -> 01 06 00 00
```

The low 16-bit value is `0x0601` if interpreted little-endian.

### Bulk OUT Firmware/Configuration Upload

The Windows driver uses bulk OUT endpoint `0x02` during initialization.

First small bulk OUT transfer:

```text
after 40 35 value=0x0004 index=0x85c0
bulk OUT length=4 bytes
data=11 ee 02 00
```

Later, after:

```text
40 35 value=0x0040 index=0x0000
```

the driver sends:

```text
163 bulk OUT transfers of 64 bytes
total length: 10432 bytes
```

Combined with the earlier 4-byte transfer, total bulk OUT payload in the capture is:

```text
10436 bytes
sha256: dcfcb9128d6c9e2c290dfcec0c407ee108954c0db1335301d197c424e1c33674
```

This strongly suggests a firmware, configuration, or microcode upload step that the current kernel module does not implement.

The first 64-byte block starts:

```text
02 00 66 02 27 22 0b 80 02 07 ac 02 27 af 02 0a
14 1e 28 32 3c 46 50 5a 62 22 ff 02 27 b8 c2 c3
```

The last 64-byte block starts:

```text
34 00 02 22 3e 14 3e 14 3e 14 22 7e b3 0a 1f be
b0 01 22 6d 00 1b 0a 20 0b 34 22 ff 48 28 00 00
```

### Sensor Dimensions

The capture reads dimensions from AFE registers:

```text
c0 3a index=0x14 -> 40 50 00 00
c0 3a index=0x15 -> 50 95 00 00
```

The existing code uses the first byte of each response:

```text
width  = 0x40 = 64
height = 0x50 = 80
```

That matches a `64x80` grayscale image size:

```text
64 * 80 = 5120 bytes
```

The meaning of the second response byte in each register read is still unknown.

### Post-Upload Device Ready State

After the bulk OUT upload and setup sequence, register `0x20` changes to the expected ready pattern:

```text
c0 3a index=0x20 -> a5 5a 00 00
```

The Windows driver then writes:

```text
40 3b value=0x0000 index=0x0022
40 3b value=0x000e index=0x0023
40 3b value=0x0001 index=0x0001
40 3b value=0x000f index=0x0041
40 3b value=0x00bb index=0x0030
```

Register `0x30` is then verified:

```text
c0 3a index=0x30 -> bb 00 00 00
```

Auto-power-style writes follow:

```text
40 3b value=0x0001 index=0x001f
40 3b value=0x0001 index=0x001e
```

### Finger/Event Detection Polling

There is a long polling period using request `0x43`:

```text
c0 43 value=0x0000 index=0x0000 length=1 -> 00
```

This repeats roughly every 80 ms in the visible polling window. During Windows enrollment, this appears to be an event/finger-present poll between enrollment attempts. When Windows is ready to capture another placement, or when the reader reports a finger event, the response changes:

```text
c0 43 value=0x0000 index=0x0000 length=1 -> 01
```

This request is probably the best first-pass finger/event poll for the user-space prototype, but the surrounding application behavior matters: Windows was not repeatedly polling one completed fingerprint image. It was asking for repeated presentations at different angles/positions until enough enrollment data had been collected.

### Image Capture Loop

When request `0x43` returns `01`, the Windows driver performs the following capture sequence:

```text
c0 3a index=0x30 -> bb 00 00 00
c0 3a index=0x1d -> a0 01 00 00
40 34 value=0x00ff index=0x0000
40 34 value=0x0003 index=0x0000
40 35 value=0x1402 index=0x3400
bulk IN total logical frame length=5122 bytes
```

`0x1402` is decimal `5122`, which is `64 * 80 + 2`.

The capture contains 20 image captures during fingerprint registration. These should be interpreted as separate enrollment samples from repeated user placements, not as 20 redundant reads of a single finger position.

Observed bulk IN pattern per image:

```text
bulk IN length=5120 bytes
bulk IN length=2 bytes
```

The two reads together make a 5122-byte frame. The first two bytes of each 5120-byte bulk IN payload are:

```text
c5 c5
```

This supports the existing assumption that the image frame is:

```text
2-byte leading header + 5120-byte grayscale image
```

The current kernel module reads `width * height + 2` bytes and discards the first two bytes. For user-space, read 5122 bytes total, then strip the leading `c5 c5` header if present.

After each capture, the driver performs a short reset/auto-power sequence:

```text
c0 3a index=0x20 -> a5 5a 00 00
40 3b value=0x0001 index=0x001f
40 3b value=0x0001 index=0x001e
c0 3a index=0x20 -> a5 5a 00 00
c0 3a index=0x1d -> 01 01 00 00
c0 3a index=0x20 -> 01 01 00 00
```

This sequence should be included in the prototype after each successful frame read. The user-space probe also observed `reg20=01 01 00 00` after successful initialization and auto-power setup. Treat `a5 5a` as active/ready and `01 01` as an armed or low-power capture-wait state rather than as an initialization failure.

### Updated Prototype Priorities

The user-space `libusb` probe should implement the protocol in this order:

1. Open device `2808:93a9` and claim interface `0`.
2. Reproduce the safe descriptor-independent control reads:
   - `c0 3a index=0x20`
   - `c0 1a`
   - `c0 3a index=0x14`
   - `c0 3a index=0x15`
3. Implement the Windows initialization sequence through the point where register `0x20` returns `a5 5a`.
4. Extract and replay the 10436-byte bulk OUT initialization blob from the capture or from a documented binary fixture.
5. Poll request `0x43` until it returns `01`.
6. Capture one image using:
   - `c0 3a index=0x30`
   - `c0 3a index=0x1d`
   - `40 34 value=0x00ff`
   - `40 34 value=0x0003`
   - `40 35 value=0x1402 index=0x3400`
   - bulk IN `5122` total bytes
7. Strip the leading `c5 c5` bytes and save the remaining 5120 bytes as `64x80` grayscale.

### New Open Questions

- What is the exact role of the 10436-byte bulk OUT blob?
- Can the blob be redistributed, or must it be extracted from the user's installed Windows driver?
- Is the initial 4-byte bulk OUT payload `11 ee 02 00` part of the same upload format?
- What do requests `0x60`, `0x64`, `0x65`, `0x66`, `0x68`, `0x69`, `0x57`, `0x40`, `0x03`, and `0x30` do?
- Are the second bytes in dimension register responses meaningful?
- Is the leading frame header always `c5 c5`?
- Are the two final bytes from the split bulk IN transfer simply the last two image bytes, or a footer/checksum?

## Windows Driver Static Analysis

Analyzed driver directory:

```text
/home/z/tmp/FT9201 Drivers
```

Files:

```text
ftUsbWbioDriver.dll      140K  PE32+ x86-64 DLL
ftWbioEngineAdapter.dll  996K  PE32+ x86-64 DLL
winusb.sys              136K  Microsoft WinUSB driver
WUDFRd.sys              404K  Microsoft UMDF reflector driver
```

The two FocalTech binaries are the useful files for protocol work. `winusb.sys` and `WUDFRd.sys` are standard Microsoft components.

### USB Driver DLL

File:

```text
ftUsbWbioDriver.dll
```

Metadata:

```text
PE timestamp:     2019-11-30 10:06:27 local objdump rendering
FileVersion:      1.0.0.1966
ProductVersion:   1.0.0.1966
CompanyName:      FocalTech Electronics(ShenZhen)co.,Ltd
ProductName:      FocalTech Fingerprint reader
OriginalFilename: ftUsbWbioDriver.dll
PDB path:         d:\work\ftusbwbiodriver_win7\driver\objfre_win7_amd64\amd64\ftUsbWbioDriver.pdb
```

Exports:

```text
DllGetClassObject
Microsoft_WDF_UMDF_Version
```

This is a UMDF USB-side biometric driver. It contains useful debug strings with class and function names.

Relevant function/debug names observed:

```text
CBiometricDevice::FT_InitDev
CBiometricDevice::DownLoadFirewareInternal
CBiometricDevice::ReturnAutoPower
CBiometricDevice::InitAutoPower
CBiometricDevice::IC_GetBulkSpiFlg
CBiometricDevice::IC_EnterDownloadMode
CBiometricDevice::IC_GetSensorIntPortStates
CBiometricDevice::IC_ReadDevice
CBiometricDevice::IC_WriteData
CBiometricDevice::IC_ReadData
CBiometricDevice::CheckMcuWorkState
CBiometricDevice::SetDeviceConfig
CBiometricDevice::IC_GetSuiVersion
CBiometricDevice::IC_GetRegFile
CBiometricDevice::IC_GetChipID
CBiometricDevice::IC_GetSRamRegister
CBiometricDevice::IC_GetInfoChipID
CBiometricDevice::IC_GetAfeState
CBiometricDevice::IC_SensorModeExit
CBiometricDevice::IC_GetSensorMCUStates
CBiometricDevice::ReadImage
CBiometricDevice::BulkWriteBuffer
CBiometricDevice::BulkReadBuffer
CaptureSleepThread
```

The debug strings confirm several reverse-engineered names and meanings:

```text
read 0x30 = 0xBB
read fw version = %d agc version = %d
version diff
download fw success
not redownload fw
SensorIntPortStates: %x %x
A edition boot read value: 0x%x
read addr 0x85C0 value: 0x%x
read 95A8 opt: 0x%x
read 95A8 opt right move 1bit: 0x%x
read 9338 opt: 0x%x
read 9338 opt right move 4bit: 0x%x
sense fingerprint press...
no fingerprint press =%d
sensor width = %d, height = %d
```

Chip variant string:

```text
Chip ID = 0x%x, FT93xx = %d(1-FT9338W 6-FT9536w 2-FT9348w 3-FT9361)
```

This supports the existing chip-variant mapping in `ft9201.c`.

### Embedded Bulk OUT Blob

The main bulk OUT upload body from the USB capture is embedded in `ftUsbWbioDriver.dll`.

Location:

```text
file offset: 0x18ee0 / 102112
section:     .data
RVA:         0x1a2e0
VA:          0x18001a2e0 before ASLR
```

The embedded data starts with the same first 64-byte block sent in the capture:

```text
02 00 66 02 27 22 0b 80 02 07 ac 02 27 af 02 0a
14 1e 28 32 3c 46 50 5a 62 22 ff 02 27 b8 c2 c3
c2 eb 22 02 23 62 c2 c3 d2 eb 22 02 25 e0 12 08
24 d2 9c a9 d6 df 02 05 8a 74 01 12 0d 79 12 08
```

The blob has been extracted locally to:

```text
firmware/ft9201-init-blob.bin
```

Extracted file properties:

```text
length: 10432 bytes
sha256: e1b5eca5bb516db09e6b198364066a4bd97d6c811e9f44abffd92f9127d2b34b
```

The file is ignored by git via `firmware/.gitignore` because it is proprietary driver data.

Comparison with the pcap:

```text
pcap upload:
  initial bulk OUT transfer: 4 bytes, 11 ee 02 00
  main body:                 10432 bytes

DLL embedded body:
  starts at file offset 0x18ee0
  first 10408 bytes match the pcap main body exactly
```

The final part of the last 64-byte transfer differs between the DLL on disk and the pcap:

```text
DLL tail:
... 9c 28 00 00 00 00 00 00 48 3c 00 80 01 00 00 00
    00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00

pcap tail:
... 9c 28 00 00 00 00 00 00 48 3c 06 91 ff 7f 00 00
    ff ff ff ff ff ff ff ff ff ff ff ff 00 00 00 00
```

The pcap value `48 3c 06 91 ff 7f 00 00` looks like a runtime address after ASLR. The DLL value `48 3c 00 80 01 00 00 00` looks like the corresponding pre-relocation image address `0x180003c48`.

Inference: the Windows driver appears to send a 64-byte final chunk that includes bytes affected by PE relocation or adjacent runtime memory. The meaningful firmware/config payload may end before those final relocated/padding bytes. The user-space prototype should treat the final chunk carefully:

- Start by replaying the 10408-byte prefix that matches exactly.
- Test whether the device still reaches the ready state.
- If the full 10432-byte transfer is required, try the on-disk DLL bytes first.
- Avoid relying on ASLR-specific pcap tail bytes.

The initial 4-byte transfer `11 ee 02 00` was not found as an embedded contiguous blob near the main body. It is probably generated by code or comes from a small command structure.

### Engine Adapter DLL

File:

```text
ftWbioEngineAdapter.dll
```

Metadata:

```text
PE timestamp:   2019-09-04 20:21:33 local objdump rendering
Export:         WbioQueryEngineInterface
PDB path:       E:\work\release\ft_win7\output\ftWbioEngineAdapter_x64_release.pdb
```

This DLL is the Windows Biometric Framework engine adapter. It appears to handle feature extraction, enrollment, matching, template update, and database interaction rather than low-level USB.

Useful enrollment-related strings:

```text
FtGetImageQualityInter
FtGetTemplate
FtVerifyTwoTemplate
FtVerifyByTemplate
FtEnrollByTemplate
FtEnrollTipsTemplate
FtTemplateUpdate
FtTemplateReplace
FtTemplateBuffRefresh
EngineAdapterAcceptSampleData
EngineAdapterCreateEnrollment
EngineAdapterUpdateEnrollment
EngineAdapterGetEnrollmentStatus
EngineAdapterCommitEnrollment
EngineAdapterDiscardEnrollment
```

The engine adapter strings also confirm the earlier clarification about Windows enrollment behavior:

```text
Enrolment coverage is %d
Enrolment max_samples is %d
current enroll sample count is %d
```

The 20 image captures in the pcap are therefore best understood as multiple enrollment samples collected until Windows/FocalTech considered coverage sufficient.

Useful algorithm configuration strings:

```text
alg config: chip_type
alg config: width
alg config: height
alg config: algorithm_mode
alg config: enrollment_tips_enable
alg config: algorithm_max_templates
alg config: enroll_max_templates
alg config: enroll_score_threshold
alg config: enroll_delta_threshold
alg config: enroll_angle_threshold
alg config: image_quality_score
alg config: valid_area_scale
alg config: get_image_retry
alg config: verify_level
alg config: verify_quality_score
```

These are useful for understanding enrollment quality policy, but they are not required for a first `libusb` image-capture prototype.

### Driver Analysis Implications

The DLL analysis changes the immediate implementation plan:

1. The user-space probe should extract or embed the main firmware/config body from `ftUsbWbioDriver.dll` for local experimentation.
2. The first prototype should not commit the proprietary blob to git.
3. The prototype should replay the observed Windows sequence and verify ready state via:

```text
c0 3a index=0x20 -> a5 5a 00 00
```

4. The final upload chunk needs experimentation because the pcap contains relocated/padding-looking bytes.
5. The engine adapter can be ignored until raw image capture is reliable.

### Additional Windows Driver Findings

The driver files and objdumps were copied locally to:

```text
firmware/windows_drivers
```

Local hashes:

```text
ftUsbWbioDriver.dll          089ebb96c2693f050c2af3e511024a89caf552468e422a131b793457de7e20a5
ftUsbWbioDriver.dll_dump     21632040b633717226a87c76d57e82ffed3df8f5be967f7d3a4dbdf4503e88a0
ftWbioEngineAdapter.dll      ca34ba1e8494fc84a9ac31dd5c003e825d847484e5e3509f099de123d7953c6a
ftWbioEngineAdapter.dll_dump 126768a37635fbdc32491a38bfea324bace21e873d34333e0df7b0e3c4b33763
```

`ftUsbWbioDriver.dll` is stripped, so there are no symbol-table names, but its
diagnostic strings name the important hardware operations. These names line up
with the USB protocol inferred from captures:

```text
CBiometricDevice::ReadImage
CBiometricDevice::InitAutoPower
CBiometricDevice::ReturnAutoPower
CBiometricDevice::IC_GetSensorIntPortStates
CBiometricDevice::IC_GetSensorMCUStates
CBiometricDevice::IC_GetSuiVersion
CBiometricDevice::IC_GetRegFile
CBiometricDevice::IC_ReadData
CBiometricDevice::IC_WriteData
CBiometricDevice::IC_ReadDevice
CBiometricDevice::IC_SensorModeExit
CBiometricDevice::SetDeviceConfig
CBiometricDevice::DownLoadFirewareInternal
```

Relevant low-level diagnostic strings:

```text
read 0x30 = 0xBB
Sense the 0xBB after sending cmd 0x30.
Haven't sensed 0xBB after sending cmd 0x30
SensorIntPortStates: %x %x
sense fingerprint press...
no fingerprint press =%d
quickly entry sensor mode success
entry sensor mode success
read fw version = %d agc version = %d
version diff
not redownload fw
download fw success
```

Interpretation:

```text
- `ReadImage`, `InitAutoPower`, and `ReturnAutoPower` are real driver concepts,
  not names invented by the probe.
- The driver explicitly treats `0x30 == 0xBB` as the capture-ready/sensed state.
- The driver has a named `IC_SensorModeExit` path, which may correspond to the
  active-buffered-image to low-power/armed transition observed after auto-power.
- The strings do not reveal an obvious separate continuous/burst/slide capture
  mode.
```

The chip-variant string in the USB driver is:

```text
Chip ID = 0x%x, FT93xx = %d(1-FT9338W 6-FT9536w 2-FT9348w 3-FT9361)
```

The strings mention both `95A8` and `9338` OTP reads, which matches the observed
`reg16=95 a8` and `reg17=a8 01` style values during probing. This suggests some
of the second bytes in register reads may be related to chip/OTP identity rather
than image dimensions.

`ftWbioEngineAdapter.dll` is also stripped, but its strings make the enrollment
model much clearer. It is a Windows Biometric Framework engine adapter that
performs feature extraction, quality scoring, enrollment, matching, template
updates, and database integration.

Important engine strings:

```text
FtGetTemplate
FtGetImageQualityInter
FtEnrollByTemplate
FtEnrollTipsTemplate
FtVerifyByTemplate
FtVerifyTwoTemplate
FtTemplateUpdate
FtTemplateReplace
FtTemplateBuffRefresh
EngineAdapterAcceptSampleData
EngineAdapterUpdateEnrollment
EngineAdapterGetEnrollmentStatus
EngineAdapterCommitEnrollment
```

Template/enrollment strings:

```text
Enrolment coverage is %d
Enrolment max_samples is %d
current enroll sample count is %d
FtEnrollByTemplate.........gEnrolledTemplate[%d]->currentSubtemplatesNum = %d
FtEnrollByTemplate.........MAX_SUBTEMPLATES_PER_FINGER = %d
FtTemplateUpdate.........increase subtemplates! finger_id[%d]->currentSubtemplatesNum= %d
FtTemplateUpdate.........updata success! condition: finger_id[%d]->currentSubtemplatesNum(=%d) < MAX_SUBTEMPLATES_PER_FINGER(=%d)
FtVerifyByTemplate.........verify index = %d,finger_id[%d]->subtemplates[%d],total_subtemp = %d
FtVerifyByTemplate......MaxMatchSccores = %d, MatchIndex = %d, MatchIndexSubTemplate = %d
```

This is strong evidence that Windows/FocalTech does not need to stitch the 20
enrollment captures into one large bitmap. The engine maintains multiple
subtemplates per finger and verifies against subtemplates. The Windows enrollment
UI's "coverage" feedback can therefore be template/subtemplate coverage rather
than a reconstructed fingerprint image.

Quality and rejection strings:

```text
quality:%d, area:%d, humility:%d
Rejecting image due to poor quality
Rejecting image due to small area %d (%d required)
alg config: image_quality_score = %d
alg config: verify_quality_score = %d
alg config: valid_area_scale = %f
alg config: enroll_max_templates = %d
alg config: algorithm_max_templates = %d
alg config: get_image_retry = %d
algorithm config: max_tpl = %d sub_tpl = %d
```

Implications for libfprint:

```text
- Treat FT9201 as a small-area touch sensor that produces one fresh 64x80 patch
  per physical contact.
- Enrollment should collect multiple placements and reject low-area/low-quality
  frames.
- A FocalTech-like matcher would store multiple subtemplates per finger.
- Generic NBIS minutiae extraction may keep failing because each patch is tiny;
  Windows uses a proprietary patch/subtemplate matcher instead.
- A practical open driver may need either a custom matcher or a libfprint path
  that can store/match multiple tiny local-feature templates.
```

### Diagnostic Cut-And-Stitch Coverage

A diagnostic coverage tool was added:

```sh
python3 tools/ft9201_coverage.py analyze captures/20260614-142120
```

It can also run capture first:

```sh
sudo python3 tools/ft9201_coverage.py capture \
  --count 20 \
  --output-dir captures
```

The tool consumes `sample-*.raw` frames, filters obvious blank frames with a
minimum `spread95` threshold, estimates relative frame placement using
normalized edge-image correlation, and writes:

```text
coverage-contact-sheet.pgm
coverage-mosaic.pgm
coverage-placements.csv
coverage-report.txt
```

`coverage-placements.csv` includes:

```text
frame, placement_order, parent, score, x, y, rotation_deg,
dx_from_parent, dy_from_parent, overlap_pixels, unique_pixels,
coverage_score, min, max, p05, p95, spread95, mean
```

The default coverage score is:

```text
min(100, unique_mosaic_pixels / 20000 * 100)
```

This is only a proxy for enrollment coverage. It is not the FocalTech
`Enrolment coverage is %d` score and should not be treated as a biometric
matching score.

Tested on:

```text
captures/20260614-142120
```

Result:

```text
input_frames: 10
usable_frames: 10
target_pixels: 20000
mosaic_size: 192x228
occupied_pixels: 24929
final_coverage_score: 100.0
```

The placement CSV gives a candidate `x`, `y`, and `rotation_deg` for every
usable capture. The mosaic remains diagnostic: small patch correlation can find
plausible joins, but it is not robust enough to prove exact fingerprint geometry.

## First User-Space Capture

The `libusb` probe successfully initialized the reader and captured a raw frame.

Command:

```sh
sudo ./tools/ft9201_probe capture --output fingerprint.raw
```

Observed successful sequence:

```text
after_blob: reg20=a5 5a 00 00
width_reg=40 50 00 00 width=64
height_reg=50 95 00 00 height=80
capture_ready_reg=bb 00 00 00
final: reg20=01 01 00 00
finger_event=01
finger_reg=a0 01 00 00
frame_header=c5 c5 frame_bytes=5122
saved 5120-byte 64x80 grayscale image to fingerprint.raw
post_capture_status_3: reg20=01 01 00 00
```

Captured file:

```text
fingerprint.raw
size: 5120 bytes
format: 64x80 8-bit grayscale, header already stripped
```

A local PNG preview was generated with:

```sh
magick -size 64x80 -depth 8 gray:fingerprint.raw fingerprint.png
```

The preview shows visible ridge detail. Both `fingerprint.raw` and `fingerprint.png` are ignored by git because they contain biometric data.

## Multi-Sample Capture Plan

The next probe step is to collect multiple enrollment-style samples in one initialized USB session:

```sh
sudo ./tools/ft9201_probe capture-many --count 10 --output-dir captures
```

The command performs:

```text
1. replay initialization/upload once
2. wait for 0x43 finger event
3. run the known frame capture sequence
4. save sample-NNN.raw and sample-NNN.pgm
5. return the device to auto-power state
6. wait for the finger event to return idle before the next sample
```

The `.raw` files are the 5120-byte 64x80 grayscale images with the `c5 c5`
frame header stripped. The `.pgm` files are viewable previews generated by the
tool without an external image converter. The `captures/` directory is ignored
by git because these files contain biometric data.

First `capture-many` trial:

```text
sample 1/10 captured successfully
post_capture_status_3: reg20=01 01 00 00
sample 2/10 wait_start_status: reg20=00 00 00 00
```

The sample was saved correctly, but the probe's status guard was too strict for
the next placement. Windows appears to poll request `0x43` through low-power or
transitional states rather than treating `reg20=00 00` as fatal. The probe now
logs a warning for non-`a5 5a`/`01 01` status and continues polling `0x43`.

Because the probe is usually run via `sudo`, the tool now chowns newly created
capture directories and files back to the invoking sudo user. This keeps the
private `0700` session directory mode while avoiding root-owned unreadable
artifacts.

Second `capture-many` trial succeeded:

```text
sudo ./tools/ft9201_probe capture-many --count 10 --output-dir captures
capture-many complete: captures/20260614-142120
```

Observed behavior:

```text
sample count: 10
raw size:     5120 bytes per sample
pgm size:     5133 bytes per sample
frame header: c5 c5 for every sample
ownership:    z:z after sudo capture
```

After the first capture, each subsequent wait started from:

```text
wait_start_status: reg20=00 00 00 00
```

Continuing to poll request `0x43` still worked reliably. Each placement returned
`finger_event=01`, then the standard `0x34/0x35/bulk-in` frame sequence produced
a valid frame.

The ten raw sample hashes were all distinct, and normalized previews showed
clear ridge detail with expected placement/angle variation. This is enough to
start treating the USB protocol as understood for basic single-frame capture.

Generated local inspection assets:

```text
captures/20260614-142120/contact-sheet-normalized.png
captures/20260614-142120/sample-001-preview.png
```

These are generated biometric artifacts and should remain untracked.

## Minimal libfprint Prototype

A first `FpImageDevice` prototype has been staged in:

```text
libfprint/ft9201.c
```

Supporting import notes and Meson integration patch:

```text
libfprint/README.md
libfprint/meson-ft9201.patch
```

Driver shape:

```text
img_open:
  claim USB interface 0
  load FT9201_INIT_BLOB or /usr/lib/firmware/ft9201/ft9201-init-blob.bin
  replay the known initialization/upload sequence

change_state(AWAIT_FINGER_ON):
  poll request 0x43
  report finger-on
  run capture sequence
  submit a 64x80 FpImage
  poll 0x43 until finger-off
```

The prototype deliberately keeps the transfer sequence close to the working
probe. It is not upstream-ready while it requires the proprietary blob. It also
uses synchronous transfers during initialization, which should be converted to a
finer asynchronous state machine after basic libfprint capture is proven.

Local compile status:

```text
first external build: succeeded after installing meson, libgusb, glib2-devel,
gtk-doc
```

First `img-capture` run:

```text
Selected device 0 (FocalTech FT9201) claimed by ft9201 driver
initialization complete through final reg20=01 01 00 00
finger status changed to present
capture frame submitted as FpImage
finger status changed to none
Failed to detect minutiae: No minutiae found
```

This proves the libfprint driver can discover, open, initialize, wait for a
finger, capture an image, and hand it to libfprint. The remaining failure is in
NBIS minutiae extraction, not in the USB capture path.

The prototype now sets image resolution to 500 DPI (`500 / 25.4` pixels/mm),
marks the tiny fixed-area capture as partial, and supports:

```text
FT9201_DEBUG_RAW=/path/to/debug.raw
```

When set, the driver writes the exact 5120-byte image submitted to libfprint for
comparison with probe captures.

## Windows Verification Capture

A second USBPcap trace captured only a Windows verification attempt:

```text
/home/z/tmp/FT9201 - Fingerprint verification.pcapng
```

Summary:

```text
packets:          118
control setups:   57
bulk IN frames:    1
frame size:      5122 bytes logical, split as 5120 + 2
image payload:   5120 bytes after stripping c5 c5
```

The verification trace did not include firmware/config upload; the reader was
already initialized. Windows polled request `0x43` until finger-present:

```text
c0 43 value=0x0000 index=0x0000 len=1 -> 00
...
c0 43 value=0x0000 index=0x0000 len=1 -> 01
```

The verification capture sequence is the same as each enrollment capture:

```text
c0 3a value=0x0000 index=0x0030 len=4 -> bb 00 00 00
c0 3a value=0x0000 index=0x001d len=4 -> a0 01 00 00
40 34 value=0x00ff index=0x0000 len=0
40 34 value=0x0003 index=0x0000 len=0
40 35 value=0x1402 index=0x3400 len=0
bulk IN endpoint 0x83 -> 5120 bytes, first bytes c5 c5
bulk IN endpoint 0x83 -> 2 bytes
```

The returned frame started with:

```text
c5 c5
```

After capture, Windows ran the same auto-power/reset sequence:

```text
c0 3a index=0x0020 -> a5 5a 00 00
40 3b value=0x0001 index=0x001f
40 3b value=0x0001 index=0x001e
c0 3a index=0x0020 -> a5 5a 00 00
c0 3a index=0x001d -> 01 01 00 00
c0 3a index=0x0020 -> 01 01 00 00
```

Implication: verification appears to use the same `64x80` partial-frame capture
mode as enrollment. The difference is policy: enrollment collects many partial
frames for coverage, while this verification trace collected one partial frame
and handed it to the Windows/FocalTech matching stack.

## Firmware Static Analysis

The locally extracted initialization blob was disassembled with D52:

```text
firmware/ft9201-init-blob.d52
```

The disassembly strongly supports treating the blob as 8051/8052-family
executable code rather than a passive configuration table:

```text
0000: ljmp X0066
```

The file contains normal 8051-looking control flow and hardware access
instructions: `lcall`, `ljmp`, `ret`, `movx @dptr,a`, `movx a,@dptr`,
`djnz`, bit tests, and direct SFR-style accesses.

Important caveat: D52 disassembles linearly and will also interpret embedded
data as instructions. Some decoded regions are almost certainly data or jump
tables. Treat the output as a map of candidate routines, not as a perfect
source listing.

### Dispatch-Like LJMP Table

There is a very regular block of 3-byte `LJMP` entries from `0x05bb` through
`0x06c8`. Interpreted as 90 entries starting at `0x05bb`, most entries jump to
the same default handler `0x078b`; only 13 entries jump elsewhere:

```text
entry  offset  target
0x00   0x05bb  0x06c9
0x13   0x05f4  0x0737
0x30   0x064b  0x06ed
0x48   0x0693  0x0777
0x49   0x0696  0x0742
0x4b   0x069c  0x06f2
0x4c   0x069f  0x0700
0x4d   0x06a2  0x070b
0x4e   0x06a5  0x0719
0x51   0x06ae  0x0727
0x53   0x06b4  0x072c
0x58   0x06c3  0x0755
0x59   0x06c6  0x0766
```

Raw bytes around the table:

```text
05bb: 02 06 c9
05be: 02 07 8b
...
05f4: 02 07 37
...
064b: 02 06 ed
...
0693: 02 07 77
0696: 02 07 42
0699: 02 07 8b
069c: 02 06 f2
069f: 02 07 00
06a2: 02 07 0b
06a5: 02 07 19
...
06ae: 02 07 27
...
06b4: 02 07 2c
...
06c3: 02 07 55
06c6: 02 07 66
```

This looks like a command dispatch table, but the index base is not proven. The
known USB requests (`0x34`, `0x35`, `0x3a`, `0x3b`, `0x43`) do not line up
cleanly with table entries if the table starts at `0x05bb`. The code before the
table may normalize the command number before dispatching, or this table may be
for an internal firmware command set rather than direct USB `bRequest` values.

No direct `MOV DPTR,#0x05bb` reference was found in the blob. This suggests the
dispatch mechanism is either obscured by linear disassembly, enters the table by
fall-through/branching, or uses resident ROM code outside the uploaded blob.

### Handler Skeletons

The non-default table targets are small wrappers around shared helpers:

```text
0x06c9: call 0x00b7, 0x1660, optional 0x0b0e, 0x0051, then jump 0x5d7a
0x06ed: call 0x0df9, then common exit 0x0786
0x06f2: call 0x00b7, 0x0008, 0x0051, 0x0a59, then exit
0x0700: call 0x00b7, 0x0039, 0x0a59, then exit
0x070b: call 0x00b7, 0x0008, 0x0039, 0x0a59, then exit
0x0719: call 0x00b7, 0x0e86, 0x0051, 0x0a59, then exit
0x0727: call 0x0fcd, then exit
0x072c: call 0x00b7, 0x172f, 0x0a59, then exit
0x0737: call 0x00b7, 0x1b08, 0x0a59, then exit
0x0742: call 0x00b7, 0x19aa, 0x0bae, 0x004b(a=4), 0x0a59, then exit
0x0755: call 0x00b7, inline setup, 0x00e6, 0x0a59, then exit
0x0766: call 0x00b7, 0x1a03, 0x0b51, 0x0051, 0x0a59, then exit
0x0777: call 0x00b7, 0x1b08, 0x0b51, 0x0b1d, 0x0a59, then exit
```

Likely shared helpers:

```text
0x00b7: common prologue / device-state setup
0x0786: common success-style exit path
0x078b: default/common fallback handler
0x0a59: common finalization or response helper
0x0d03: low-level helper that includes MOVX writes through DPTR
```

Several handlers call addresses outside the uploaded 10432-byte blob, for
example `0x5d7a`, `0x61b4`, `0x730a`, and `0x7c30`. That implies the uploaded
blob is not a complete firmware image. It likely runs as a patch/config program
on top of resident ROM routines already present in the device.

### Sensor-Iteration Evidence

The blob contains loops and external-memory operations that could plausibly
walk hardware buffers or registers, for example:

```text
movx @dptr,a
movx a,@dptr
djnz ...
```

However, the disassembly does not currently show a clear loop over `64 * 80`
pixels, nor a reliable hardcoded `0x1402` frame-size constant. Earlier raw-byte
matches for `14 02` appear to cross instruction boundaries in the D52 output,
so they should not be treated as evidence for a 5122-byte firmware constant.

Current conclusion: the dispatch-like table and handlers are useful landmarks,
but they do not yet reveal a larger hidden capture mode. The next useful step is
dynamic correlation: issue controlled USB requests while logging which visible
device states change, then map those state changes back to candidate handlers.

## Enrollment Frame Stitching Experiment

The 20 enrollment frames from the original Windows USBPcap trace were extracted
and stitched with:

```sh
python3 tools/ft9201_stitch.py \
  "/home/z/tmp/ft9201 - Insert Reader + Register First Fingerprint.pcapng" \
  --output-dir captures/pcap-enrollment-stitch
```

Generated local outputs:

```text
captures/pcap-enrollment-stitch/frame-001.raw ... frame-020.raw
captures/pcap-enrollment-stitch/frame-001.pgm ... frame-020.pgm
captures/pcap-enrollment-stitch/contact-sheet.pgm
captures/pcap-enrollment-stitch/contact-sheet.png
captures/pcap-enrollment-stitch/mosaic.pgm
captures/pcap-enrollment-stitch/mosaic.png
captures/pcap-enrollment-stitch/stitch-report.txt
```

The contact sheet shows 20 clear `64x80` ridge patches with varying ridge
direction and curvature. The graph-based stitch produced a larger `164x248`
diagnostic mosaic. The best joins had moderate-to-good normalized edge
correlation, for example:

```text
frame parent score dx dy angle overlap
015   001    0.737 +24 +12 +10 2656
013   017    0.767 +16 -8 -10 3392
002   006    0.787 +20 +20 +0 2640
```

Several joins were weaker, so the mosaic should not be interpreted as proof that
Windows stores a literal stitched fingerprint image. It is evidence that the 20
captures contain overlapping/related ridge patches and that enrollment is
consistent with a coverage-building model.

Likely interpretation: Windows/FocalTech collects many small partial patches
until it has enough coverage. The stored template may still be a set of local
patch descriptors rather than one reconstructed bitmap.

## Sliding Capture Experiment

The probe now has a `capture-slide` command for testing whether the reader can
produce a swipe-like ordered sequence while a finger moves across the small
sensor:

```sh
sudo ./tools/ft9201_probe capture-slide \
  --count 30 \
  --duration-ms 3000 \
  --output-dir captures
```

Behavior:

```text
1. initialize the reader unless --no-init is supplied
2. wait once for finger-present/event via request 0x43
3. repeatedly run the known capture sequence
4. save slide-NNN.raw and slide-NNN.pgm
5. write slide-manifest.csv with per-frame timing
```

This is not yet known to be a true swipe mode. It reuses the same per-frame
capture command sequence as normal press captures. The purpose is to determine
whether slow finger movement can produce a sequence of adjacent overlapping
patches suitable for `fpi_assemble_frames()`-style processing or another
ordered registration method.

First sliding trial:

```text
captures/20260615-130807
```

The run produced 26 frames at about `120 ms` per frame (`~8.3 fps`), but only
`slide-001.raw` contained real ridge data. Frames `002` through `026` were
effectively blank/noise (`min=0`, `max=1`, `p95-p5=0`). This suggests the normal
post-frame auto-power/re-arm sequence may make repeated same-touch captures
meaningless.

An experimental option was added to skip the post-frame auto-power sequence
during sliding capture:

```sh
sudo ./tools/ft9201_probe capture-slide \
  --no-auto-power \
  --count 30 \
  --duration-ms 3000 \
  --output-dir captures
```

This keeps normal `capture` and `capture-many` behavior unchanged. It is only a
probe to determine whether the hardware can return multiple usable frames from a
single continuous finger contact.

Second sliding trial with `--no-auto-power`:

```text
captures/20260615-134226
```

The run again produced 26 frames at about `120 ms` per frame (`~8.3 fps`), this
time with `auto_power=0` recorded in `slide-manifest.csv`. The result was the
same as the normal sliding trial:

```text
slide-001.raw: real ridge data, p95-p5=107
slide-002.raw ... slide-026.raw: blank/noise, min=0, max=1, p95-p5=0
```

Implication: simply skipping the post-frame auto-power writes is not enough to
get multiple useful frames from one continuous finger contact. The device likely
requires a new finger event, a different per-frame re-arm command, or a capture
mode we have not identified yet.

Next experiment: wait for a fresh request `0x43` event before every sliding
frame, instead of waiting only once before frame 1:

```sh
sudo ./tools/ft9201_probe capture-slide \
  --wait-each-frame \
  --count 10 \
  --duration-ms 6000 \
  --wait-timeout 1000 \
  --output-dir captures
```

If this produces more than one usable frame, then the device can re-arm during
continuous contact or motion and the probe needs to respect its event cadence.
If it times out or still produces blank frames, valid captures probably require
a true finger-off/finger-on cycle or a different command sequence.

## Re-Arm Probe Experiment

The `--wait-each-frame` sliding test showed that request `0x43` only produces a
fresh event after a new sensor contact. Holding the same contact down does not
produce another event, even with a longer wait timeout. That points to the
known firmware path being contact-gated rather than motion-gated.

To investigate whether another register or state bit can re-arm acquisition
without a finger lift, the probe has a `rearm-probe` command:

```sh
sudo ./tools/ft9201_probe rearm-probe \
  --count 5 \
  --output-dir captures
```

This command:

```text
1. initializes the reader unless --no-init is supplied
2. waits for one 0x43 finger event
3. dumps selected registers after the event
4. repeatedly captures frames without the normal post-frame auto-power writes
5. dumps selected registers before and after each capture attempt
6. runs the normal post-frame auto-power sequence once at the end
```

Outputs:

```text
rearm-registers.csv
rearm-frames.csv
rearm-001.raw / rearm-001.pgm ...
```

`rearm-frames.csv` includes `min`, `max`, `p05`, `p95`, and `spread95` so blank
frames can be identified quickly. `rearm-registers.csv` records the selected
register state around the valid first frame and subsequent blank attempts.

What to look for:

```text
- any register that changes after the first valid capture but not after blank captures
- any register that returns to the Windows-observed ready values only after finger lift
- whether registers 0x1d, 0x1e, 0x1f, 0x20, 0x30, or 0x41 expose a re-arm latch
```

If no useful state transition appears, the uploaded firmware probably exposes
only one valid frame per physical contact through this command path.

First `rearm-probe` run:

```text
captures/20260615-143940
```

Frame statistics:

```text
frame 1..5: min=39 max=238 p05=72 p95=200 spread95=128
```

All five `.raw` files had the same SHA-256:

```text
3ab122edb96ee4986df121b28a4fbeab54140a802f32c26c2fea81187f39724d
```

Interpretation: skipping the final auto-power sequence lets the host read a
nonblank image repeatedly, but the repeated frames are byte-for-byte identical.
That strongly suggests replay of the last captured frame from a device buffer,
not fresh sensor acquisition.

The selected register rows stayed unchanged from `after_event` through every
repeated capture:

```text
reg1d=a0010000
reg1e=01010000
reg1f=01a50000
reg20=a55a0000
reg30=bb000000
reg41=0f000000
```

After the final auto-power sequence, most sampled registers returned the
`01010000` low-power/armed-looking value. This points to the real boundary being
between the active buffered-image state and the auto-power/armed state.

The probe now accepts `--rearm-mode` so small candidate write sequences can be
tested between repeated captures:

```sh
sudo ./tools/ft9201_probe rearm-probe --count 5 --rearm-mode capture-ready
sudo ./tools/ft9201_probe rearm-probe --count 5 --rearm-mode init-regs
sudo ./tools/ft9201_probe rearm-probe --count 5 --rearm-mode auto-power
sudo ./tools/ft9201_probe rearm-probe --count 5 --rearm-mode auto-power-init-regs
```

Useful outcomes:

```text
- different nonblank frame hashes: likely fresh acquisition
- identical nonblank hashes: buffered replay
- first nonblank then blank frames: re-arm sequence invalidates buffer without reacquiring
- timeout or 0x43 silence after auto-power: firmware requires true finger lift/re-touch
```

Follow-up `--rearm-mode` runs:

```text
captures/20260615-144554  capture-ready
captures/20260615-144605  init-regs
captures/20260615-144615  auto-power
captures/20260615-144623  auto-power-init-regs
```

Results:

```text
capture-ready:
  frames 1..5 nonblank, spread95=107, all raw hashes identical

init-regs:
  frames 1..5 nonblank, spread95=149, all raw hashes identical

auto-power:
  frame 1 nonblank, spread95=143
  frames 2..5 blank/noise, spread95=0

auto-power-init-regs:
  frame 1 nonblank, spread95=126
  frames 2..5 blank/noise, spread95=0
```

Interpretation:

```text
- Rewriting capture-ready (`reg30=0x00bb`) does not trigger acquisition.
- Replaying the small init register set (`0x22`, `0x23`, `0x01`, `0x41`,
  `0x30`) does not trigger acquisition.
- The auto-power writes (`0x1f=1`, `0x1e=1`) do clear the active/buffered
  image state and move sampled registers to the low-power/armed-looking
  `01010000` pattern.
- Once in that armed state, repeated capture commands while the same finger
  remains down return blank/noise frames rather than a fresh image.
```

Current conclusion: with the Windows-observed firmware and command path, the
reader appears to support one fresh image per contact event. Holding the same
contact down can either replay the buffered image if auto-power is skipped, or
return blank/noise after auto-power arms the device. A true re-acquisition
seems to require a physical finger lift/re-touch, a currently unknown command,
or different firmware/configuration.

## Android Biometric Stack Notes

Relevant AOSP path:

```text
/home/z/Work/Android_Source/hardware/interfaces/biometrics/fingerprint/
```

The Android fingerprint code is useful mostly for architecture, not for a
directly reusable matcher. The public AIDL/HIDL layers define a HAL contract:
`enroll`, `authenticate`, `detectInteraction`, `cancel`, enumeration/removal,
challenge handling, and callbacks such as `onAcquired`,
`onEnrollmentProgress`, `onAuthenticationSucceeded`, and
`onAuthenticationFailed`. The actual image processing, template construction,
and matching are expected to live below this boundary in vendor HAL code.

The current AIDL contract in `ISession.aidl` says enrollment may emit multiple
`onAcquired` guidance messages and multiple `onEnrollmentProgress` updates. The
operation completes only when the HAL reports `remaining=0`. Authentication is
similar: the HAL may emit `onAcquired` guidance, and then either accepts a
finger, rejects the attempt, or reports a terminal error.

`AcquiredInfo.aidl` has a useful vocabulary for our own enrollment state
machine:

```text
GOOD
PARTIAL
INSUFFICIENT
SENSOR_DIRTY
TOO_SLOW
TOO_FAST
IMMOBILE
RETRYING_CAPTURE
LIFT_TOO_SOON
```

`IMMOBILE` is especially relevant to the FT9201: it means the same area of the
finger has already been captured during enrollment, and that enrolling multiple
areas improves rejection behavior. This aligns with the Windows FocalTech
adapter strings that mention coverage, sample count, and subtemplates.

The AOSP `aidl/default` implementation is a virtual HAL for testing and UI
development. It is backed by system properties, not real hardware. It simulates
enrollment/authentication timing and acquired-info sequences, but it does not
contain a real minutiae extractor, coverage algorithm, or patch-template
matcher. Its `matchingAlgorithm` component is reported as sensor metadata, not
implemented as reusable source.

The goldfish/ranchu emulator HAL is in:

```text
/home/z/Work/Android_Source/device/generic/goldfish/hals/fingerprint/
```

This is more concrete than the generic virtual HAL, but it is still an emulator
shim rather than a fingerprint image implementation. `session.cpp` listens on
the qemud `fingerprintlisten` channel for messages such as `on:<fid>` and
`off`. During enrollment it reports `onAcquired(GOOD)` and advances a tiny
two-step state machine until `onEnrollmentProgress(..., remaining=0)`. During
authentication it treats the incoming emulator finger id as the claimed
fingerprint and asks `Storage::authenticate(enrollmentId)` whether that id was
previously enrolled.

`storage.cpp` stores only metadata: authenticator id, secure user id, and a set
of enrolled integer ids in `/data/vendor_de/<user>/fpdata/sensor<id>.bin`.
Authentication is set membership plus lockout bookkeeping. There are no raw
images, features, minutiae, coverage maps, subtemplates, or image-quality
checks.

The older legacy interface in `hardware/libhardware/include/hardware/fingerprint.h`
shows the same split. A vendor module receives `enroll()` and `authenticate()`
requests, then reports `FINGERPRINT_ACQUIRED_*`,
`FINGERPRINT_TEMPLATE_ENROLLING`, and `FINGERPRINT_AUTHENTICATED` callbacks.
The framework stores IDs and manages lifecycle/UI, while the HAL owns the
template and matching decisions.

Implications for the FT9201/libfprint work:

```text
- AOSP does not appear to provide an open fingerprint image matcher we can lift.
- Android supports the same multi-sample, feedback-driven enrollment model we
  want, but expects the HAL/vendor implementation to decide coverage and match.
- Our libfprint option 2 should therefore mirror the HAL responsibility: a
  custom FpDevice captures one 64x80 patch per contact, computes patch quality,
  rejects duplicates/immobile samples, adds useful distinct samples to an
  enrollment template, and verifies by matching a live patch against stored
  subtemplates.
- The coverage diagnostic tool is a reasonable prototype for the enrollment
  coverage side, but the production matcher should probably store features per
  patch rather than rely on a stitched mosaic bitmap.
```

## Open Source Biometric Building Blocks

The most promising open-source options found so far are building blocks rather
than a ready-made replacement for the FocalTech Windows engine adapter.

### NBIS / libfprint's current path

NIST NBIS is public domain and includes:

```text
- MINDTCT: minutiae extraction and minutiae quality assessment
- BOZORTH3: minutiae matching, one-to-one and one-to-many
- NFIQ: classic fingerprint quality scoring
```

libfprint already uses the NBIS-style image path for `FpImageDevice` drivers.
For the FT9201, this path currently fails because a single 64x80 patch produces
too few reliable minutiae for `mindtct`/Bozorth-style matching. NBIS remains
useful as a reference and possibly as a back-end if we can aggregate enough
patches into a larger synthetic/template representation, but it does not solve
the small-patch enrollment problem by itself.

An experimental local harness was added:

```text
tools/ft9201_nbis_eval.c
```

It links against the patched NBIS static library built by the local libfprint
checkout:

```sh
make -C tools ft9201_nbis_eval
```

Example extraction:

```sh
./tools/ft9201_nbis_eval extract captures/20260614-142120/sample-*.raw
```

Initial results on `captures/20260614-142120`:

```text
sample-001.raw: minutiae=1 avg_reliability=0.7274
sample-002.raw: minutiae=1 avg_reliability=0.1949
sample-003.raw: minutiae=1 avg_reliability=0.0679
sample-004.raw: minutiae=0
sample-005.raw: minutiae=1 avg_reliability=0.0642
sample-006.raw: minutiae=1 avg_reliability=0.7087
sample-007.raw: minutiae=1 avg_reliability=0.1629
sample-008.raw: minutiae=0
sample-009.raw: minutiae=1 avg_reliability=0.1818
sample-010.raw: minutiae=1 avg_reliability=0.1783
```

Using `--partial` made little difference for these samples. This confirms that
the FT9201 images are likely around normal fingerprint sampling density, but
each 64x80 contact patch contains too little field-of-view for a traditional
minutiae matcher.

Mosaic extraction is more promising:

```text
captures/pcap-enrollment-stitch/mosaic.pgm:
  164x248, minutiae=17, avg_reliability=0.3309

captures/20260614-142120/coverage-mosaic.pgm:
  192x228, minutiae=23, avg_reliability=0.2720
```

Bozorth scores:

```text
pcap mosaic vs itself:       122
coverage mosaic vs itself:   209
coverage vs pcap mosaic:      10
single patch vs single patch:  0
single patch vs mosaic:        0
```

Interpretation: NBIS/Bozorth can score aggregated images once there are enough
minutiae, but individual FT9201 patches are far below the computable/useful
range. The low cross-mosaic score also suggests our current stitch/coverage
mosaic is not yet a reliable canonical fingerprint template. For libfprint,
plain `FpImageDevice` remains a poor fit unless we can produce consistent
aggregated images or teach a custom `FpDevice` to store and compare multiple
patch/subtemplate records.

### Preprocessing Experiment

`tools/ft9201_preprocess.py` was added to generate diagnostic ridge-enhancement
variants:

```text
- percentile contrast stretch
- local normalization
- unsharp masking
- high-pass emphasis
- eight-orientation Gabor filter bank
- inversion
- 2x/3x nearest and bilinear scaling
- border padding
```

Example:

```sh
python3 tools/ft9201_preprocess.py \
  captures/20260614-142120/sample-001.raw \
  captures/20260614-142120/sample-006.raw \
  --output-dir /tmp/ft9201-preprocess-test

./tools/ft9201_nbis_eval extract /tmp/ft9201-preprocess-test/sample-001/*.pgm
```

Initial observations:

```text
- Raw 64x80 patches stayed around 0-1 minutiae.
- Local normalization/high-pass/unsharp sometimes raised a patch to 2 minutiae.
- 2x scaling sometimes raised a patch to 4-5 minutiae.
- Border padding raised counts to 5-8 minutiae, but these are suspicious
  because the border can create artificial ridge endings.
- 3x scaling generally produced 0 minutiae in the quick test.
- The Gabor bank behaved similarly to local normalization/high-pass: one raw
  64x80 output minutia for the test samples, 2-5 minutiae for some 2x/inverted
  variants, and 6-8 with border padding.
```

Bozorth scores for same-session preprocessed patch pairs were still zero:

```text
stretch-border sample-001 vs sample-006:   0
highpass-border sample-001 vs sample-006:  0
localnorm-scale2n sample-001 vs sample-006: 0
unsharp-scale2n sample-001 vs sample-006:   0
gabor sample-001 vs sample-006:             0
gabor-scale2n sample-001 vs sample-006:     0
```

Interpretation: preprocessing can make NBIS report more minutiae, but the extra
features are not yet discriminating or stable enough for isolated-patch
Bozorth matching. Enhancement may still help a texture/correlation-based patch
matcher and may improve aggregated mosaics, but it does not appear to turn a
single 64x80 contact patch into a conventional minutiae template.

Gabor-before-stitch experiment:

```sh
python3 tools/ft9201_preprocess.py \
  captures/pcap-enrollment-stitch/frame-*.raw \
  --output-dir /tmp/ft9201-pcap-gabor-variants

# stage each frame-XXX/gabor.pgm as frame-XXX.pgm, then:
python3 tools/ft9201_coverage.py analyze captures/pcap-enrollment-gabor-stitch
```

The coverage tool now accepts `.pgm` frames as well as `.raw` frames. The
generated Gabor mosaic is:

```text
captures/pcap-enrollment-gabor-stitch/coverage-mosaic.pgm
```

Direct comparison using the same coverage-mosaic algorithm:

```text
raw coverage mosaic:
  path: captures/pcap-enrollment-stitch/coverage-mosaic.pgm
  size: 184x204
  occupied_pixels: 27689
  NBIS minutiae: 25
  avg_reliability: 0.3120
  self Bozorth score: 244

Gabor coverage mosaic:
  path: captures/pcap-enrollment-gabor-stitch/coverage-mosaic.pgm
  size: 140x264
  occupied_pixels: 30292
  NBIS minutiae: 33
  avg_reliability: 0.5601
  self Bozorth score: 367

Gabor coverage mosaic vs raw coverage mosaic:
  Bozorth score: 22
```

Interpretation: applying Gabor enhancement before stitching appears to produce
a mosaic that NBIS likes better in isolation: more minutiae, higher average
reliability, and higher self-score. The low cross-score against the raw mosaic
means it is not yet proof of a stable template, but it is a useful direction for
aggregated-image experiments.

## Windows Engine Algorithm Clues

The raw strings in `firmware/windows_drivers/ftWbioEngineAdapter.dll` reveal
more about the proprietary matcher than the exported interface. The DLL exports
only `WbioQueryEngineInterface`, but internal log strings expose the algorithm
pipeline.

The matching code does not look like a conventional minutiae-only matcher. It
looks much closer to a scale-space local-feature detector/descriptor pipeline,
roughly SIFT/BRISK-like and adapted for small fingerprint patches:

```text
FtGetTemplate
  FtGetImageQualityInter
  FtCreateImage
  FtGetMfsFeatures
    FtCreateInitImg
    FtBuildGaussPyr
    FtBuildDogPyr
    FtScaleSpaceExtrema
    FtCalcFeatureScales
    FtCalcMfsFeatureOris
    FtComputeDescriptors
```

There is also a parallel `FtGetMfbFeatures` path:

```text
FtGetMfbFeatures
  FtCreateInitImg
  FtBuildGaussPyr
  FtBuildDogPyr
  FtScaleSpaceExtrema
  FtCalcFeatureScales
  FtCalcMfsFeatureOris
  FtComputeDescriptors
  FtMfbDescriptors
```

Other internal names:

```text
FtDeriv3D
FtHessian3D
FtInterpContr
FtIsTooEdgeLike
FtCalcBriskFeatureOris
FtMfsOriHist
FtMfbOriHist
FtHistToDescr
FtFeatureCmp
CalBoolDescriDist
FtRansacNew
FtRansacAngle_32f
FtRansacEdage_32f
FtEstimateRotParms
FtGetUniformRegSizeAll
FtGetUniformRegSizeAllInRect
FtGenBinImgForSamllSensor
```

The likely verification flow is:

```text
1. Extract local scale-space extrema from the small fingerprint patch.
2. Assign orientations and compute descriptors for those features.
3. Compare descriptors with a boolean/binary descriptor distance
   (`CalBoolDescriDist`).
4. Use RANSAC to reject geometrically inconsistent matches and estimate a
   transform between template and sample.
5. Score the match using geometrically consistent feature matches and uniform
   matched-region size.
```

This explains why NBIS minutiae extraction struggles on isolated 64x80 frames:
the Windows/FocalTech matcher probably was not depending on full minutiae
templates per patch. It was extracting more general local descriptors from
ridge texture and matching them with geometric verification.

Enrollment/template strings confirm a multi-subtemplate model rather than one
large stitched image:

```text
ST_FocalEnrollTemplate
ST_Feature
subtemplates[%d].pTemplateFeature
subtemplates[%d].nFeatureNum[0]
subtemplates[%d].nFeatureNum[1]
currentSubtemplatesNum
MAX_SUBTEMPLATES_PER_FINGER
algorithm_max_templates
enroll_max_templates
enroll_duplicate_area_check_enable
enroll_score_threshold
enroll_delta_threshold
enroll_angle_threshold
Enrolment coverage is %d
current enroll sample count is %d
```

Duplicate/coverage handling seems to compare each new enrollment patch against
existing subtemplates and reject excessive overlap:

```text
FtEnrollTipsTemplate
  FtVerifyTwoTemplate
  overlap area, ret = -1

FtEnrollByTemplate
  pTempMatchHmatrix
  pMatchPointFlg
```

Template update after verification is also explicit:

```text
fingerprint_dynamic_update
dynamic_update_thread
FtTemplateUpdate
FtTemplateReplace
FtTemplateExtraAreaRefresh
increase subtemplates
replace template ... area and quality is better
replace no useful subtemplate
```

The engine logs quality gates and configuration knobs:

```text
quality, area, condition/humidity
Rejecting image due to poor quality
Rejecting image due to small area
dirty_finger_enable
dirty_finger_quality
dirty_finger_cond
image_quality_score
verify_quality_score
valid_area_scale
verify_level
update_level
quickly_verify_enable
update_template_threshold
update_template_area_threshold
update_template_outside_enable
template_buffer_enable
```

Implication for our implementation: the closest open approach is probably not
NBIS/minutiae subtemplates and not a trusted stitched mosaic. It is a
small-patch local-feature descriptor matcher:

```text
- preprocess patch: normalize/ridge enhance, possibly Gabor
- detect local extrema/corners/blobs in ridge texture
- compute compact orientation-aware descriptors around those points
- match descriptor pairs between live patch and stored subtemplates
- use RANSAC/affine or similarity transform to reject false matches
- score by inlier count, descriptor distance, transform consistency, and
  covered region
- during enrollment, store multiple non-overlapping high-quality subtemplates
```

Potential open building blocks to investigate from this clue:

```text
- OpenCV ORB/BRISK/SIFT-style experiments offline
- a small custom binary descriptor over Gabor/orientation patches
- phase/ridge texture correlation as a fallback where keypoint count is low
```

Initial open feature extractor:

```text
tools/ft9201_features.py
```

This tool currently:

```text
- locally standardizes each 64x80 patch
- computes a Gabor-enhanced ridge image
- estimates local ridge orientation and coherence
- selects non-maximum-suppressed keypoints from ridge response
- samples a local patch in the keypoint's ridge-orientation frame
- builds a binary pair-comparison descriptor
- canonicalizes the descriptor for the 180-degree ridge-orientation ambiguity
- optionally matches two feature CSV files and reports RANSAC-style
  rotation/translation inliers
```

Example first run:

```sh
python3 tools/ft9201_features.py extract \
  captures/20260614-142120/sample-001.raw \
  captures/20260614-142120/sample-006.raw \
  --output-dir /tmp/ft9201-features-test
```

Produced:

```text
sample-001.raw: 29 features
sample-006.raw: 18 features
```

Descriptor-only matching between those two patches produced several candidate
matches, but only a small subset survived the initial geometric consistency
check. That is expected at this stage: this is a diagnostic feature pipeline,
not a tuned matcher. The next work is to tune descriptor stability and improve
RANSAC scoring/thresholds with same-finger and different-finger datasets.

Corpus correlation mode:

```sh
python3 tools/ft9201_features.py corpus \
  captures/20260614-142120 \
  --output-dir captures/feature-corpus-test
```

This extends the open feature extractor into a non-stitching enrollment
diagnostic. It extracts the same local descriptors from each frame, compares
all frame pairs, keeps descriptor matches that survive the similarity-transform
RANSAC check, then counts which individual features are repeatedly supported by
other captures.

Outputs:

```text
pairwise.csv             per-pair descriptor matches and RANSAC inliers
feature-support.csv      per-feature support count and matched images
correlated-features.csv  subset meeting the configured support threshold
clusters.csv             connected components of inlier-linked features
cluster-edges.csv        accepted inlier links used to build clusters
corpus-report.txt        ranked summary
```

This is deliberately not a biometric decision function yet. It is a way to
measure whether the local-feature path can find recurring, geometrically
consistent ridge-texture features across an enrollment corpus. Clusters that
include multiple features from the same image should be treated as possible
false-match chains caused by repeated ridge texture; `clusters.csv` includes
`duplicate_image_count` and `max_features_per_image` to make those cases easier
to filter.

The stricter corpus mode now defaults to mutual descriptor matches and
conflict-free cluster construction. Cluster support is counted only from
accepted edges that pass the pair-level inlier/average-distance filters and do
not introduce more than one feature from the same source frame into a cluster.
This eliminated the earlier 313-feature all-frame cluster on the Windows
enrollment capture and produced smaller candidate clusters:

```text
frames: 20
features: 496
pairs: 190
pairs_with_at_least_3_inliers: 12
features_with_support_at_least_2: 9
clusters: 35
largest cluster: 4 features from 4 images, duplicate_images=0
```

Directory-to-corpus matching experiment:

```sh
python3 tools/ft9201_features.py match-dir \
  captures/20260614-232116 \
  captures/pcap-enrollment-stitch/corpus-features \
  --output-dir captures/match-dir-test
```

This extracts features from every probe `.raw`/`.pgm` in the first directory
and compares each probe frame against every frame in an existing corpus output
directory. The corpus directory is expected to contain
`frames/<frame>/features.csv`, as produced by `corpus`.

Outputs:

```text
all-matches.csv   every probe/gallery comparison, ranked per probe
best-matches.csv  the rank-1 corpus frame for each probe
match-report.txt  summary of accepted best matches
```

The current acceptance rule is a diagnostic threshold, not an authentication
decision: at least 3 RANSAC inliers and average inlier Hamming distance no
greater than 32. The rank gap between the best and next-best corpus frames is
important when judging whether a match is meaningful.

After comparing three 20-frame experiments against the Windows enrollment
corpus, the simple threshold was too permissive:

```text
simple rule, inliers >= 3 and hamming <= 32:
same finger, same orientation:   12/20 accepted
same finger, mixed orientation:   7/20 accepted
wrong finger:                     4/20 accepted
```

The default `match-dir` rule is now a stricter composite:

```text
accept if:
  inliers >= 5 and avg_inlier_hamming <= 32
  or inliers >= 4 and avg_inlier_hamming <= 16
  or inliers >= 3 and avg_inlier_hamming <= 12
```

On those same saved result sets this gave:

```text
same finger, same orientation:    8/20 accepted
same finger, mixed orientation:   4/20 accepted
wrong finger:                     0/20 accepted
```

`subtemplate-scores.csv` records early multi-subtemplate evidence across the
top ranked corpus frames. A naive aggregate score over weak evidence improved
same-finger recall but also accepted many wrong-finger samples, so aggregate
score is diagnostic only by default. The safer signal is the count of
independently accepted corpus subtemplates.

Second-stage geometric diagnostics were added to `match-dir`:

```text
residual_rms
residual_max
overlap_ratio
neighbor_consistency
neighbor_hits
neighbor_total
geometry_score
```

The current `geometry_score` combines inlier count, inlier Hamming distance,
RANSAC residual, sampled patch overlap, and neighbor-layout consistency. It is
reported only; it does not change the accept decision yet.

Initial full-corpus diagnostic runs:

```text
same direction:
  accepted 8/20
  accepted geometry_score median 64.23, range 47.16..83.80
  rejected geometry_score median 53.65, range 42.59..71.18

mixed direction:
  accepted 4/20
  accepted geometry_score median 65.90, range 53.57..83.14
  rejected geometry_score median 47.03, range 40.64..56.77

opposite direction:
  accepted 3/20
  accepted geometry_score median 58.44, range 52.50..58.84
  rejected geometry_score median 50.84, range 37.07..73.08

wrong finger:
  accepted 0/20
  rejected geometry_score median 55.11, range 37.31..63.26
```

The new score has signal, especially on the mixed-direction set, but it is not
yet a clean security threshold. Wrong-finger best candidates can score in the
low 60s, while weak genuine opposite-direction matches can score in the low
50s. This reinforces the plan to use geometry as a secondary diagnostic and to
continue improving local descriptor distinctiveness and subtemplate evidence
fusion.

Score-rule evaluator:

```sh
python3 tools/ft9201_score_eval.py \
  same:single:/tmp/ft9201-geom-single \
  same:mixed:/tmp/ft9201-geom-multi \
  same:opposite:/tmp/ft9201-geom-opposite \
  wrong:wrong:/tmp/ft9201-geom-wrong \
  --output-dir /tmp/ft9201-score-eval
```

The evaluator reads `best-matches.csv` and `subtemplate-scores.csv`, labels
datasets as same-finger or wrong-finger, and sweeps simple AND-style threshold
rules. On the current 80-sample set:

```text
same samples:  60
wrong samples: 20

best zero-false-accept rule:
  current composite
  true accepts: 15/60
  false accepts: 0/20
  by dataset: mixed 4/20, opposite 3/20, single 8/20

frontier if false accepts are allowed:
  1 false accept: 20/60 true accepts
    inliers >= 2, hamming <= 16, weighted_inliers >= 0.5, geometry >= 45
  2 false accepts: 20/60 true accepts
    inliers >= 2, hamming <= 16, weighted_inliers >= 0.5
  3 false accepts: 21/60 true accepts
    inliers >= 3, hamming <= 20
```

This confirms that the current composite rule remains the best simple rule if
the target is zero false accepts on the current wrong-finger set. The relaxed
rules show that additional recall exists, but it comes from the same signal
region occupied by wrong-finger near-matches. That points back to descriptor
distinctiveness and richer subtemplate fusion rather than threshold tuning.

Descriptor improvement directions:

```text
- reject descriptors that are frequent across many enrollment frames
- add corpus-frequency/idf weighting to descriptor matches
- include local ridge frequency or phase, not just binary intensity comparisons
- test larger and multi-radius oriented patches
- sample several small orientation perturbations around the estimated ridge angle
- require local pair-geometry consistency among neighboring keypoints
- preserve descriptor entropy/quality stats so low-information patches are downweighted
```

Initial descriptor audit command:

```sh
python3 tools/ft9201_features.py descriptor-audit \
  captures/pcap-enrollment-stitch/corpus-features \
  --output-dir captures/descriptor-audit-test
```

This command measures descriptor bit balance, nearest-neighbor Hamming
distance, and how many different corpus frames contain a descriptor within a
chosen close-distance threshold. On the existing Windows enrollment corpus,
using close distance 32, 359 of 496 descriptors had close neighbors in at least
4 other frames, and 267 had close neighbors in at least 15 other frames. That
strongly supports the suspicion that the current binary descriptor often
captures generic ridge texture rather than a distinctive local landmark.

Newly extracted `features.csv` files include:

```text
descriptor_ones
descriptor_balance
patch_std
```

Older CSVs still load, but `patch_std` is unavailable and appears as zero until
the corpus is re-extracted. The next likely matcher improvement is to use the
audit results as corpus-frequency/IDF weights or to reject descriptors whose
`close_frame_count` is too high.

Frequency-aware matching experiment:

```sh
python3 tools/ft9201_features.py match-dir \
  captures/20260617-match_cand_single_direction \
  captures/pcap-enrollment-stitch/corpus-features \
  --freq-filter \
  --freq-max-close-frames 18
```

New `match-dir` columns:

```text
gallery_features_used
weighted_inliers
avg_inlier_weight
generic_inliers
```

Initial hard-filter results:

```text
--freq-filter --freq-max-close-frames 12:
same finger, same orientation: 1/20 accepted
wrong finger:                  0/20 accepted

--freq-filter --freq-max-close-frames 18:
same finger, same orientation: 8/20 accepted
wrong finger:                  0/20 accepted
```

The strict cutoff removed too much genuine evidence. A very mild cutoff did not
hurt the current composite rule, but it also did not materially improve it. The
weighted evidence is more informative: same-finger accepted matches had higher
median weighted inliers than wrong-finger best matches, but there is overlap.
For now, descriptor frequency should be treated as a diagnostic/secondary gate,
not as the primary accept rule. `--accept-min-weighted-inliers` can be used to
experiment with that secondary gate.

Opposite-direction capture baseline:

```text
captures/20260617-match-cand-opposite-direction
```

These are correct-finger captures taken deliberately opposite to the enrollment
orientation. Against the random-descriptor Windows enrollment corpus, the
current composite rule accepted 3 of 20. This is similar to the mixed-orientation
stress result and confirms that placement/orientation remains a major recall
limiter.

Experimental descriptor modes:

```text
random   original 256-bit oriented patch pair-comparison descriptor
context  random descriptor plus an 80-bit nearby-keypoint layout summary
hybrid   128 random comparison bits plus structured cell mean/gradient bits
profile  mostly structured cell mean/gradient bits
```

Descriptor mode must match between corpus generation and probe extraction:

```sh
python3 tools/ft9201_features.py corpus \
  captures/pcap-enrollment-stitch \
  --descriptor-mode hybrid \
  --output-dir /tmp/ft9201-hybrid-corpus

python3 tools/ft9201_features.py match-dir \
  captures/20260617-match-cand-opposite-direction \
  /tmp/ft9201-hybrid-corpus \
  --descriptor-mode hybrid \
  --output-dir /tmp/ft9201-hybrid-opposite
```

Initial descriptor-mode comparison:

```text
random:
  same direction:      8/20 accepted
  opposite direction:  3/20 accepted
  wrong finger:        0/20 accepted

context:
  same direction:      2/20 accepted
  opposite direction:  0/20 accepted
  wrong finger:        0/20 accepted

hybrid:
  same direction:      6/20 accepted
  opposite direction:  3/20 accepted
  wrong finger:        2/20 accepted

profile:
  same direction:      4/20 accepted
  opposite direction:  2/20 accepted
  wrong finger:        1/20 accepted
```

The structured cell/profile descriptors did not improve discrimination under
the current thresholds. Context bits eliminated wrong-finger accepts in this
test, but also crushed correct-finger recall, especially for opposite
orientation. `random` remains the best current default. The result suggests
that simply appending coarse profile or context bits to the descriptor is not
enough; local context should probably be used as a secondary verification score
rather than as hard Hamming bits in the primary descriptor.

Subtemplate selection experiment:

```sh
python3 tools/ft9201_features.py template-build \
  captures/pcap-enrollment-stitch/corpus-features \
  --output-dir /tmp/ft9201-template-supported
```

`template-build` scores enrollment frames by strong pairwise support from
`pairwise.csv` and suppresses likely duplicate frames. With the default
supported-frame selection, the Windows enrollment corpus produced 11 selected
subtemplates:

```text
frame-012 score=1564.61 strong_pairs=3 features=32
frame-014 score=677.50  strong_pairs=2 features=32
frame-013 score=672.33  strong_pairs=2 features=23
frame-017 score=670.67  strong_pairs=2 features=24
frame-001 score=576.33  strong_pairs=2 features=31
frame-002 score=383.00  strong_pairs=1 features=29
frame-006 score=383.00  strong_pairs=1 features=25
frame-015 score=286.33  strong_pairs=1 features=23
frame-008 score=285.67  strong_pairs=1 features=32
frame-005 score=279.33  strong_pairs=1 features=25
frame-011 score=279.33  strong_pairs=1 features=21
```

Matching through this selected template:

```sh
python3 tools/ft9201_features.py match-dir \
  captures/20260617-match_cand_single_direction \
  captures/pcap-enrollment-stitch/corpus-features \
  --template-csv /tmp/ft9201-template-supported/template-frames.csv \
  --output-dir /tmp/ft9201-template-supported-single
```

Current results:

```text
all 20 enrollment frames, composite rule:
  same direction:      8/20 accepted
  mixed direction:     4/20 accepted
  opposite direction:  3/20 accepted
  wrong finger:        0/20 accepted

11 selected subtemplates, composite rule:
  same direction:      6/20 accepted
  mixed direction:     3/20 accepted
  opposite direction:  2/20 accepted
  wrong finger:        0/20 accepted
```

This suggests that frame selection is not enough to improve recall by itself;
it mainly gives us a cleaner enrollment object and reduces the match surface.
The next subtemplate work should choose for complementary coverage/orientation,
not just pairwise support, and then use carefully bounded multi-subtemplate
evidence as a secondary score.

Coverage/orientation-aware selection experiment:

```sh
python3 tools/ft9201_features.py template-build \
  captures/pcap-enrollment-stitch/corpus-features \
  --selection-mode diverse \
  --max-subtemplates 6 \
  --output-dir /tmp/ft9201-template-diverse-6
```

The diversity selector still requires supported frames by default, but chooses
greedily using:

```text
- normalized pairwise support score
- new keypoint spatial bins
- new ridge-orientation bins
- new combined spatial/orientation bins
- the same duplicate suppression used by support mode
```

With `--max-subtemplates 12`, support and diversity select the same 11
supported frames, only in a different order. The policy matters when the
template is smaller. For `--max-subtemplates 6`:

```text
support mode:
  frame-012 frame-014 frame-013 frame-017 frame-001 frame-002

diverse mode:
  frame-012 frame-006 frame-005 frame-001 frame-017 frame-014
```

Six-frame match results:

```text
support mode:
  same direction:      5/20 accepted
  mixed direction:     1/20 accepted
  opposite direction:  2/20 accepted
  wrong finger:        0/20 accepted

diverse mode:
  same direction:      5/20 accepted
  mixed direction:     2/20 accepted
  opposite direction:  2/20 accepted
  wrong finger:        0/20 accepted
```

The improvement is small but directionally useful: diversity recovered one
mixed-orientation sample without increasing wrong-finger accepts. This supports
keeping diversity as an enrollment-template policy, but it is not sufficient on
its own. Better coverage selection probably needs an explicit estimate of patch
pose/overlap or a stronger second-stage local geometry score.

Controlled patch benchmark:

```text
tools/ft9201_patch_benchmark.py
```

This tool builds synthetic patch-pair tests from external fingerprint datasets.
The default size is the FT9201-sized `64x80`, but `--patch-width` and
`--patch-height` can test larger windows to isolate rotation/cropping
sensitivity. It is intended to isolate descriptor sensitivity without tuning
only against the small real FT9201 capture sets. Source datasets and generated
benchmark patches should remain outside the repository.

Build example:

```sh
python3 tools/ft9201_patch_benchmark.py build \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-patch-bench-smoke \
  --identities 4 \
  --patches-per-identity 1 \
  --scenario same:0:0:0 \
  --scenario rot10:10:0:0 \
  --scenario dx8:0:8:0
```

The build command writes `pairs.csv`, PGM/RAW patches, and a short benchmark
report. Pair labels are explicit:

```text
same   enrollment patch and probe patch from the same source fingerprint
wrong  enrollment patch and probe patch from different identities
```

Evaluate example:

```sh
python3 tools/ft9201_patch_benchmark.py eval \
  /tmp/ft9201-patch-bench-smoke \
  --output-dir /tmp/ft9201-patch-bench-smoke-eval
```

Smoke-test result on FVC2002 DB3 B:

```text
pairs: 24
same_accepts: 10/12
wrong_accepts: 0/12

by_scenario:
  same:  same=4/4 wrong=0/4
  rot10: same=2/4 wrong=0/4
  dx8:   same=4/4 wrong=0/4
```

The result is plausible for a tiny smoke test: exact/translated synthetic
patches are easy, while 10-degree rotation already reduces recall. The next use
is a larger cross-dataset sweep to compare descriptor modes and transform
sensitivity before changing the real FT9201 matcher.

Rotational-invariance sweep:

```sh
python3 tools/ft9201_patch_benchmark.py rotation-sweep \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-rotation-sweep-smoke \
  --identities 6 \
  --patches-per-identity 1 \
  --trials 24 \
  --rotation-min -30 \
  --rotation-max 30 \
  --rotation-bin 10 \
  --jobs 4
```

This command builds a gallery of enrollment patches, chooses one gallery patch
per trial, then samples a rotated probe patch from the original source
fingerprint around the same center point. This is more realistic than rotating
the already-cropped `64x80` patch, because new ridge content can enter at the
patch borders. The old cropped-patch behavior is still available with
`--rotation-source patch` for debugging.

`--jobs` uses process workers for the expensive per-trial feature extraction
and gallery matching. The sweep is deterministic because the main process
precomputes the trial choices and random seeds before dispatching work.
For less noisy per-rotation curves, `--trials-per-bin N` replaces `--trials`
and runs `N` samples in every signed interval from `--rotation-min` to
`--rotation-max` using `--rotation-bin` as the interval width.

Smoke result:

```text
gallery_patches: 6
trials: 24
rotation_source: fingerprint
top1_gallery: 23/24
top1_identity: 23/24
top1_gallery_and_accepted: 10/24

by_abs_rotation:
  0-10 degrees:  top1_gallery=8/9, top1_gallery_and_accepted=6/9
  10-20 degrees: top1_gallery=9/9, top1_gallery_and_accepted=3/9
  20-30 degrees: top1_gallery=6/6, top1_gallery_and_accepted=1/6
```

This is an encouraging result for descriptor/RANSAC ranking: the correct source
patch was top-ranked in nearly every synthetic rotation trial. The current
composite accept rule is much stricter, accepting only 9 of the 23 correct
top-ranked matches. That suggests the local descriptor is not completely
rotation-brittle on clean data; the remaining problem is turning ranked
evidence into a secure accept decision under noisy real FT9201 captures.

Synthetic mosaic simulation:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-smoke \
  --patches 8 \
  --sample-mode clustered \
  --center-jitter 20 \
  --rotation-jitter 15 \
  --patch-width 64 \
  --patch-height 80 \
  --max-features 48
```

This command samples overlapping patches from one fingerprint, matches every
patch pair, keeps RANSAC-supported edges, propagates a simple pose graph, and
writes `mosaic-ground-truth.pgm`, `mosaic-estimated.pgm`,
`pairwise-matches.csv`, `patches.csv`, and `mosaic-report.txt`.
`--sample-mode random` is also available for enrollment-like tests where patch
centers are selected independently across the valid fingerprint area and
rotations are drawn from `--rotation-min` to `--rotation-max`.

Smoke result:

```text
patches: 8
accepted_edges: 16/28
estimated_patches: 8/8
mean_angle_error_deg: 1.50
mean_translation_error: 1.82
```

This suggests descriptor correlations can recover patch layout in a controlled
overlapping synthetic case. The next question is how quickly the graph
disconnects or drifts as center jitter, rotation jitter, noise, and patch count
increase.

The mosaic simulator now reports connected components. `patches.csv` includes
`component_id` and `component_size`; `mosaic-report.txt` includes component
counts and sizes. By default, disconnected accepted-edge islands with at least
two patches are placed independently for diagnostics, which measures local
stitch quality but does not mean the relative global positions of separate
islands were inferred. `mosaic-estimated.pgm` renders only patches placed via
accepted edges.

For enrollment-like random sampling, a useful relaxed pass is:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  ~/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-random-relaxed \
  --patch-width 64 \
  --patch-height 80 \
  --patches 30 \
  --sample-mode random \
  --rotation-min -180 \
  --rotation-max 180 \
  --max-features 64 \
  --edge-min-inliers 3 \
  --edge-min-geometry 50 \
  --edge-min-neighbor 0.25 \
  --edge-max-residual 4.5
```

On the 30-patch random FVC2002 DB3 B sample, this accepted `6/435` edges,
linked `10/30` patches, and all accepted edges were correct by synthetic ground
truth. The naive `--edge-min-inliers 3` pass linked more patches but admitted
bad edges; cycle confirmation did not add edges in this sparse sample because
the strict graph contained only isolated two-patch components.

Secondary spectral descriptor:

Features now include a compact oriented spatial-frequency vector derived from
the ridge-aligned local patch around each keypoint. It stores low-frequency 2D
DCT magnitudes, preserving coarse frequency layout while remaining mostly
rotation invariant through the local ridge frame. The vector is written as
`spectral` in `features.csv`.

The benchmark tools keep this disabled for scoring by default. It can be used
as a secondary match signal with:

```sh
--spectral-weight 20 --spectral-max-distance 0.8
```

When enabled, local match ranking uses binary descriptor distance plus weighted
spectral distance. Edge thresholds and `avg_hamming` outputs still use the raw
binary descriptor distance; `avg_spectral` / `avg_inlier_spectral` are reported
separately so spectral remains a hint rather than a hard veto.

`frame-stitch` also writes descriptor visual diagnostics under `descriptors/`.
Each frame gets a frame-specific folder containing 4x-upscaled PNG tiles for the
frame, Gabor/foreground diagnostics, keypoint overlays, topology masks/events,
descriptor bitmaps, and oriented spectral descriptor grids. The consolidated
`descriptors/index.md` document renders these tiles as captioned galleries with
per-tile legends for endpoint classes, event kinds, and branch-direction arrows.
`descriptors/flow.md` embeds Rust-rendered flowchart PNGs from
`descriptors/flow/`; these show which diagnostic images feed each derived
artifact without relying on Mermaid image-node support. Topology and descriptor
annotations are drawn after upscaling.

Component expansion experiment:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  /home/z/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-expanded-test \
  --patch-width 64 \
  --patch-height 80 \
  --patches 30 \
  --sample-mode random \
  --rotation-min -180 \
  --rotation-max 180 \
  --max-features 64 \
  --edge-min-inliers 3 \
  --edge-min-geometry 50 \
  --edge-min-neighbor 0.25 \
  --edge-max-residual 4.5 \
  --spectral-weight 20 \
  --spectral-max-distance 0.8 \
  --expand-components \
  --expand-min-support 2 \
  --expand-min-inliers 2 \
  --expand-max-hamming 64 \
  --expand-min-geometry 40 \
  --expand-min-neighbor 0.25 \
  --expand-max-residual 4.5
```

Result: 10 accepted edges out of 435, including 4 expansion edges. All accepted
edges were correct against synthetic ground truth using a loose audit threshold
of 5 degrees / 8 pixels. The largest component grew to 4 patches and 13/30
patches were placed across non-singleton components. Mean linked-patch error was
0.79 degrees and 1.56 pixels. Several good two-inlier candidates remained
rejected because they did not yet have two independent component-consistent
supports; this is preferable to admitting unsupported false placements.

Overlap-correlation verifier:

`mosaic-sim` now computes a second-stage image check after RANSAC estimates a
pairwise transform. It samples the overlapping ridge-enhanced pixels and reports
signed `overlap_ncc`, polarity-insensitive `overlap_corr`, and
`overlap_pixels`. The accept gate uses `overlap_corr`, because valid
ridge-enhanced overlaps can appear with inverted polarity.

On the same 30-patch random sample, the old strict graph had tempting false
two-inlier edges. The overlap verifier separated them well: with
`overlap_corr >= 0.65`, nine good rejected edges passed the correlation check
and zero tempting wrong two-inlier edges passed it.

Relaxed NCC-gated command:

```sh
python3 tools/ft9201_patch_benchmark.py mosaic-sim \
  /home/z/Documents/fingerprint-datasets/FVC2002_DB3_B \
  --output-dir /tmp/ft9201-mosaic-ncc-relaxed \
  --patch-width 64 \
  --patch-height 80 \
  --patches 30 \
  --sample-mode random \
  --rotation-min -180 \
  --rotation-max 180 \
  --max-features 64 \
  --edge-min-inliers 2 \
  --edge-max-hamming 40 \
  --edge-min-geometry 40 \
  --edge-min-neighbor 0.25 \
  --edge-max-residual 4.5 \
  --edge-min-corr 0.65 \
  --spectral-weight 20 \
  --spectral-max-distance 0.8 \
  --expand-components \
  --expand-min-support 2 \
  --expand-min-inliers 2 \
  --expand-max-hamming 64 \
  --expand-min-geometry 40 \
  --expand-min-neighbor 0.25 \
  --expand-max-residual 4.5 \
  --expand-min-corr 0.65
```

Result: 18 accepted edges out of 435, 23/30 placed patches, 13 components, and
largest component size 7. All accepted edges were correct against synthetic
ground truth using the same 5 degree / 8 pixel audit threshold. Mean linked
patch error was 1.36 degrees and 1.74 pixels; max linked error was 4.41 degrees
and 5.13 pixels. This is the best current mosaic-sim setting on this sample.

### SourceAFIS

SourceAFIS is a maintained, permissively licensed fingerprint recognizer with
transparent intermediate algorithm data. It accepts fingerprint images and
returns similarity scores. The reference implementation is Java, with a .NET
port.

Pros:

```text
- permissive Apache-2.0 license
- complete image-to-template-to-match pipeline
- transparent algorithm internals that could be studied or ported
- more application-authentication oriented than forensic-only workflows
```

Cons for FT9201/libfprint:

```text
- Java/.NET, not C
- designed around normal fingerprint images, not necessarily 64x80 patches
- would need experiments to see whether multiple FT9201 patches can be passed
  as independent templates, fused templates, or a mosaic
- direct dependency is awkward for libfprint; a C port or extracted algorithmic
  subset would be needed for upstream-quality integration
```

This is likely the best candidate to prototype against outside libfprint.

### FingerJetFX OSE

FingerJetFX OSE is a C/C++ fingerprint feature extractor. It outputs standard
minutiae template formats and is designed for embedded use.

Pros:

```text
- C/C++ implementation
- outputs ISO/IEC 19794-2 minutiae templates
- intended for constrained systems
- can be paired with a separate matcher such as OpenAFIS
```

Cons:

```text
- LGPLv3/GPL-adjacent licensing needs care for libfprint/upstream packaging
- feature extractor only, not a full matcher
- still likely expects a larger/normal 500 DPI fingerprint image than 64x80
```

### OpenAFIS

OpenAFIS is a BSD-2-Clause C++ matcher focused on high-speed 1:N matching of
existing minutiae templates. It does not extract minutiae from images.

Pros:

```text
- C++ and permissive BSD-2-Clause license
- matcher consumes ISO/IEC 19794-2 templates
- useful if we choose FingerJetFX or another extractor that can produce
  compatible minutiae templates
```

Cons:

```text
- no image-to-minutiae stage
- focused on large-scale search, while FT9201 needs robust small-patch
  verification/enrollment first
```

### NFIQ 2

NFIQ 2 is a public-domain NIST fingerprint image quality implementation. It is
not a matcher, but it may be useful for image-quality experiments. Its own
documentation says it targets optical live-scan and ink plain-impression 500
PPI fingerprints, so 64x80 FT9201 patches may fall outside its intended domain.
It may still provide useful quality features or calibration ideas.

### Practical recommendation

Use the open projects in this order:

```text
1. Prototype SourceAFIS offline against our captured FT9201 data:
   - each 64x80 patch as an image
   - stitched/coverage mosaic as an image
   - multiple enrollment patches matched independently against one probe patch

2. If SourceAFIS produces meaningful scores, study/port the relevant algorithmic
   pieces into a small C/C++ experiment before touching libfprint internals.

3. In parallel, test FingerJetFX OSE on FT9201 PGM files to see whether it can
   extract any stable minutiae at all. If it can, test OpenAFIS as a matcher.

4. Keep NBIS/libfprint's built-in path as the upstream-friendly baseline, but
   assume a custom `FpDevice` template path is needed unless we can make
   aggregated images consistently produce enough minutiae.
```
