#include <errno.h>
#include <getopt.h>
#include <libusb.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define FT9201_VENDOR_ID  0x2808
#define FT9201_PRODUCT_ID 0x93a9

#define FT9201_INTERFACE 0
#define FT9201_EP_BULK_OUT 0x02
#define FT9201_EP_BULK_IN  0x83

#define FT9201_TIMEOUT_MS 5000
#define FT9201_POLL_INTERVAL_MS 80

#define FT9201_REQ_GET_SENSOR_INT_PORT_STATES 0x43
#define FT9201_REQ_READ_REGISTERS             0x3a
#define FT9201_REQ_GET_SUI_VERSION            0x1a

#define FT9201_REQ_START_CAPTURE              0x34
#define FT9201_REQ_CONFIGURE_BULK_TRANSFER    0x35
#define FT9201_REQ_WRITE_REGISTER             0x3b

#define FT9201_REG_MCU_SENSOR_STATUS          0x20
#define FT9201_REG_WIDTH                      0x14
#define FT9201_REG_HEIGHT                     0x15
#define FT9201_REG_CAPTURE_READY              0x30
#define FT9201_REG_FINGER_PRESENT             0x1d

#define FT9201_DEFAULT_BLOB "firmware/ft9201-init-blob.bin"
#define FT9201_IMAGE_WIDTH  64
#define FT9201_IMAGE_HEIGHT 80
#define FT9201_IMAGE_BYTES (FT9201_IMAGE_WIDTH * FT9201_IMAGE_HEIGHT)
#define FT9201_FRAME_BYTES (FT9201_IMAGE_BYTES + 2)

enum blob_mode {
	BLOB_DLL_10432,
	BLOB_PREFIX_10408,
	BLOB_PREFIX_10408_PAD_ZERO,
};

enum rearm_mode {
	REARM_NONE,
	REARM_CAPTURE_READY,
	REARM_INIT_REGS,
	REARM_AUTO_POWER,
	REARM_AUTO_POWER_INIT_REGS,
};

struct options {
	const char *command;
	const char *blob_path;
	const char *output_path;
	const char *output_dir;
	enum blob_mode blob_mode;
	enum rearm_mode rearm_mode;
	bool verbose;
	bool no_init;
	bool no_pgm;
	bool no_auto_power;
	bool wait_each_frame;
	int wait_timeout_ms;
	int capture_count;
	int duration_ms;
};

struct image_stats {
	unsigned char min;
	unsigned char max;
	unsigned char p05;
	unsigned char p95;
};

struct ft9201 {
	libusb_context *ctx;
	libusb_device_handle *handle;
	bool claimed;
	bool verbose;
};

static void sleep_ms(unsigned int ms)
{
	struct timespec ts;

	ts.tv_sec = ms / 1000;
	ts.tv_nsec = (long)(ms % 1000) * 1000000L;
	while (nanosleep(&ts, &ts) < 0 && errno == EINTR) {
	}
}

static long long monotonic_ms(void)
{
	struct timespec ts;

	if (clock_gettime(CLOCK_MONOTONIC, &ts) < 0)
		return 0;

	return (long long)ts.tv_sec * 1000LL + ts.tv_nsec / 1000000LL;
}

static void dump_bytes(const char *prefix, const unsigned char *buf, size_t len)
{
	size_t shown = len < 32 ? len : 32;

	fprintf(stderr, "%s", prefix);
	for (size_t i = 0; i < shown; i++)
		fprintf(stderr, " %02x", buf[i]);
	if (shown < len)
		fprintf(stderr, " ...");
	fprintf(stderr, "\n");
}

static int usb_control(struct ft9201 *dev, uint8_t bm_request_type,
		       uint8_t request, uint16_t value, uint16_t index,
		       unsigned char *data, uint16_t length,
		       const char *label)
{
	int ret;

	if (dev->verbose) {
		fprintf(stderr,
			"ctrl %-24s bm=%02x req=%02x value=%04x index=%04x len=%u\n",
			label, bm_request_type, request, value, index, length);
	}

	ret = libusb_control_transfer(dev->handle, bm_request_type, request,
				      value, index, data, length,
				      FT9201_TIMEOUT_MS);
	if (ret < 0) {
		fprintf(stderr, "ctrl %s failed: %s\n", label, libusb_error_name(ret));
		return ret;
	}

	if ((bm_request_type & LIBUSB_ENDPOINT_DIR_MASK) == LIBUSB_ENDPOINT_IN) {
		if (ret != length) {
			fprintf(stderr, "ctrl %s short read: got %d expected %u\n",
				label, ret, length);
			return -LIBUSB_ERROR_IO;
		}
		if (dev->verbose)
			dump_bytes("  <-", data, length);
	}

	return 0;
}

static int read_vendor(struct ft9201 *dev, uint8_t request, uint16_t value,
		       uint16_t index, unsigned char *data, uint16_t length,
		       const char *label)
{
	return usb_control(dev,
			   LIBUSB_ENDPOINT_IN | LIBUSB_REQUEST_TYPE_VENDOR | LIBUSB_RECIPIENT_DEVICE,
			   request, value, index, data, length, label);
}

static int write_vendor(struct ft9201 *dev, uint8_t request, uint16_t value,
			uint16_t index, const char *label)
{
	return usb_control(dev,
			   LIBUSB_ENDPOINT_OUT | LIBUSB_REQUEST_TYPE_VENDOR | LIBUSB_RECIPIENT_DEVICE,
			   request, value, index, NULL, 0, label);
}

static int read_reg(struct ft9201 *dev, uint16_t reg, unsigned char out[4])
{
	char label[32];

	snprintf(label, sizeof(label), "read_reg_%02x", reg & 0xff);
	return read_vendor(dev, FT9201_REQ_READ_REGISTERS, 0, reg, out, 4, label);
}

static int write_reg(struct ft9201 *dev, uint16_t reg, uint16_t value)
{
	char label[32];

	snprintf(label, sizeof(label), "write_reg_%02x", reg & 0xff);
	return write_vendor(dev, FT9201_REQ_WRITE_REGISTER, value, reg, label);
}

static int read_status_reg(struct ft9201 *dev, const char *why, unsigned char out[4])
{
	int ret = read_reg(dev, FT9201_REG_MCU_SENSOR_STATUS, out);

	if (!ret)
		printf("%s: reg20=%02x %02x %02x %02x\n",
		       why, out[0], out[1], out[2], out[3]);
	return ret;
}

static void image_stats(const unsigned char image[FT9201_IMAGE_BYTES],
			struct image_stats *stats)
{
	unsigned int hist[256] = { 0 };
	unsigned int seen = 0;
	bool have_p05 = false;

	stats->min = 0xff;
	stats->max = 0x00;
	stats->p05 = 0x00;
	stats->p95 = 0x00;

	for (size_t i = 0; i < FT9201_IMAGE_BYTES; i++) {
		unsigned char px = image[i];

		if (px < stats->min)
			stats->min = px;
		if (px > stats->max)
			stats->max = px;
		hist[px]++;
	}

	for (unsigned int i = 0; i < 256; i++) {
		seen += hist[i];
		if (!have_p05 && seen >= FT9201_IMAGE_BYTES * 5 / 100) {
			stats->p05 = (unsigned char)i;
			have_p05 = true;
		}
		if (seen >= FT9201_IMAGE_BYTES * 95 / 100) {
			stats->p95 = (unsigned char)i;
			break;
		}
	}
}

static int write_rearm_register_header(FILE *fp)
{
	static const unsigned int regs[] = {
		0x01, 0x14, 0x15, 0x16, 0x17, 0x1d, 0x1e, 0x1f,
		0x20, 0x21, 0x22, 0x23, 0x30, 0x41,
	};

	if (fprintf(fp, "stage,elapsed_ms") < 0)
		return -1;
	for (size_t i = 0; i < sizeof(regs) / sizeof(regs[0]); i++) {
		if (fprintf(fp, ",reg%02x", regs[i]) < 0)
			return -1;
	}
	if (fprintf(fp, "\n") < 0)
		return -1;
	return 0;
}

static int write_rearm_register_row(struct ft9201 *dev, FILE *fp,
				    const char *stage, long long session_start)
{
	static const unsigned int regs[] = {
		0x01, 0x14, 0x15, 0x16, 0x17, 0x1d, 0x1e, 0x1f,
		0x20, 0x21, 0x22, 0x23, 0x30, 0x41,
	};
	unsigned char buf[4];
	long long elapsed = monotonic_ms() - session_start;

	if (fprintf(fp, "%s,%lld", stage, elapsed) < 0)
		return -1;

	for (size_t i = 0; i < sizeof(regs) / sizeof(regs[0]); i++) {
		int ret = read_reg(dev, regs[i], buf);

		if (ret < 0)
			return ret;
		if (fprintf(fp, ",%02x%02x%02x%02x", buf[0], buf[1], buf[2], buf[3]) < 0)
			return -1;
	}

	if (fprintf(fp, "\n") < 0)
		return -1;
	fflush(fp);
	return 0;
}

static bool status_ready(const unsigned char status[4])
{
	return status[0] == 0xa5 && status[1] == 0x5a;
}

static bool status_ready_or_armed(const unsigned char status[4])
{
	return status_ready(status) || (status[0] == 0x01 && status[1] == 0x01);
}

static int prepare_for_mcu_status_check(struct ft9201 *dev)
{
	int ret;

	ret = write_vendor(dev, 0x22, 0x0070, 0x0070, "prepare_mcu_1");
	if (ret < 0)
		return ret;
	sleep_ms(20);
	ret = write_vendor(dev, 0x22, 0x0070, 0x0070, "prepare_mcu_2");
	if (ret < 0)
		return ret;
	sleep_ms(20);

	return 0;
}

static int read_sui_version(struct ft9201 *dev, unsigned char out[4])
{
	return read_vendor(dev, FT9201_REQ_GET_SUI_VERSION, 0, 0, out, 4, "get_sui_version");
}

static int bulk_write_all(struct ft9201 *dev, const unsigned char *data, size_t len,
			  size_t chunk_size)
{
	size_t offset = 0;

	while (offset < len) {
		int transferred = 0;
		int ret;
		size_t chunk = len - offset;

		if (chunk > chunk_size)
			chunk = chunk_size;

		if (dev->verbose) {
			fprintf(stderr, "bulk out offset=%zu len=%zu\n", offset, chunk);
			dump_bytes("  ->", data + offset, chunk);
		}

		ret = libusb_bulk_transfer(dev->handle, FT9201_EP_BULK_OUT,
					   (unsigned char *)data + offset,
					   (int)chunk, &transferred,
					   FT9201_TIMEOUT_MS);
		if (ret < 0) {
			fprintf(stderr, "bulk out failed at offset %zu: %s\n",
				offset, libusb_error_name(ret));
			return ret;
		}
		if (transferred != (int)chunk) {
			fprintf(stderr, "bulk out short write at offset %zu: got %d expected %zu\n",
				offset, transferred, chunk);
			return -LIBUSB_ERROR_IO;
		}
		offset += chunk;
	}

	return 0;
}

static int bulk_read_exact(struct ft9201 *dev, unsigned char *data, size_t len)
{
	size_t offset = 0;

	while (offset < len) {
		int transferred = 0;
		int ret;
		size_t want = len - offset;

		if (want > 8192)
			want = 8192;

		ret = libusb_bulk_transfer(dev->handle, FT9201_EP_BULK_IN,
					   data + offset, (int)want,
					   &transferred, FT9201_TIMEOUT_MS);
		if (ret < 0) {
			fprintf(stderr, "bulk in failed at offset %zu: %s\n",
				offset, libusb_error_name(ret));
			return ret;
		}
		if (transferred == 0) {
			fprintf(stderr, "bulk in returned zero bytes at offset %zu\n", offset);
			return -LIBUSB_ERROR_IO;
		}
		if (dev->verbose) {
			fprintf(stderr, "bulk in offset=%zu got=%d\n", offset, transferred);
			dump_bytes("  <-", data + offset, (size_t)transferred);
		}
		offset += (size_t)transferred;
	}

	return 0;
}

static const char *blob_mode_name(enum blob_mode mode)
{
	switch (mode) {
	case BLOB_DLL_10432:
		return "dll-10432";
	case BLOB_PREFIX_10408:
		return "prefix-10408";
	case BLOB_PREFIX_10408_PAD_ZERO:
		return "prefix-10408-pad-zero";
	}
	return "unknown";
}

static const char *rearm_mode_name(enum rearm_mode mode)
{
	switch (mode) {
	case REARM_NONE:
		return "none";
	case REARM_CAPTURE_READY:
		return "capture-ready";
	case REARM_INIT_REGS:
		return "init-regs";
	case REARM_AUTO_POWER:
		return "auto-power";
	case REARM_AUTO_POWER_INIT_REGS:
		return "auto-power-init-regs";
	}
	return "unknown";
}

static int apply_rearm_mode(struct ft9201 *dev, enum rearm_mode mode)
{
	int ret;

	switch (mode) {
	case REARM_NONE:
		return 0;
	case REARM_CAPTURE_READY:
		return write_reg(dev, FT9201_REG_CAPTURE_READY, 0x00bb);
	case REARM_INIT_REGS:
		ret = write_reg(dev, 0x22, 0x0000);
		if (ret < 0)
			return ret;
		ret = write_reg(dev, 0x23, 0x000e);
		if (ret < 0)
			return ret;
		ret = write_reg(dev, 0x01, 0x0001);
		if (ret < 0)
			return ret;
		ret = write_reg(dev, 0x41, 0x000f);
		if (ret < 0)
			return ret;
		return write_reg(dev, FT9201_REG_CAPTURE_READY, 0x00bb);
	case REARM_AUTO_POWER:
		ret = write_reg(dev, 0x1f, 0x0001);
		if (ret < 0)
			return ret;
		ret = write_reg(dev, 0x1e, 0x0001);
		if (ret < 0)
			return ret;
		sleep_ms(20);
		return 0;
	case REARM_AUTO_POWER_INIT_REGS:
		ret = apply_rearm_mode(dev, REARM_AUTO_POWER);
		if (ret < 0)
			return ret;
		return apply_rearm_mode(dev, REARM_INIT_REGS);
	}

	return -1;
}

static int load_blob(const char *path, enum blob_mode mode,
		     unsigned char **out, size_t *out_len)
{
	FILE *fp;
	long size;
	unsigned char *buf;
	size_t len;

	fp = fopen(path, "rb");
	if (!fp) {
		fprintf(stderr, "failed to open blob %s: %s\n", path, strerror(errno));
		return -1;
	}
	if (fseek(fp, 0, SEEK_END) != 0) {
		fprintf(stderr, "failed to seek blob %s\n", path);
		fclose(fp);
		return -1;
	}
	size = ftell(fp);
	if (size < 0) {
		fprintf(stderr, "failed to get blob size %s\n", path);
		fclose(fp);
		return -1;
	}
	rewind(fp);

	if (size < 10408) {
		fprintf(stderr, "blob is too small: %ld bytes\n", size);
		fclose(fp);
		return -1;
	}

	switch (mode) {
	case BLOB_PREFIX_10408:
		len = 10408;
		break;
	case BLOB_PREFIX_10408_PAD_ZERO:
		len = 10432;
		break;
	case BLOB_DLL_10432:
	default:
		len = (size_t)size;
		break;
	}

	buf = malloc(len);
	if (!buf) {
		fclose(fp);
		return -1;
	}
	memset(buf, 0, len);
	if (fread(buf, 1, mode == BLOB_PREFIX_10408_PAD_ZERO ? 10408 : len, fp) !=
	    (mode == BLOB_PREFIX_10408_PAD_ZERO ? 10408 : len)) {
		fprintf(stderr, "failed to read blob %s\n", path);
		free(buf);
		fclose(fp);
		return -1;
	}
	fclose(fp);

	*out = buf;
	*out_len = len;
	return 0;
}

static int init_device(struct ft9201 *dev, const struct options *opt)
{
	static const unsigned char upload_prefix[4] = { 0x11, 0xee, 0x02, 0x00 };
	unsigned char buf[4];
	unsigned char *blob = NULL;
	size_t blob_len = 0;
	int ret;

	printf("initializing FT9201 using blob %s\n", opt->blob_path);

	ret = read_status_reg(dev, "initial", buf);
	if (ret < 0)
		return ret;

	ret = prepare_for_mcu_status_check(dev);
	if (ret < 0)
		return ret;

	ret = read_status_reg(dev, "after_prepare", buf);
	if (ret < 0)
		return ret;

	ret = read_reg(dev, 0x16, buf);
	if (ret < 0)
		return ret;
	ret = read_reg(dev, 0x17, buf);
	if (ret < 0)
		return ret;

	for (int i = 0; i < 5; i++) {
		ret = write_vendor(dev, 0x64, 0x9001, 0x0000, "unknown_64_9001");
		if (ret < 0)
			return ret;
		ret = read_vendor(dev, 0x60, 0x0000, 0x0000, buf, 4, "unknown_60");
		if (ret < 0)
			return ret;
	}

	ret = write_vendor(dev, 0x64, 0x0603, 0x00f9, "unknown_64_0603");
	if (ret < 0)
		return ret;
	ret = write_vendor(dev, FT9201_REQ_START_CAPTURE, 0x0002, 0x0000, "start_capture_2");
	if (ret < 0)
		return ret;
	ret = write_vendor(dev, FT9201_REQ_CONFIGURE_BULK_TRANSFER, 0x0004, 0x85c0,
			   "config_bulk_4_85c0");
	if (ret < 0)
		return ret;
	ret = bulk_write_all(dev, upload_prefix, sizeof(upload_prefix), sizeof(upload_prefix));
	if (ret < 0)
		return ret;

	ret = write_vendor(dev, 0x03, 0x0001, 0x00a4, "unknown_03");
	if (ret < 0)
		return ret;
	ret = read_vendor(dev, 0x30, 0x0000, 0x85c0, buf, 4, "unknown_30");
	if (ret < 0)
		return ret;
	ret = write_vendor(dev, 0x57, 0x0000, 0x0000, "unknown_57");
	if (ret < 0)
		return ret;
	ret = read_vendor(dev, 0x65, 0x0000, 0x00c8, buf, 4, "unknown_65_c8");
	if (ret < 0)
		return ret;
	ret = write_vendor(dev, 0x66, 0x00df, 0x00c8, "unknown_66_df");
	if (ret < 0)
		return ret;
	ret = write_vendor(dev, 0x66, 0x001d, 0x00f1, "unknown_66_1d");
	if (ret < 0)
		return ret;
	ret = read_vendor(dev, 0x65, 0x0000, 0x00f4, buf, 4, "unknown_65_f4");
	if (ret < 0)
		return ret;
	ret = write_vendor(dev, 0x66, 0x0001, 0x00f4, "unknown_66_1");
	if (ret < 0)
		return ret;
	ret = read_vendor(dev, 0x65, 0x0000, 0x00f3, buf, 4, "unknown_65_f3");
	if (ret < 0)
		return ret;

	ret = read_sui_version(dev, buf);
	if (ret < 0)
		return ret;
	printf("sui_version_raw=%02x %02x %02x %02x\n", buf[0], buf[1], buf[2], buf[3]);

	ret = prepare_for_mcu_status_check(dev);
	if (ret < 0)
		return ret;
	ret = read_status_reg(dev, "before_blob", buf);
	if (ret < 0)
		return ret;

	for (int i = 0; i < 3; i++) {
		ret = write_vendor(dev, 0x57, 0x0000, 0x0000, "unknown_57_loop");
		if (ret < 0)
			return ret;
		ret = write_vendor(dev, 0x69, 0x0055, 0x00c2, "unknown_69");
		if (ret < 0)
			return ret;
		ret = read_vendor(dev, 0x68, 0x0000, 0x00c2, buf, 4, "unknown_68");
		if (ret < 0)
			return ret;
	}

	ret = write_vendor(dev, FT9201_REQ_START_CAPTURE, 0x00ff, 0x0000, "pre_blob_34_ff");
	if (ret < 0)
		return ret;
	sleep_ms(20);
	ret = write_vendor(dev, FT9201_REQ_START_CAPTURE, 0x0002, 0x0000, "pre_blob_34_2");
	if (ret < 0)
		return ret;
	ret = write_vendor(dev, FT9201_REQ_CONFIGURE_BULK_TRANSFER, 0x0040, 0x0000,
			   "pre_blob_35_40");
	if (ret < 0)
		return ret;

	ret = load_blob(opt->blob_path, opt->blob_mode, &blob, &blob_len);
	if (ret < 0)
		return ret;
	printf("uploading blob bytes=%zu mode=%s\n", blob_len,
	       blob_mode_name(opt->blob_mode));
	ret = bulk_write_all(dev, blob, blob_len, 64);
	free(blob);
	if (ret < 0)
		return ret;

	sleep_ms(4);
	ret = write_vendor(dev, 0x40, 0x0000, 0x0000, "unknown_40_1");
	if (ret < 0)
		return ret;
	sleep_ms(32);
	ret = write_vendor(dev, 0x40, 0x0000, 0x0000, "unknown_40_2");
	if (ret < 0)
		return ret;
	sleep_ms(176);
	ret = prepare_for_mcu_status_check(dev);
	if (ret < 0)
		return ret;
	ret = read_status_reg(dev, "after_blob", buf);
	if (ret < 0)
		return ret;
	if (!status_ready(buf)) {
		fprintf(stderr, "device did not report ready state after upload\n");
		return -1;
	}

	ret = read_reg(dev, FT9201_REG_WIDTH, buf);
	if (ret < 0)
		return ret;
	printf("width_reg=%02x %02x %02x %02x width=%u\n", buf[0], buf[1], buf[2], buf[3], buf[0]);
	ret = read_reg(dev, FT9201_REG_HEIGHT, buf);
	if (ret < 0)
		return ret;
	printf("height_reg=%02x %02x %02x %02x height=%u\n", buf[0], buf[1], buf[2], buf[3], buf[0]);

	ret = write_reg(dev, 0x22, 0x0000);
	if (ret < 0)
		return ret;
	ret = write_reg(dev, 0x23, 0x000e);
	if (ret < 0)
		return ret;
	ret = write_reg(dev, 0x01, 0x0001);
	if (ret < 0)
		return ret;
	ret = write_reg(dev, 0x41, 0x000f);
	if (ret < 0)
		return ret;
	ret = write_reg(dev, FT9201_REG_CAPTURE_READY, 0x00bb);
	if (ret < 0)
		return ret;
	ret = read_reg(dev, FT9201_REG_CAPTURE_READY, buf);
	if (ret < 0)
		return ret;
	printf("capture_ready_reg=%02x %02x %02x %02x\n", buf[0], buf[1], buf[2], buf[3]);

	ret = read_status_reg(dev, "before_auto_power", buf);
	if (ret < 0)
		return ret;
	ret = write_reg(dev, 0x1f, 0x0001);
	if (ret < 0)
		return ret;
	ret = write_reg(dev, 0x1e, 0x0001);
	if (ret < 0)
		return ret;
	sleep_ms(20);
	ret = read_status_reg(dev, "after_auto_power", buf);
	if (ret < 0)
		return ret;
	ret = read_reg(dev, FT9201_REG_FINGER_PRESENT, buf);
	if (ret < 0)
		return ret;
	printf("finger_reg=%02x %02x %02x %02x\n", buf[0], buf[1], buf[2], buf[3]);
	ret = read_status_reg(dev, "final", buf);
	if (ret < 0)
		return ret;

	printf("initialization complete\n");
	return 0;
}

static int print_status(struct ft9201 *dev)
{
	unsigned char buf[4];
	int ret;

	ret = read_status_reg(dev, "status", buf);
	if (ret < 0)
		return ret;

	ret = read_sui_version(dev, buf);
	if (!ret)
		printf("sui_version_raw=%02x %02x %02x %02x\n", buf[0], buf[1], buf[2], buf[3]);

	ret = read_reg(dev, FT9201_REG_WIDTH, buf);
	if (!ret)
		printf("width_reg=%02x %02x %02x %02x width=%u\n", buf[0], buf[1], buf[2], buf[3], buf[0]);

	ret = read_reg(dev, FT9201_REG_HEIGHT, buf);
	if (!ret)
		printf("height_reg=%02x %02x %02x %02x height=%u\n", buf[0], buf[1], buf[2], buf[3], buf[0]);

	return 0;
}

static int wait_for_finger_event(struct ft9201 *dev, int timeout_ms)
{
	unsigned char status[4];
	int elapsed = 0;
	int ret;

	ret = read_status_reg(dev, "wait_start_status", status);
	if (ret < 0)
		return ret;
	if (!status_ready_or_armed(status)) {
		fprintf(stderr,
			"warning: reg20 is neither a5 5a nor 01 01; polling 0x43 anyway\n");
	}

	while (timeout_ms < 0 || elapsed <= timeout_ms) {
		unsigned char state = 0;
		ret = read_vendor(dev, FT9201_REQ_GET_SENSOR_INT_PORT_STATES,
				  0, 0, &state, 1, "finger_event");
		if (ret < 0)
			return ret;
		printf("finger_event=%02x elapsed_ms=%d\n", state, elapsed);
		if (state == 1)
			return 0;
		sleep_ms(FT9201_POLL_INTERVAL_MS);
		elapsed += FT9201_POLL_INTERVAL_MS;
	}

	fprintf(stderr, "timeout waiting for finger event\n");
	return -2;
}

static int wait_for_finger_idle(struct ft9201 *dev, int timeout_ms)
{
	int elapsed = 0;
	int ret;

	while (timeout_ms < 0 || elapsed <= timeout_ms) {
		unsigned char state = 0;

		ret = read_vendor(dev, FT9201_REQ_GET_SENSOR_INT_PORT_STATES,
				  0, 0, &state, 1, "finger_idle");
		if (ret < 0)
			return ret;
		if (state == 0) {
			printf("finger_idle elapsed_ms=%d\n", elapsed);
			return 0;
		}
		sleep_ms(FT9201_POLL_INTERVAL_MS);
		elapsed += FT9201_POLL_INTERVAL_MS;
	}

	fprintf(stderr, "warning: finger event did not return idle within %d ms\n", timeout_ms);
	return 0;
}

static int return_auto_power(struct ft9201 *dev)
{
	unsigned char buf[4];
	int ret;

	ret = read_status_reg(dev, "post_capture_status_1", buf);
	if (ret < 0)
		return ret;
	ret = write_reg(dev, 0x1f, 0x0001);
	if (ret < 0)
		return ret;
	ret = write_reg(dev, 0x1e, 0x0001);
	if (ret < 0)
		return ret;
	sleep_ms(20);
	ret = read_status_reg(dev, "post_capture_status_2", buf);
	if (ret < 0)
		return ret;
	ret = read_reg(dev, FT9201_REG_FINGER_PRESENT, buf);
	if (ret < 0)
		return ret;
	ret = read_status_reg(dev, "post_capture_status_3", buf);
	if (ret < 0)
		return ret;

	return 0;
}

static int capture_frame_with_options(struct ft9201 *dev,
				      unsigned char image[FT9201_IMAGE_BYTES],
				      bool run_auto_power)
{
	unsigned char buf[4];
	unsigned char frame[FT9201_FRAME_BYTES];
	int ret;

	ret = read_reg(dev, FT9201_REG_CAPTURE_READY, buf);
	if (ret < 0)
		return ret;
	printf("capture_ready_reg=%02x %02x %02x %02x\n", buf[0], buf[1], buf[2], buf[3]);
	if (buf[0] != 0xbb)
		fprintf(stderr, "warning: capture ready register is not 0xbb\n");

	ret = read_reg(dev, FT9201_REG_FINGER_PRESENT, buf);
	if (ret < 0)
		return ret;
	printf("finger_reg=%02x %02x %02x %02x\n", buf[0], buf[1], buf[2], buf[3]);

	ret = write_vendor(dev, FT9201_REQ_START_CAPTURE, 0x00ff, 0x0000, "capture_34_ff");
	if (ret < 0)
		return ret;
	sleep_ms(27);
	ret = write_vendor(dev, FT9201_REQ_START_CAPTURE, 0x0003, 0x0000, "capture_34_3");
	if (ret < 0)
		return ret;
	ret = write_vendor(dev, FT9201_REQ_CONFIGURE_BULK_TRANSFER, FT9201_FRAME_BYTES, 0x3400,
			   "capture_35_frame");
	if (ret < 0)
		return ret;

	ret = bulk_read_exact(dev, frame, sizeof(frame));
	if (ret < 0)
		return ret;

	printf("frame_header=%02x %02x frame_bytes=%zu\n", frame[0], frame[1], sizeof(frame));
	if (frame[0] != 0xc5 || frame[1] != 0xc5)
		fprintf(stderr, "warning: unexpected frame header, saving bytes after first two anyway\n");

	memcpy(image, frame + 2, FT9201_IMAGE_BYTES);

	if (run_auto_power) {
		ret = return_auto_power(dev);
		if (ret < 0)
			return ret;
	}

	return 0;
}

static int capture_frame(struct ft9201 *dev, unsigned char image[FT9201_IMAGE_BYTES])
{
	return capture_frame_with_options(dev, image, true);
}

static void fix_output_owner(const char *path)
{
	const char *uid_env = getenv("SUDO_UID");
	const char *gid_env = getenv("SUDO_GID");
	char *end = NULL;
	unsigned long uid;
	unsigned long gid;

	if (!uid_env || !gid_env)
		return;

	errno = 0;
	uid = strtoul(uid_env, &end, 10);
	if (errno || !end || *end != '\0')
		return;

	errno = 0;
	gid = strtoul(gid_env, &end, 10);
	if (errno || !end || *end != '\0')
		return;

	if (chown(path, (uid_t)uid, (gid_t)gid) < 0)
		fprintf(stderr, "warning: failed to chown %s: %s\n", path, strerror(errno));
}

static int write_raw_image(const char *output_path,
			   const unsigned char image[FT9201_IMAGE_BYTES])
{
	FILE *fp;

	fp = fopen(output_path, "wb");
	if (!fp) {
		fprintf(stderr, "failed to open output %s: %s\n", output_path, strerror(errno));
		return -1;
	}
	if (fwrite(image, 1, FT9201_IMAGE_BYTES, fp) != FT9201_IMAGE_BYTES) {
		fprintf(stderr, "failed to write output %s\n", output_path);
		fclose(fp);
		return -1;
	}
	fclose(fp);
	fix_output_owner(output_path);

	printf("saved %u-byte 64x80 grayscale image to %s\n",
	       FT9201_IMAGE_BYTES, output_path);

	return 0;
}

static int write_pgm_image(const char *output_path,
			   const unsigned char image[FT9201_IMAGE_BYTES])
{
	FILE *fp;

	fp = fopen(output_path, "wb");
	if (!fp) {
		fprintf(stderr, "failed to open preview %s: %s\n", output_path, strerror(errno));
		return -1;
	}
	if (fprintf(fp, "P5\n%d %d\n255\n", FT9201_IMAGE_WIDTH, FT9201_IMAGE_HEIGHT) < 0 ||
	    fwrite(image, 1, FT9201_IMAGE_BYTES, fp) != FT9201_IMAGE_BYTES) {
		fprintf(stderr, "failed to write preview %s\n", output_path);
		fclose(fp);
		return -1;
	}
	fclose(fp);
	fix_output_owner(output_path);

	printf("saved 64x80 PGM preview to %s\n", output_path);
	return 0;
}

static int capture_image(struct ft9201 *dev, const char *output_path)
{
	unsigned char image[FT9201_IMAGE_BYTES];
	int ret;

	ret = capture_frame(dev, image);
	if (ret < 0)
		return ret;

	ret = write_raw_image(output_path, image);
	if (ret < 0)
		return ret;

	return 0;
}

static int mkdir_if_needed(const char *path)
{
	if (mkdir(path, 0700) == 0) {
		fix_output_owner(path);
		return 0;
	}
	if (errno == EEXIST) {
		fix_output_owner(path);
		return 0;
	}
	fprintf(stderr, "failed to create directory %s: %s\n", path, strerror(errno));
	return -1;
}

static int make_session_dir(const char *base_dir, char *out, size_t out_len)
{
	time_t now = time(NULL);
	struct tm tm_now;
	int written;

	if (!localtime_r(&now, &tm_now)) {
		fprintf(stderr, "failed to get local time\n");
		return -1;
	}

	if (mkdir_if_needed(base_dir) < 0)
		return -1;

	written = snprintf(out, out_len,
			   "%s/%04d%02d%02d-%02d%02d%02d",
			   base_dir,
			   tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
			   tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec);
	if (written < 0 || (size_t)written >= out_len) {
		fprintf(stderr, "capture directory path is too long\n");
		return -1;
	}

	return mkdir_if_needed(out);
}

static int capture_many(struct ft9201 *dev, const struct options *opt)
{
	char session_dir[512];
	int ret;

	if (opt->capture_count <= 0) {
		fprintf(stderr, "capture count must be positive\n");
		return -1;
	}

	ret = make_session_dir(opt->output_dir, session_dir, sizeof(session_dir));
	if (ret < 0)
		return ret;

	printf("saving %d sample(s) under %s\n", opt->capture_count, session_dir);

	for (int i = 1; i <= opt->capture_count; i++) {
		unsigned char image[FT9201_IMAGE_BYTES];
		char raw_path[768];
		char pgm_path[768];
		int written;

		printf("sample %d/%d: waiting for finger placement\n", i, opt->capture_count);
		ret = wait_for_finger_event(dev, opt->wait_timeout_ms);
		if (ret < 0)
			return ret;

		ret = capture_frame(dev, image);
		if (ret < 0)
			return ret;

		written = snprintf(raw_path, sizeof(raw_path), "%s/sample-%03d.raw", session_dir, i);
		if (written < 0 || (size_t)written >= sizeof(raw_path)) {
			fprintf(stderr, "raw output path is too long\n");
			return -1;
		}
		ret = write_raw_image(raw_path, image);
		if (ret < 0)
			return ret;

		if (!opt->no_pgm) {
			written = snprintf(pgm_path, sizeof(pgm_path), "%s/sample-%03d.pgm",
					   session_dir, i);
			if (written < 0 || (size_t)written >= sizeof(pgm_path)) {
				fprintf(stderr, "preview output path is too long\n");
				return -1;
			}
			ret = write_pgm_image(pgm_path, image);
			if (ret < 0)
				return ret;
		}

		if (i < opt->capture_count) {
			printf("sample %d/%d complete; lift finger for next placement\n",
			       i, opt->capture_count);
			ret = wait_for_finger_idle(dev, 5000);
			if (ret < 0)
				return ret;
		}
	}

	printf("capture-many complete: %s\n", session_dir);
	return 0;
}

static int write_slide_manifest_header(FILE *fp)
{
	if (fprintf(fp,
		    "frame,elapsed_start_ms,elapsed_end_ms,capture_ms,auto_power,raw,pgm\n") < 0)
		return -1;
	return 0;
}

static int capture_slide(struct ft9201 *dev, const struct options *opt)
{
	char session_dir[512];
	char manifest_path[768];
	FILE *manifest;
	long long session_start;
	int ret;
	int written;
	int frames = 0;

	if (opt->capture_count <= 0) {
		fprintf(stderr, "capture count must be positive\n");
		return -1;
	}
	if (opt->duration_ms <= 0) {
		fprintf(stderr, "duration must be positive\n");
		return -1;
	}

	ret = make_session_dir(opt->output_dir, session_dir, sizeof(session_dir));
	if (ret < 0)
		return ret;

	written = snprintf(manifest_path, sizeof(manifest_path), "%s/slide-manifest.csv", session_dir);
	if (written < 0 || (size_t)written >= sizeof(manifest_path)) {
		fprintf(stderr, "manifest output path is too long\n");
		return -1;
	}

	manifest = fopen(manifest_path, "w");
	if (!manifest) {
		fprintf(stderr, "failed to open manifest %s: %s\n", manifest_path, strerror(errno));
		return -1;
	}
	fix_output_owner(manifest_path);
	if (write_slide_manifest_header(manifest) < 0) {
		fprintf(stderr, "failed to write manifest header\n");
		fclose(manifest);
		return -1;
	}

	printf("saving sliding capture under %s\n", session_dir);
	printf("place finger, then slide slowly across the sensor until capture stops\n");

	if (!opt->wait_each_frame) {
		ret = wait_for_finger_event(dev, opt->wait_timeout_ms);
		if (ret < 0) {
			fclose(manifest);
			return ret;
		}
	}

	session_start = monotonic_ms();

	for (int i = 1; i <= opt->capture_count; i++) {
		unsigned char image[FT9201_IMAGE_BYTES];
		char raw_path[768];
		char pgm_path[768];
		const char *pgm_manifest = "";
		long long frame_start;
		long long frame_end;
		long long elapsed_start;
		long long elapsed_end;

		elapsed_start = monotonic_ms() - session_start;
		if (elapsed_start > opt->duration_ms)
			break;

		if (opt->wait_each_frame) {
			printf("slide frame %d/%d: waiting for fresh finger event\n",
			       i, opt->capture_count);
			ret = wait_for_finger_event(dev, opt->wait_timeout_ms);
			if (ret < 0) {
				fprintf(stderr, "sliding capture stopped after %d frame(s)\n", frames);
				fclose(manifest);
				return ret;
			}
			elapsed_start = monotonic_ms() - session_start;
			if (elapsed_start > opt->duration_ms)
				break;
		}

		printf("slide frame %d/%d elapsed_ms=%lld\n",
		       i, opt->capture_count, elapsed_start);

		frame_start = monotonic_ms();
		ret = capture_frame_with_options(dev, image, !opt->no_auto_power);
		frame_end = monotonic_ms();
		if (ret < 0) {
			fprintf(stderr, "sliding capture stopped after %d frame(s)\n", frames);
			fclose(manifest);
			return ret;
		}

		written = snprintf(raw_path, sizeof(raw_path), "%s/slide-%03d.raw", session_dir, i);
		if (written < 0 || (size_t)written >= sizeof(raw_path)) {
			fprintf(stderr, "raw output path is too long\n");
			fclose(manifest);
			return -1;
		}
		ret = write_raw_image(raw_path, image);
		if (ret < 0) {
			fclose(manifest);
			return ret;
		}

		if (!opt->no_pgm) {
			written = snprintf(pgm_path, sizeof(pgm_path), "%s/slide-%03d.pgm",
					   session_dir, i);
			if (written < 0 || (size_t)written >= sizeof(pgm_path)) {
				fprintf(stderr, "preview output path is too long\n");
				fclose(manifest);
				return -1;
			}
			ret = write_pgm_image(pgm_path, image);
			if (ret < 0) {
				fclose(manifest);
				return ret;
			}
			pgm_manifest = pgm_path;
		}

		elapsed_end = frame_end - session_start;
		if (fprintf(manifest, "%d,%lld,%lld,%lld,%d,%s,%s\n",
			    i, elapsed_start, elapsed_end, frame_end - frame_start,
			    opt->no_auto_power ? 0 : 1, raw_path, pgm_manifest) < 0) {
			fprintf(stderr, "failed to write manifest row\n");
			fclose(manifest);
			return -1;
		}
		fflush(manifest);
		frames++;
	}

	fclose(manifest);
	printf("slide-capture complete: %s (%d frame(s))\n", session_dir, frames);
	return 0;
}

static int rearm_probe(struct ft9201 *dev, const struct options *opt)
{
	char session_dir[512];
	char regs_path[768];
	char frames_path[768];
	FILE *regs_fp;
	FILE *frames_fp;
	long long session_start;
	int ret;
	int written;

	if (opt->capture_count <= 0) {
		fprintf(stderr, "capture count must be positive\n");
		return -1;
	}

	ret = make_session_dir(opt->output_dir, session_dir, sizeof(session_dir));
	if (ret < 0)
		return ret;

	written = snprintf(regs_path, sizeof(regs_path), "%s/rearm-registers.csv", session_dir);
	if (written < 0 || (size_t)written >= sizeof(regs_path)) {
		fprintf(stderr, "register output path is too long\n");
		return -1;
	}
	written = snprintf(frames_path, sizeof(frames_path), "%s/rearm-frames.csv", session_dir);
	if (written < 0 || (size_t)written >= sizeof(frames_path)) {
		fprintf(stderr, "frame output path is too long\n");
		return -1;
	}

	regs_fp = fopen(regs_path, "w");
	if (!regs_fp) {
		fprintf(stderr, "failed to open %s: %s\n", regs_path, strerror(errno));
		return -1;
	}
	fix_output_owner(regs_path);
	frames_fp = fopen(frames_path, "w");
	if (!frames_fp) {
		fprintf(stderr, "failed to open %s: %s\n", frames_path, strerror(errno));
		fclose(regs_fp);
		return -1;
	}
	fix_output_owner(frames_path);

	if (write_rearm_register_header(regs_fp) < 0 ||
	    fprintf(frames_fp, "frame,elapsed_ms,capture_ms,rearm_mode,min,max,p05,p95,spread95,raw,pgm\n") < 0) {
		fprintf(stderr, "failed to write probe headers\n");
		fclose(regs_fp);
		fclose(frames_fp);
		return -1;
	}
	fflush(frames_fp);

	printf("saving re-arm probe under %s\n", session_dir);
	printf("re-arm mode: %s\n", rearm_mode_name(opt->rearm_mode));
	printf("place finger once and keep it on the sensor until the probe stops\n");

	ret = wait_for_finger_event(dev, opt->wait_timeout_ms);
	if (ret < 0) {
		fclose(regs_fp);
		fclose(frames_fp);
		return ret;
	}

	session_start = monotonic_ms();
	ret = write_rearm_register_row(dev, regs_fp, "after_event", session_start);
	if (ret < 0)
		goto out;

	for (int i = 1; i <= opt->capture_count; i++) {
		unsigned char image[FT9201_IMAGE_BYTES];
		struct image_stats stats;
		char raw_path[768];
		char pgm_path[768];
		const char *pgm_manifest = "";
		char stage[64];
		long long frame_start;
		long long frame_end;

		snprintf(stage, sizeof(stage), "before_capture_%03d", i);
		ret = write_rearm_register_row(dev, regs_fp, stage, session_start);
		if (ret < 0)
			goto out;

		printf("re-arm probe frame %d/%d\n", i, opt->capture_count);
		frame_start = monotonic_ms();
		ret = capture_frame_with_options(dev, image, false);
		frame_end = monotonic_ms();
		if (ret < 0)
			goto out;

		image_stats(image, &stats);

		snprintf(stage, sizeof(stage), "after_capture_%03d", i);
		ret = write_rearm_register_row(dev, regs_fp, stage, session_start);
		if (ret < 0)
			goto out;

		written = snprintf(raw_path, sizeof(raw_path), "%s/rearm-%03d.raw", session_dir, i);
		if (written < 0 || (size_t)written >= sizeof(raw_path)) {
			fprintf(stderr, "raw output path is too long\n");
			ret = -1;
			goto out;
		}
		ret = write_raw_image(raw_path, image);
		if (ret < 0)
			goto out;

		if (!opt->no_pgm) {
			written = snprintf(pgm_path, sizeof(pgm_path), "%s/rearm-%03d.pgm",
					   session_dir, i);
			if (written < 0 || (size_t)written >= sizeof(pgm_path)) {
				fprintf(stderr, "preview output path is too long\n");
				ret = -1;
				goto out;
			}
			ret = write_pgm_image(pgm_path, image);
			if (ret < 0)
				goto out;
			pgm_manifest = pgm_path;
		}

		if (fprintf(frames_fp, "%d,%lld,%lld,%s,%u,%u,%u,%u,%u,%s,%s\n",
			    i, frame_start - session_start, frame_end - frame_start,
			    rearm_mode_name(opt->rearm_mode),
			    stats.min, stats.max, stats.p05, stats.p95,
			    (unsigned int)(stats.p95 - stats.p05), raw_path, pgm_manifest) < 0) {
			fprintf(stderr, "failed to write frame row\n");
			ret = -1;
			goto out;
		}
		fflush(frames_fp);

		if (i < opt->capture_count) {
			ret = apply_rearm_mode(dev, opt->rearm_mode);
			if (ret < 0)
				goto out;
			snprintf(stage, sizeof(stage), "after_rearm_%03d", i);
			ret = write_rearm_register_row(dev, regs_fp, stage, session_start);
			if (ret < 0)
				goto out;
		}

		sleep_ms(100);
	}

	ret = write_rearm_register_row(dev, regs_fp, "before_final_auto_power", session_start);
	if (ret < 0)
		goto out;
	ret = return_auto_power(dev);
	if (ret < 0)
		goto out;
	ret = write_rearm_register_row(dev, regs_fp, "after_final_auto_power", session_start);
	if (ret < 0)
		goto out;

	printf("re-arm probe complete: %s\n", session_dir);

out:
	fclose(regs_fp);
	fclose(frames_fp);
	return ret;
}

static int open_device(struct ft9201 *dev, bool verbose)
{
	int ret;

	memset(dev, 0, sizeof(*dev));
	dev->verbose = verbose;

	ret = libusb_init(&dev->ctx);
	if (ret < 0) {
		fprintf(stderr, "libusb_init failed: %s\n", libusb_error_name(ret));
		return ret;
	}

	dev->handle = libusb_open_device_with_vid_pid(dev->ctx, FT9201_VENDOR_ID, FT9201_PRODUCT_ID);
	if (!dev->handle) {
		fprintf(stderr, "could not open FT9201 device %04x:%04x\n",
			FT9201_VENDOR_ID, FT9201_PRODUCT_ID);
		libusb_exit(dev->ctx);
		memset(dev, 0, sizeof(*dev));
		return -1;
	}

	libusb_set_auto_detach_kernel_driver(dev->handle, 1);

	ret = libusb_claim_interface(dev->handle, FT9201_INTERFACE);
	if (ret < 0) {
		fprintf(stderr, "claim interface %d failed: %s\n",
			FT9201_INTERFACE, libusb_error_name(ret));
		libusb_close(dev->handle);
		libusb_exit(dev->ctx);
		memset(dev, 0, sizeof(*dev));
		return ret;
	}
	dev->claimed = true;

	return 0;
}

static void close_device(struct ft9201 *dev)
{
	if (dev->handle && dev->claimed)
		libusb_release_interface(dev->handle, FT9201_INTERFACE);
	if (dev->handle)
		libusb_close(dev->handle);
	if (dev->ctx)
		libusb_exit(dev->ctx);
}

static void usage(FILE *stream, const char *argv0)
{
	fprintf(stream,
		"Usage: %s [options] <status|init|wait|capture|capture-many|capture-slide|rearm-probe>\n"
		"\n"
		"Options:\n"
		"  --blob PATH              firmware/config blob path (default: %s)\n"
		"  --blob-mode MODE         dll-10432, prefix-10408, or prefix-10408-pad-zero\n"
		"                           (default: dll-10432)\n"
		"  --output PATH            capture output path (default: fingerprint.raw)\n"
		"  --output-dir DIR         capture output directory (default: captures)\n"
		"  --count N                multi-frame/probe frame count (default: 5)\n"
		"  --duration-ms MS         capture-slide duration limit (default: 3000)\n"
		"  --wait-timeout MS        wait timeout, -1 for forever (default: 15000)\n"
		"  --no-init                capture without running init first\n"
		"  --no-pgm                 do not write PGM previews for multi-frame captures\n"
		"  --no-auto-power          capture-slide: skip post-frame auto-power sequence\n"
		"  --wait-each-frame        capture-slide: wait for 0x43 before every frame\n"
		"  --rearm-mode MODE        rearm-probe: none, capture-ready, init-regs,\n"
		"                           auto-power, or auto-power-init-regs (default: none)\n"
		"  -v, --verbose            log USB transfers\n"
		"  -h, --help               show this help\n",
		argv0, FT9201_DEFAULT_BLOB);
}

static int parse_options(int argc, char **argv, struct options *opt)
{
	static const struct option long_opts[] = {
		{ "blob", required_argument, NULL, 'b' },
		{ "blob-mode", required_argument, NULL, 'm' },
		{ "output", required_argument, NULL, 'o' },
		{ "output-dir", required_argument, NULL, 'd' },
		{ "count", required_argument, NULL, 'c' },
		{ "duration-ms", required_argument, NULL, 'u' },
		{ "wait-timeout", required_argument, NULL, 't' },
		{ "no-init", no_argument, NULL, 'n' },
		{ "no-pgm", no_argument, NULL, 'p' },
		{ "no-auto-power", no_argument, NULL, 'a' },
		{ "wait-each-frame", no_argument, NULL, 'e' },
		{ "rearm-mode", required_argument, NULL, 'r' },
		{ "verbose", no_argument, NULL, 'v' },
		{ "help", no_argument, NULL, 'h' },
		{ NULL, 0, NULL, 0 },
	};
	int c;

	memset(opt, 0, sizeof(*opt));
	opt->blob_path = FT9201_DEFAULT_BLOB;
	opt->output_path = "fingerprint.raw";
	opt->output_dir = "captures";
	opt->blob_mode = BLOB_DLL_10432;
	opt->rearm_mode = REARM_NONE;
	opt->wait_timeout_ms = 15000;
	opt->capture_count = 5;
	opt->duration_ms = 3000;

	while ((c = getopt_long(argc, argv, "b:m:o:d:c:u:t:r:npaevh", long_opts, NULL)) != -1) {
		switch (c) {
		case 'b':
			opt->blob_path = optarg;
			break;
		case 'm':
			if (strcmp(optarg, "dll-10432") == 0) {
				opt->blob_mode = BLOB_DLL_10432;
			} else if (strcmp(optarg, "prefix-10408") == 0) {
				opt->blob_mode = BLOB_PREFIX_10408;
			} else if (strcmp(optarg, "prefix-10408-pad-zero") == 0) {
				opt->blob_mode = BLOB_PREFIX_10408_PAD_ZERO;
			} else {
				fprintf(stderr, "unknown blob mode: %s\n", optarg);
				return -1;
			}
			break;
		case 'o':
			opt->output_path = optarg;
			break;
		case 'd':
			opt->output_dir = optarg;
			break;
		case 'c':
			opt->capture_count = atoi(optarg);
			break;
		case 'u':
			opt->duration_ms = atoi(optarg);
			break;
		case 't':
			opt->wait_timeout_ms = atoi(optarg);
			break;
		case 'n':
			opt->no_init = true;
			break;
		case 'p':
			opt->no_pgm = true;
			break;
		case 'a':
			opt->no_auto_power = true;
			break;
		case 'e':
			opt->wait_each_frame = true;
			break;
		case 'r':
			if (strcmp(optarg, "none") == 0) {
				opt->rearm_mode = REARM_NONE;
			} else if (strcmp(optarg, "capture-ready") == 0) {
				opt->rearm_mode = REARM_CAPTURE_READY;
			} else if (strcmp(optarg, "init-regs") == 0) {
				opt->rearm_mode = REARM_INIT_REGS;
			} else if (strcmp(optarg, "auto-power") == 0) {
				opt->rearm_mode = REARM_AUTO_POWER;
			} else if (strcmp(optarg, "auto-power-init-regs") == 0) {
				opt->rearm_mode = REARM_AUTO_POWER_INIT_REGS;
			} else {
				fprintf(stderr, "unknown rearm mode: %s\n", optarg);
				return -1;
			}
			break;
		case 'v':
			opt->verbose = true;
			break;
		case 'h':
			usage(stdout, argv[0]);
			exit(0);
		default:
			return -1;
		}
	}

	if (optind >= argc) {
		usage(stderr, argv[0]);
		return -1;
	}
	opt->command = argv[optind];
	if (strcmp(opt->command, "status") != 0 &&
	    strcmp(opt->command, "init") != 0 &&
	    strcmp(opt->command, "wait") != 0 &&
	    strcmp(opt->command, "capture") != 0 &&
	    strcmp(opt->command, "capture-many") != 0 &&
	    strcmp(opt->command, "capture-slide") != 0 &&
	    strcmp(opt->command, "rearm-probe") != 0) {
		fprintf(stderr, "unknown command: %s\n", opt->command);
		return -1;
	}

	return 0;
}

int main(int argc, char **argv)
{
	struct options opt;
	struct ft9201 dev;
	int ret;

	ret = parse_options(argc, argv, &opt);
	if (ret < 0)
		return 2;

	ret = open_device(&dev, opt.verbose);
	if (ret < 0)
		return 1;

	if (strcmp(opt.command, "status") == 0) {
		ret = print_status(&dev);
	} else if (strcmp(opt.command, "init") == 0) {
		ret = init_device(&dev, &opt);
	} else if (strcmp(opt.command, "wait") == 0) {
		ret = wait_for_finger_event(&dev, opt.wait_timeout_ms);
	} else if (strcmp(opt.command, "capture") == 0) {
		if (!opt.no_init) {
			ret = init_device(&dev, &opt);
			if (ret < 0)
				goto out;
		}
		ret = wait_for_finger_event(&dev, opt.wait_timeout_ms);
		if (ret < 0)
			goto out;
		ret = capture_image(&dev, opt.output_path);
	} else if (strcmp(opt.command, "capture-many") == 0) {
		if (!opt.no_init) {
			ret = init_device(&dev, &opt);
			if (ret < 0)
				goto out;
		}
		ret = capture_many(&dev, &opt);
	} else if (strcmp(opt.command, "capture-slide") == 0) {
		if (!opt.no_init) {
			ret = init_device(&dev, &opt);
			if (ret < 0)
				goto out;
		}
		ret = capture_slide(&dev, &opt);
	} else if (strcmp(opt.command, "rearm-probe") == 0) {
		if (!opt.no_init) {
			ret = init_device(&dev, &opt);
			if (ret < 0)
				goto out;
		}
		ret = rearm_probe(&dev, &opt);
	}

out:
	close_device(&dev);
	return ret < 0 ? 1 : 0;
}
