/*
 * FocalTech FT9201 image driver prototype for libfprint
 *
 * This is a first pass port of the working libusb probe sequence. It is kept
 * intentionally close to the reverse-engineered USB trace so that each transfer
 * can be compared with docs/Protocol.md.
 *
 * The initialization upload blob is proprietary driver data. For local testing,
 * point FT9201_INIT_BLOB at the extracted blob:
 *
 *   FT9201_INIT_BLOB=/path/to/ft9201-init-blob.bin
 *
 * This driver should not be proposed upstream while it depends on that blob.
 */

#define FP_COMPONENT "ft9201"

#include "drivers_api.h"

#define FT9201_INTERFACE 0
#define FT9201_EP_BULK_OUT 0x02
#define FT9201_EP_BULK_IN  (0x03 | FPI_USB_ENDPOINT_IN)

#define FT9201_TIMEOUT_MS 5000
#define FT9201_POLL_INTERVAL_MS 80
#define FT9201_FINGER_TIMEOUT_POLLS 188 /* about 15 seconds */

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

#define FT9201_IMAGE_WIDTH  64
#define FT9201_IMAGE_HEIGHT 80
#define FT9201_IMAGE_BYTES  (FT9201_IMAGE_WIDTH * FT9201_IMAGE_HEIGHT)
#define FT9201_FRAME_BYTES  (FT9201_IMAGE_BYTES + 2)
#define FT9201_PPMM         (500.0 / 25.4)

#define FT9201_DEFAULT_BLOB "/usr/lib/firmware/ft9201/ft9201-init-blob.bin"

enum {
  M_WAIT_FINGER,
  M_POLL_FINGER,
  M_CAPTURE_FRAME,
  M_SUBMIT_IMAGE,
  M_WAIT_FINGER_OFF,
  M_NUM_STATES,
};

struct _FpiDeviceFt9201
{
  FpImageDevice parent;

  FpiSsm       *ssm;
  guint8       *image;
  gboolean      deactivating;
  guint         poll_count;
};

G_DECLARE_FINAL_TYPE (FpiDeviceFt9201, fpi_device_ft9201, FPI, DEVICE_FT9201,
                      FpImageDevice);
G_DEFINE_TYPE (FpiDeviceFt9201, fpi_device_ft9201, FP_TYPE_IMAGE_DEVICE)

static gboolean
ft9201_control_sync (FpDevice           *device,
                     GUsbDeviceDirection direction,
                     guint8              request,
                     guint16             value,
                     guint16             index,
                     guint8             *data,
                     gsize               length,
                     GError            **error)
{
  gsize actual_length = 0;

  if (!g_usb_device_control_transfer (fpi_device_get_usb_device (device),
                                      direction,
                                      G_USB_DEVICE_REQUEST_TYPE_VENDOR,
                                      G_USB_DEVICE_RECIPIENT_DEVICE,
                                      request,
                                      value,
                                      index,
                                      data,
                                      length,
                                      &actual_length,
                                      FT9201_TIMEOUT_MS,
                                      fpi_device_get_cancellable (device),
                                      error))
    return FALSE;

  if (direction == G_USB_DEVICE_DIRECTION_DEVICE_TO_HOST &&
      actual_length != length)
    {
      g_set_error (error,
                   G_USB_DEVICE_ERROR,
                   G_USB_DEVICE_ERROR_IO,
                   "short control transfer: got %" G_GSIZE_FORMAT
                   " expected %" G_GSIZE_FORMAT,
                   actual_length,
                   length);
      return FALSE;
    }

  return TRUE;
}

static gboolean
ft9201_read_vendor (FpDevice *device,
                    guint8    request,
                    guint16   value,
                    guint16   index,
                    guint8   *data,
                    gsize     length,
                    GError  **error)
{
  return ft9201_control_sync (device,
                              G_USB_DEVICE_DIRECTION_DEVICE_TO_HOST,
                              request,
                              value,
                              index,
                              data,
                              length,
                              error);
}

static gboolean
ft9201_write_vendor (FpDevice *device,
                     guint8    request,
                     guint16   value,
                     guint16   index,
                     GError  **error)
{
  return ft9201_control_sync (device,
                              G_USB_DEVICE_DIRECTION_HOST_TO_DEVICE,
                              request,
                              value,
                              index,
                              NULL,
                              0,
                              error);
}

static gboolean
ft9201_read_reg (FpDevice *device, guint16 reg, guint8 out[4], GError **error)
{
  return ft9201_read_vendor (device,
                             FT9201_REQ_READ_REGISTERS,
                             0,
                             reg,
                             out,
                             4,
                             error);
}

static gboolean
ft9201_write_reg (FpDevice *device, guint16 reg, guint16 value, GError **error)
{
  return ft9201_write_vendor (device,
                              FT9201_REQ_WRITE_REGISTER,
                              value,
                              reg,
                              error);
}

static gboolean
ft9201_bulk_write_all (FpDevice      *device,
                       const guint8  *data,
                       gsize          length,
                       gsize          chunk_size,
                       GError       **error)
{
  gsize offset = 0;

  while (offset < length)
    {
      g_autoptr(FpiUsbTransfer) transfer = NULL;
      gsize chunk = MIN (chunk_size, length - offset);

      transfer = fpi_usb_transfer_new (device);
      transfer->short_is_error = TRUE;
      fpi_usb_transfer_fill_bulk_full (transfer,
                                       FT9201_EP_BULK_OUT,
                                       (guint8 *) data + offset,
                                       chunk,
                                       NULL);

      if (!fpi_usb_transfer_submit_sync (transfer, FT9201_TIMEOUT_MS, error))
        return FALSE;

      offset += chunk;
    }

  return TRUE;
}

static gboolean
ft9201_bulk_read_exact (FpDevice *device,
                        guint8   *data,
                        gsize     length,
                        GError  **error)
{
  g_autoptr(FpiUsbTransfer) transfer = NULL;

  transfer = fpi_usb_transfer_new (device);
  transfer->short_is_error = TRUE;
  fpi_usb_transfer_fill_bulk_full (transfer,
                                   FT9201_EP_BULK_IN,
                                   data,
                                   length,
                                   NULL);

  return fpi_usb_transfer_submit_sync (transfer, FT9201_TIMEOUT_MS, error);
}

static gboolean
ft9201_prepare_for_mcu_status_check (FpDevice *device, GError **error)
{
  if (!ft9201_write_vendor (device, 0x22, 0x0070, 0x0070, error))
    return FALSE;
  g_usleep (20 * 1000);

  if (!ft9201_write_vendor (device, 0x22, 0x0070, 0x0070, error))
    return FALSE;
  g_usleep (20 * 1000);

  return TRUE;
}

static gboolean
ft9201_read_status (FpDevice *device, const gchar *label, guint8 status[4], GError **error)
{
  if (!ft9201_read_reg (device, FT9201_REG_MCU_SENSOR_STATUS, status, error))
    return FALSE;

  fp_dbg ("%s: reg20=%02x %02x %02x %02x",
          label, status[0], status[1], status[2], status[3]);
  return TRUE;
}

static gboolean
ft9201_status_ready (const guint8 status[4])
{
  return status[0] == 0xa5 && status[1] == 0x5a;
}

static gboolean
ft9201_load_blob (guint8 **blob, gsize *blob_len, GError **error)
{
  const gchar *path = g_getenv ("FT9201_INIT_BLOB");

  if (path == NULL || *path == '\0')
    path = FT9201_DEFAULT_BLOB;

  if (!g_file_get_contents (path, (gchar **) blob, blob_len, error))
    return FALSE;

  if (*blob_len < 10408)
    {
      g_set_error (error,
                   G_IO_ERROR,
                   G_IO_ERROR_INVALID_DATA,
                   "FT9201 upload blob is too small: %" G_GSIZE_FORMAT " bytes",
                   *blob_len);
      g_clear_pointer (blob, g_free);
      *blob_len = 0;
      return FALSE;
    }

  fp_info ("using FT9201 upload blob %s (%" G_GSIZE_FORMAT " bytes)", path, *blob_len);
  return TRUE;
}

static gboolean
ft9201_init_sensor (FpDevice *device, GError **error)
{
  static const guint8 upload_prefix[4] = { 0x11, 0xee, 0x02, 0x00 };
  g_autofree guint8 *blob = NULL;
  guint8 buf[4] = { 0 };
  gsize blob_len = 0;

  if (!ft9201_read_status (device, "initial", buf, error))
    return FALSE;

  if (!ft9201_prepare_for_mcu_status_check (device, error))
    return FALSE;

  if (!ft9201_read_status (device, "after_prepare", buf, error))
    return FALSE;

  if (!ft9201_read_reg (device, 0x16, buf, error))
    return FALSE;
  if (!ft9201_read_reg (device, 0x17, buf, error))
    return FALSE;

  for (guint i = 0; i < 5; i++)
    {
      if (!ft9201_write_vendor (device, 0x64, 0x9001, 0x0000, error))
        return FALSE;
      if (!ft9201_read_vendor (device, 0x60, 0x0000, 0x0000, buf, 4, error))
        return FALSE;
    }

  if (!ft9201_write_vendor (device, 0x64, 0x0603, 0x00f9, error))
    return FALSE;
  if (!ft9201_write_vendor (device, FT9201_REQ_START_CAPTURE, 0x0002, 0x0000, error))
    return FALSE;
  if (!ft9201_write_vendor (device, FT9201_REQ_CONFIGURE_BULK_TRANSFER, 0x0004, 0x85c0, error))
    return FALSE;
  if (!ft9201_bulk_write_all (device, upload_prefix, sizeof upload_prefix, sizeof upload_prefix, error))
    return FALSE;

  if (!ft9201_write_vendor (device, 0x03, 0x0001, 0x00a4, error))
    return FALSE;
  if (!ft9201_read_vendor (device, 0x30, 0x0000, 0x85c0, buf, 4, error))
    return FALSE;
  if (!ft9201_write_vendor (device, 0x57, 0x0000, 0x0000, error))
    return FALSE;
  if (!ft9201_read_vendor (device, 0x65, 0x0000, 0x00c8, buf, 4, error))
    return FALSE;
  if (!ft9201_write_vendor (device, 0x66, 0x00df, 0x00c8, error))
    return FALSE;
  if (!ft9201_write_vendor (device, 0x66, 0x001d, 0x00f1, error))
    return FALSE;
  if (!ft9201_read_vendor (device, 0x65, 0x0000, 0x00f4, buf, 4, error))
    return FALSE;
  if (!ft9201_write_vendor (device, 0x66, 0x0001, 0x00f4, error))
    return FALSE;
  if (!ft9201_read_vendor (device, 0x65, 0x0000, 0x00f3, buf, 4, error))
    return FALSE;

  if (!ft9201_read_vendor (device, FT9201_REQ_GET_SUI_VERSION, 0, 0, buf, 4, error))
    return FALSE;
  fp_dbg ("sui_version_raw=%02x %02x %02x %02x", buf[0], buf[1], buf[2], buf[3]);

  if (!ft9201_prepare_for_mcu_status_check (device, error))
    return FALSE;
  if (!ft9201_read_status (device, "before_blob", buf, error))
    return FALSE;

  for (guint i = 0; i < 3; i++)
    {
      if (!ft9201_write_vendor (device, 0x57, 0x0000, 0x0000, error))
        return FALSE;
      if (!ft9201_write_vendor (device, 0x69, 0x0055, 0x00c2, error))
        return FALSE;
      if (!ft9201_read_vendor (device, 0x68, 0x0000, 0x00c2, buf, 4, error))
        return FALSE;
    }

  if (!ft9201_write_vendor (device, FT9201_REQ_START_CAPTURE, 0x00ff, 0x0000, error))
    return FALSE;
  g_usleep (20 * 1000);
  if (!ft9201_write_vendor (device, FT9201_REQ_START_CAPTURE, 0x0002, 0x0000, error))
    return FALSE;
  if (!ft9201_write_vendor (device, FT9201_REQ_CONFIGURE_BULK_TRANSFER, 0x0040, 0x0000, error))
    return FALSE;

  if (!ft9201_load_blob (&blob, &blob_len, error))
    return FALSE;
  if (!ft9201_bulk_write_all (device, blob, blob_len, 64, error))
    return FALSE;

  g_usleep (4 * 1000);
  if (!ft9201_write_vendor (device, 0x40, 0x0000, 0x0000, error))
    return FALSE;
  g_usleep (32 * 1000);
  if (!ft9201_write_vendor (device, 0x40, 0x0000, 0x0000, error))
    return FALSE;
  g_usleep (176 * 1000);

  if (!ft9201_prepare_for_mcu_status_check (device, error))
    return FALSE;
  if (!ft9201_read_status (device, "after_blob", buf, error))
    return FALSE;
  if (!ft9201_status_ready (buf))
    {
      g_set_error (error,
                   G_USB_DEVICE_ERROR,
                   G_USB_DEVICE_ERROR_IO,
                   "FT9201 did not report ready state after upload");
      return FALSE;
    }

  if (!ft9201_read_reg (device, FT9201_REG_WIDTH, buf, error))
    return FALSE;
  fp_dbg ("width_reg=%02x %02x %02x %02x width=%u", buf[0], buf[1], buf[2], buf[3], buf[0]);

  if (!ft9201_read_reg (device, FT9201_REG_HEIGHT, buf, error))
    return FALSE;
  fp_dbg ("height_reg=%02x %02x %02x %02x height=%u", buf[0], buf[1], buf[2], buf[3], buf[0]);

  if (!ft9201_write_reg (device, 0x22, 0x0000, error))
    return FALSE;
  if (!ft9201_write_reg (device, 0x23, 0x000e, error))
    return FALSE;
  if (!ft9201_write_reg (device, 0x01, 0x0001, error))
    return FALSE;
  if (!ft9201_write_reg (device, 0x41, 0x000f, error))
    return FALSE;
  if (!ft9201_write_reg (device, FT9201_REG_CAPTURE_READY, 0x00bb, error))
    return FALSE;
  if (!ft9201_read_reg (device, FT9201_REG_CAPTURE_READY, buf, error))
    return FALSE;
  fp_dbg ("capture_ready_reg=%02x %02x %02x %02x", buf[0], buf[1], buf[2], buf[3]);

  if (!ft9201_read_status (device, "before_auto_power", buf, error))
    return FALSE;
  if (!ft9201_write_reg (device, 0x1f, 0x0001, error))
    return FALSE;
  if (!ft9201_write_reg (device, 0x1e, 0x0001, error))
    return FALSE;
  g_usleep (20 * 1000);
  if (!ft9201_read_status (device, "after_auto_power", buf, error))
    return FALSE;
  if (!ft9201_read_reg (device, FT9201_REG_FINGER_PRESENT, buf, error))
    return FALSE;
  fp_dbg ("finger_reg=%02x %02x %02x %02x", buf[0], buf[1], buf[2], buf[3]);
  if (!ft9201_read_status (device, "final", buf, error))
    return FALSE;

  return TRUE;
}

static gboolean
ft9201_return_auto_power (FpDevice *device, GError **error)
{
  guint8 buf[4] = { 0 };

  if (!ft9201_read_status (device, "post_capture_status_1", buf, error))
    return FALSE;
  if (!ft9201_write_reg (device, 0x1f, 0x0001, error))
    return FALSE;
  if (!ft9201_write_reg (device, 0x1e, 0x0001, error))
    return FALSE;
  g_usleep (20 * 1000);
  if (!ft9201_read_status (device, "post_capture_status_2", buf, error))
    return FALSE;
  if (!ft9201_read_reg (device, FT9201_REG_FINGER_PRESENT, buf, error))
    return FALSE;
  if (!ft9201_read_status (device, "post_capture_status_3", buf, error))
    return FALSE;

  return TRUE;
}

static gboolean
ft9201_capture_frame (FpDevice *device, guint8 *image, GError **error)
{
  guint8 buf[4] = { 0 };
  guint8 frame[FT9201_FRAME_BYTES] = { 0 };

  if (!ft9201_read_reg (device, FT9201_REG_CAPTURE_READY, buf, error))
    return FALSE;
  if (buf[0] != 0xbb)
    fp_warn ("capture ready register is %02x, expected bb", buf[0]);

  if (!ft9201_read_reg (device, FT9201_REG_FINGER_PRESENT, buf, error))
    return FALSE;

  if (!ft9201_write_vendor (device, FT9201_REQ_START_CAPTURE, 0x00ff, 0x0000, error))
    return FALSE;
  g_usleep (27 * 1000);
  if (!ft9201_write_vendor (device, FT9201_REQ_START_CAPTURE, 0x0003, 0x0000, error))
    return FALSE;
  if (!ft9201_write_vendor (device,
                            FT9201_REQ_CONFIGURE_BULK_TRANSFER,
                            FT9201_FRAME_BYTES,
                            0x3400,
                            error))
    return FALSE;

  if (!ft9201_bulk_read_exact (device, frame, sizeof frame, error))
    return FALSE;

  if (frame[0] != 0xc5 || frame[1] != 0xc5)
    fp_warn ("unexpected FT9201 frame header %02x %02x", frame[0], frame[1]);

  memcpy (image, frame + 2, FT9201_IMAGE_BYTES);
  return ft9201_return_auto_power (device, error);
}

static gboolean
ft9201_poll_finger (FpDevice *device, gboolean *finger, GError **error)
{
  guint8 state = 0;

  if (!ft9201_read_vendor (device,
                           FT9201_REQ_GET_SENSOR_INT_PORT_STATES,
                           0,
                           0,
                           &state,
                           1,
                           error))
    return FALSE;

  *finger = state == 1;
  return TRUE;
}

static void
ft9201_debug_dump_raw (const guint8 *image)
{
  const gchar *path = g_getenv ("FT9201_DEBUG_RAW");
  g_autoptr(GError) error = NULL;

  if (path == NULL || *path == '\0')
    return;

  if (!g_file_set_contents (path, (const gchar *) image, FT9201_IMAGE_BYTES, &error))
    fp_warn ("failed to write FT9201 debug raw image %s: %s", path, error->message);
  else
    fp_info ("wrote FT9201 debug raw image %s", path);
}

static void
ft9201_dev_open (FpImageDevice *dev)
{
  g_autoptr(GError) error = NULL;
  FpiDeviceFt9201 *self = FPI_DEVICE_FT9201 (dev);
  FpDevice *device = FP_DEVICE (dev);

  if (!g_usb_device_claim_interface (fpi_device_get_usb_device (device),
                                     FT9201_INTERFACE,
                                     0,
                                     &error))
    {
      fpi_image_device_open_complete (dev, g_steal_pointer (&error));
      return;
    }

  self->image = g_malloc0 (FT9201_IMAGE_BYTES);

  if (!ft9201_init_sensor (device, &error))
    {
      g_clear_pointer (&self->image, g_free);
      g_usb_device_release_interface (fpi_device_get_usb_device (device),
                                      FT9201_INTERFACE,
                                      0,
                                      NULL);
      fpi_image_device_open_complete (dev, g_steal_pointer (&error));
      return;
    }

  fpi_image_device_open_complete (dev, NULL);
}

static void
ft9201_dev_close (FpImageDevice *dev)
{
  FpiDeviceFt9201 *self = FPI_DEVICE_FT9201 (dev);
  g_autoptr(GError) error = NULL;

  g_clear_pointer (&self->image, g_free);
  g_usb_device_release_interface (fpi_device_get_usb_device (FP_DEVICE (dev)),
                                  FT9201_INTERFACE,
                                  0,
                                  &error);
  fpi_image_device_close_complete (dev, g_steal_pointer (&error));
}

static void
ft9201_dev_activate (FpImageDevice *dev)
{
  FpiDeviceFt9201 *self = FPI_DEVICE_FT9201 (dev);

  self->deactivating = FALSE;
  fpi_image_device_activate_complete (dev, NULL);
}

static void
ft9201_deactivate_complete (FpImageDevice *dev, GError *error)
{
  fpi_image_device_deactivate_complete (dev, error);
}

static void
ft9201_dev_deactivate (FpImageDevice *dev)
{
  FpiDeviceFt9201 *self = FPI_DEVICE_FT9201 (dev);

  self->deactivating = TRUE;
  if (self->ssm == NULL)
    ft9201_deactivate_complete (dev, NULL);
}

static void
ft9201_loop_complete (FpiSsm *ssm, FpDevice *device, GError *error)
{
  FpImageDevice *dev = FP_IMAGE_DEVICE (device);
  FpiDeviceFt9201 *self = FPI_DEVICE_FT9201 (device);

  self->ssm = NULL;

  if (self->deactivating)
    ft9201_deactivate_complete (dev, error);
  else if (error)
    fpi_image_device_session_error (dev, error);
}

static void
ft9201_loop_state (FpiSsm *ssm, FpDevice *device)
{
  FpiDeviceFt9201 *self = FPI_DEVICE_FT9201 (device);
  FpImageDevice *dev = FP_IMAGE_DEVICE (device);
  g_autoptr(GError) error = NULL;
  gboolean finger = FALSE;

  if (self->deactivating)
    {
      fpi_ssm_mark_completed (ssm);
      return;
    }

  switch (fpi_ssm_get_cur_state (ssm))
    {
    case M_WAIT_FINGER:
      fpi_ssm_next_state_delayed (ssm, FT9201_POLL_INTERVAL_MS);
      break;

    case M_POLL_FINGER:
      if (!ft9201_poll_finger (device, &finger, &error))
        {
          fpi_ssm_mark_failed (ssm, g_steal_pointer (&error));
          return;
        }

      if (finger)
        {
          fpi_image_device_report_finger_status (dev, TRUE);
          self->poll_count = 0;
          fpi_ssm_next_state (ssm);
          return;
        }

      if (++self->poll_count >= FT9201_FINGER_TIMEOUT_POLLS)
        {
          fpi_ssm_mark_failed (ssm,
                               g_error_new_literal (G_USB_DEVICE_ERROR,
                                                    G_USB_DEVICE_ERROR_TIMED_OUT,
                                                    "timed out waiting for finger"));
          return;
        }

      fpi_ssm_jump_to_state (ssm, M_WAIT_FINGER);
      break;

    case M_CAPTURE_FRAME:
      if (!ft9201_capture_frame (device, self->image, &error))
        {
          fpi_ssm_mark_failed (ssm, g_steal_pointer (&error));
          return;
        }
      fpi_ssm_next_state (ssm);
      break;

    case M_SUBMIT_IMAGE:
      {
        FpImage *image = fp_image_new (FT9201_IMAGE_WIDTH, FT9201_IMAGE_HEIGHT);

        memcpy (image->data, self->image, FT9201_IMAGE_BYTES);
        image->ppmm = FT9201_PPMM;
        image->flags |= FPI_IMAGE_PARTIAL;
        ft9201_debug_dump_raw (self->image);
        fpi_image_device_image_captured (dev, image);
        fpi_ssm_next_state (ssm);
      }
      break;

    case M_WAIT_FINGER_OFF:
      if (!ft9201_poll_finger (device, &finger, &error))
        {
          fpi_ssm_mark_failed (ssm, g_steal_pointer (&error));
          return;
        }

      if (!finger)
        {
          fpi_image_device_report_finger_status (dev, FALSE);
          fpi_ssm_mark_completed (ssm);
          return;
        }

      fpi_ssm_jump_to_state_delayed (ssm, M_WAIT_FINGER_OFF, FT9201_POLL_INTERVAL_MS);
      break;

    default:
      g_assert_not_reached ();
    }
}

static void
ft9201_dev_change_state (FpImageDevice *dev, FpiImageDeviceState state)
{
  FpiDeviceFt9201 *self = FPI_DEVICE_FT9201 (dev);

  if (state != FPI_IMAGE_DEVICE_STATE_AWAIT_FINGER_ON)
    return;

  self->poll_count = 0;
  self->ssm = fpi_ssm_new (FP_DEVICE (dev), ft9201_loop_state, M_NUM_STATES);
  fpi_ssm_start (self->ssm, ft9201_loop_complete);
}

static const FpIdEntry id_table[] = {
  { .vid = 0x2808, .pid = 0x93a9 },
  { .vid = 0, .pid = 0, .driver_data = 0 },
};

static void
fpi_device_ft9201_init (FpiDeviceFt9201 *self)
{
}

static void
fpi_device_ft9201_class_init (FpiDeviceFt9201Class *klass)
{
  FpDeviceClass *dev_class = FP_DEVICE_CLASS (klass);
  FpImageDeviceClass *img_class = FP_IMAGE_DEVICE_CLASS (klass);

  dev_class->id = FP_COMPONENT;
  dev_class->full_name = "FocalTech FT9201";
  dev_class->type = FP_DEVICE_TYPE_USB;
  dev_class->id_table = id_table;
  dev_class->scan_type = FP_SCAN_TYPE_PRESS;

  img_class->img_width = FT9201_IMAGE_WIDTH;
  img_class->img_height = FT9201_IMAGE_HEIGHT;
  img_class->bz3_threshold = 24;

  img_class->img_open = ft9201_dev_open;
  img_class->img_close = ft9201_dev_close;
  img_class->activate = ft9201_dev_activate;
  img_class->deactivate = ft9201_dev_deactivate;
  img_class->change_state = ft9201_dev_change_state;
}
