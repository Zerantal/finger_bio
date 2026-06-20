/*
 * Experimental FT9201/NBIS evaluation helper.
 *
 * This links against libfprint's patched NBIS static library and runs the same
 * minutiae extractor path that libfprint's image devices use.
 */

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <nbis.h>

#define DEFAULT_WIDTH 64
#define DEFAULT_HEIGHT 80
#define FT9201_DEFAULT_PPI 500.0
#define MAX_IMAGE_BYTES (16 * 1024 * 1024)

struct image {
  int width;
  int height;
  unsigned char *data;
};

struct nbis_result {
  MINUTIAE *minutiae;
  unsigned char *binarized;
  int bin_w;
  int bin_h;
  int bin_d;
  int map_w;
  int map_h;
  int *quality_map;
  int *direction_map;
  int *low_contrast_map;
  int *low_flow_map;
  int *high_curve_map;
};

static void
usage (FILE *out)
{
  fprintf (out,
           "usage:\n"
           "  ft9201_nbis_eval extract [options] IMAGE...\n"
           "  ft9201_nbis_eval score [options] PROBE_IMAGE GALLERY_IMAGE\n"
           "\n"
           "options:\n"
           "  --width N          raw image width (default: 64)\n"
           "  --height N         raw image height (default: 80)\n"
           "  --ppi N            pixels per inch passed to NBIS (default: 500)\n"
           "  --partial          ask NBIS to remove perimeter minutiae\n"
           "  --invert           invert grayscale before extraction\n"
           "  --hflip            horizontal flip before extraction\n"
           "  --vflip            vertical flip before extraction\n"
           "  --xyt FILE         write XYT rows for the last extracted image\n"
           "\n"
           "IMAGE may be raw 8-bit grayscale or binary/ascii PGM (P5/P2).\n");
}

static int
parse_int (const char *s, const char *name)
{
  char *end = NULL;
  long value;

  errno = 0;
  value = strtol (s, &end, 10);
  if (errno || !end || *end || value <= 0 || value > INT_MAX) {
    fprintf (stderr, "invalid %s: %s\n", name, s);
    exit (2);
  }

  return (int) value;
}

static double
parse_double (const char *s, const char *name)
{
  char *end = NULL;
  double value;

  errno = 0;
  value = strtod (s, &end);
  if (errno || !end || *end || !isfinite (value) || value <= 0.0) {
    fprintf (stderr, "invalid %s: %s\n", name, s);
    exit (2);
  }

  return value;
}

static unsigned char *
read_file (const char *path, size_t *len_out)
{
  FILE *fp;
  long len;
  unsigned char *buf;

  fp = fopen (path, "rb");
  if (!fp) {
    fprintf (stderr, "%s: %s\n", path, strerror (errno));
    return NULL;
  }

  if (fseek (fp, 0, SEEK_END) != 0 || (len = ftell (fp)) < 0 ||
      fseek (fp, 0, SEEK_SET) != 0) {
    fprintf (stderr, "%s: failed to determine file size\n", path);
    fclose (fp);
    return NULL;
  }

  if (len <= 0 || len > MAX_IMAGE_BYTES) {
    fprintf (stderr, "%s: unreasonable file size %ld\n", path, len);
    fclose (fp);
    return NULL;
  }

  buf = malloc ((size_t) len);
  if (!buf) {
    fprintf (stderr, "out of memory\n");
    fclose (fp);
    return NULL;
  }

  if (fread (buf, 1, (size_t) len, fp) != (size_t) len) {
    fprintf (stderr, "%s: short read\n", path);
    free (buf);
    fclose (fp);
    return NULL;
  }

  fclose (fp);
  *len_out = (size_t) len;
  return buf;
}

static void
skip_ws_and_comments (const unsigned char *buf, size_t len, size_t *pos)
{
  while (*pos < len) {
    if (buf[*pos] == '#') {
      while (*pos < len && buf[*pos] != '\n')
        (*pos)++;
      continue;
    }
    if (buf[*pos] == ' ' || buf[*pos] == '\t' ||
        buf[*pos] == '\r' || buf[*pos] == '\n') {
      (*pos)++;
      continue;
    }
    break;
  }
}

static int
read_pgm_number (const unsigned char *buf, size_t len, size_t *pos)
{
  int value = 0;
  bool any = false;

  skip_ws_and_comments (buf, len, pos);
  while (*pos < len && buf[*pos] >= '0' && buf[*pos] <= '9') {
    any = true;
    value = value * 10 + (buf[*pos] - '0');
    (*pos)++;
  }

  if (!any)
    return -1;

  return value;
}

static bool
load_image (const char *path, int raw_width, int raw_height, struct image *img)
{
  size_t len = 0;
  unsigned char *buf = read_file (path, &len);
  size_t pos = 0;

  memset (img, 0, sizeof (*img));
  if (!buf)
    return false;

  if (len >= 2 && buf[0] == 'P' && (buf[1] == '5' || buf[1] == '2')) {
    int p2 = buf[1] == '2';
    int width, height, maxval;
    unsigned char *data;

    pos = 2;
    width = read_pgm_number (buf, len, &pos);
    height = read_pgm_number (buf, len, &pos);
    maxval = read_pgm_number (buf, len, &pos);
    if (width <= 0 || height <= 0 || maxval <= 0 || maxval > 255) {
      fprintf (stderr, "%s: unsupported PGM header\n", path);
      free (buf);
      return false;
    }

    data = malloc ((size_t) width * (size_t) height);
    if (!data) {
      fprintf (stderr, "out of memory\n");
      free (buf);
      return false;
    }

    if (p2) {
      for (int i = 0; i < width * height; i++) {
        int value = read_pgm_number (buf, len, &pos);
        if (value < 0) {
          fprintf (stderr, "%s: short P2 image data\n", path);
          free (data);
          free (buf);
          return false;
        }
        data[i] = (unsigned char) ((value * 255) / maxval);
      }
    } else {
      skip_ws_and_comments (buf, len, &pos);
      if (pos < len && (buf[pos] == '\r' || buf[pos] == '\n'))
        pos++;
      if (len - pos < (size_t) width * (size_t) height) {
        fprintf (stderr, "%s: short P5 image data\n", path);
        free (data);
        free (buf);
        return false;
      }
      if (maxval == 255) {
        memcpy (data, buf + pos, (size_t) width * (size_t) height);
      } else {
        for (int i = 0; i < width * height; i++)
          data[i] = (unsigned char) ((buf[pos + i] * 255) / maxval);
      }
    }

    img->width = width;
    img->height = height;
    img->data = data;
    free (buf);
    return true;
  }

  if (len != (size_t) raw_width * (size_t) raw_height) {
    fprintf (stderr, "%s: raw size %zu does not match %dx%d\n",
             path, len, raw_width, raw_height);
    free (buf);
    return false;
  }

  img->width = raw_width;
  img->height = raw_height;
  img->data = buf;
  return true;
}

static void
free_image (struct image *img)
{
  free (img->data);
  memset (img, 0, sizeof (*img));
}

static void
hflip (unsigned char *data, int width, int height)
{
  for (int y = 0; y < height; y++) {
    unsigned char *row = data + y * width;
    for (int x = 0; x < width / 2; x++) {
      unsigned char tmp = row[x];
      row[x] = row[width - x - 1];
      row[width - x - 1] = tmp;
    }
  }
}

static void
vflip (unsigned char *data, int width, int height)
{
  for (int y = 0; y < height / 2; y++) {
    unsigned char *a = data + y * width;
    unsigned char *b = data + (height - y - 1) * width;
    for (int x = 0; x < width; x++) {
      unsigned char tmp = a[x];
      a[x] = b[x];
      b[x] = tmp;
    }
  }
}

static void
invert (unsigned char *data, int width, int height)
{
  for (int i = 0; i < width * height; i++)
    data[i] = 255 - data[i];
}

static void
free_nbis_result (struct nbis_result *res)
{
  if (res->minutiae)
    free_minutiae (res->minutiae);
  free (res->binarized);
  free (res->quality_map);
  free (res->direction_map);
  free (res->low_contrast_map);
  free (res->low_flow_map);
  free (res->high_curve_map);
  memset (res, 0, sizeof (*res));
}

static bool
extract_minutiae (const struct image *img,
                  double ppi,
                  bool partial,
                  struct nbis_result *res)
{
  unsigned char *work;
  LFSPARMS lfsparms;
  int ret;
  const double ppmm = ppi / 25.4;

  memset (res, 0, sizeof (*res));
  work = malloc ((size_t) img->width * (size_t) img->height);
  if (!work) {
    fprintf (stderr, "out of memory\n");
    return false;
  }
  memcpy (work, img->data, (size_t) img->width * (size_t) img->height);

  lfsparms = g_lfsparms_V2;
  lfsparms.remove_perimeter_pts = partial ? TRUE : FALSE;

  ret = get_minutiae (&res->minutiae, &res->quality_map, &res->direction_map,
                      &res->low_contrast_map, &res->low_flow_map,
                      &res->high_curve_map, &res->map_w, &res->map_h,
                      &res->binarized, &res->bin_w, &res->bin_h, &res->bin_d,
                      work, img->width, img->height, 8, ppmm, &lfsparms);
  free (work);

  if (ret) {
    fprintf (stderr, "NBIS get_minutiae failed with code %d\n", ret);
    free_nbis_result (res);
    return false;
  }

  return true;
}

static int
cmp_minutia_quality_desc (const void *a, const void *b)
{
  const MINUTIA *ma = *(MINUTIA * const *) a;
  const MINUTIA *mb = *(MINUTIA * const *) b;

  if (ma->reliability < mb->reliability)
    return 1;
  if (ma->reliability > mb->reliability)
    return -1;
  return 0;
}

static void
result_to_xyt (const struct nbis_result *res, struct xyt_struct *xyt)
{
  MINUTIA **sorted;
  int n = 0;

  memset (xyt, 0, sizeof (*xyt));
  if (!res->minutiae || res->minutiae->num <= 0)
    return;

  sorted = malloc ((size_t) res->minutiae->num * sizeof (*sorted));
  if (!sorted)
    return;

  for (int i = 0; i < res->minutiae->num; i++)
    sorted[i] = res->minutiae->list[i];
  qsort (sorted, (size_t) res->minutiae->num, sizeof (*sorted),
         cmp_minutia_quality_desc);

  for (int i = 0; i < res->minutiae->num && n < MAX_BOZORTH_MINUTIAE; i++) {
    xyt->xcol[n] = sorted[i]->x;
    xyt->ycol[n] = sorted[i]->y;
    xyt->thetacol[n] = sorted[i]->direction;
    n++;
  }
  xyt->nrows = n;
  free (sorted);
}

static bool
write_xyt (const char *path, const struct nbis_result *res)
{
  FILE *fp = fopen (path, "w");
  if (!fp) {
    fprintf (stderr, "%s: %s\n", path, strerror (errno));
    return false;
  }

  if (res->minutiae) {
    for (int i = 0; i < res->minutiae->num; i++) {
      MINUTIA *m = res->minutiae->list[i];
      fprintf (fp, "%d %d %d %.6f %d\n",
               m->x, m->y, m->direction, m->reliability, m->type);
    }
  }

  fclose (fp);
  return true;
}

static void
print_result (const char *path, const struct image *img, const struct nbis_result *res)
{
  int count = res->minutiae ? res->minutiae->num : 0;
  double avg_reliability = 0.0;

  if (count > 0) {
    for (int i = 0; i < count; i++)
      avg_reliability += res->minutiae->list[i]->reliability;
    avg_reliability /= count;
  }

  printf ("%s: %dx%d minutiae=%d avg_reliability=%.4f map=%dx%d bin=%dx%dx%d\n",
          path, img->width, img->height, count, avg_reliability,
          res->map_w, res->map_h, res->bin_w, res->bin_h, res->bin_d);
}

int
main (int argc, char **argv)
{
  const char *mode;
  const char *xyt_path = NULL;
  int raw_width = DEFAULT_WIDTH;
  int raw_height = DEFAULT_HEIGHT;
  double ppi = FT9201_DEFAULT_PPI;
  bool partial = false;
  bool do_invert = false;
  bool do_hflip = false;
  bool do_vflip = false;
  int argi = 2;

  if (argc < 2) {
    usage (stderr);
    return 2;
  }

  mode = argv[1];

  while (argi < argc && strncmp (argv[argi], "--", 2) == 0) {
    if (strcmp (argv[argi], "--width") == 0 && argi + 1 < argc) {
      raw_width = parse_int (argv[++argi], "width");
    } else if (strcmp (argv[argi], "--height") == 0 && argi + 1 < argc) {
      raw_height = parse_int (argv[++argi], "height");
    } else if (strcmp (argv[argi], "--ppi") == 0 && argi + 1 < argc) {
      ppi = parse_double (argv[++argi], "ppi");
    } else if (strcmp (argv[argi], "--xyt") == 0 && argi + 1 < argc) {
      xyt_path = argv[++argi];
    } else if (strcmp (argv[argi], "--partial") == 0) {
      partial = true;
    } else if (strcmp (argv[argi], "--invert") == 0) {
      do_invert = true;
    } else if (strcmp (argv[argi], "--hflip") == 0) {
      do_hflip = true;
    } else if (strcmp (argv[argi], "--vflip") == 0) {
      do_vflip = true;
    } else {
      usage (stderr);
      return 2;
    }
    argi++;
  }

  if (strcmp (mode, "extract") == 0) {
    int status = 0;

    if (argi >= argc) {
      usage (stderr);
      return 2;
    }

    for (; argi < argc; argi++) {
      struct image img;
      struct nbis_result res;

      if (!load_image (argv[argi], raw_width, raw_height, &img)) {
        status = 1;
        continue;
      }
      if (do_hflip)
        hflip (img.data, img.width, img.height);
      if (do_vflip)
        vflip (img.data, img.width, img.height);
      if (do_invert)
        invert (img.data, img.width, img.height);

      if (extract_minutiae (&img, ppi, partial, &res)) {
        print_result (argv[argi], &img, &res);
        if (xyt_path && !write_xyt (xyt_path, &res))
          status = 1;
        free_nbis_result (&res);
      } else {
        status = 1;
      }
      free_image (&img);
    }

    return status;
  }

  if (strcmp (mode, "score") == 0) {
    struct image probe_img;
    struct image gallery_img;
    struct nbis_result probe_res;
    struct nbis_result gallery_res;
    struct xyt_struct probe_xyt;
    struct xyt_struct gallery_xyt;
    int probe_len;
    int score;

    if (argc - argi != 2) {
      usage (stderr);
      return 2;
    }

    if (!load_image (argv[argi], raw_width, raw_height, &probe_img))
      return 1;
    if (!load_image (argv[argi + 1], raw_width, raw_height, &gallery_img)) {
      free_image (&probe_img);
      return 1;
    }

    if (do_hflip) {
      hflip (probe_img.data, probe_img.width, probe_img.height);
      hflip (gallery_img.data, gallery_img.width, gallery_img.height);
    }
    if (do_vflip) {
      vflip (probe_img.data, probe_img.width, probe_img.height);
      vflip (gallery_img.data, gallery_img.width, gallery_img.height);
    }
    if (do_invert) {
      invert (probe_img.data, probe_img.width, probe_img.height);
      invert (gallery_img.data, gallery_img.width, gallery_img.height);
    }

    if (!extract_minutiae (&probe_img, ppi, partial, &probe_res) ||
        !extract_minutiae (&gallery_img, ppi, partial, &gallery_res)) {
      free_image (&probe_img);
      free_image (&gallery_img);
      return 1;
    }

    result_to_xyt (&probe_res, &probe_xyt);
    result_to_xyt (&gallery_res, &gallery_xyt);
    probe_len = bozorth_probe_init (&probe_xyt);
    score = bozorth_to_gallery (probe_len, &probe_xyt, &gallery_xyt);

    printf ("probe=%s minutiae=%d gallery=%s minutiae=%d bozorth3_score=%d\n",
            argv[argi], probe_xyt.nrows, argv[argi + 1], gallery_xyt.nrows, score);

    free_nbis_result (&probe_res);
    free_nbis_result (&gallery_res);
    free_image (&probe_img);
    free_image (&gallery_img);
    return 0;
  }

  usage (stderr);
  return 2;
}
