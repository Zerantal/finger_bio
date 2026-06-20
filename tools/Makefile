PKG_CONFIG ?= pkg-config
CC ?= cc
CFLAGS ?= -Wall -Wextra -O2 -g
LIBUSB_CFLAGS := $(shell $(PKG_CONFIG) --cflags libusb-1.0)
LIBUSB_LIBS := $(shell $(PKG_CONFIG) --libs libusb-1.0)
GLIB_CFLAGS := $(shell $(PKG_CONFIG) --cflags glib-2.0)
GLIB_LIBS := $(shell $(PKG_CONFIG) --libs glib-2.0)
LIBFPRINT_DIR ?= /home/z/Work/libfprint
LIBFPRINT_BUILD_DIR ?= $(LIBFPRINT_DIR)/build
NBIS_CFLAGS := -I$(LIBFPRINT_DIR)/libfprint \
	-I$(LIBFPRINT_DIR)/libfprint/nbis/include \
	-I$(LIBFPRINT_DIR)/libfprint/nbis/libfprint-include \
	-I$(LIBFPRINT_BUILD_DIR) \
	$(GLIB_CFLAGS)
NBIS_LIB := $(LIBFPRINT_BUILD_DIR)/libfprint/libnbis.a

all: ft9201_probe

ft9201_probe: ft9201_probe.c
	$(CC) $(CFLAGS) $(LIBUSB_CFLAGS) $< -o $@ $(LIBUSB_LIBS)

ft9201_nbis_eval: ft9201_nbis_eval.c $(NBIS_LIB)
	$(CC) $(CFLAGS) $(NBIS_CFLAGS) $< -o $@ $(NBIS_LIB) $(GLIB_LIBS) -lm

clean:
	rm -f ft9201_probe ft9201_nbis_eval

.PHONY: all clean
