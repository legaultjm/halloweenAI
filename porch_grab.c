/* One JPEG from the Innomaker. The uvcvideo driver cannot start this camera. */
#include <libusb-1.0/libusb.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct ctrl {
    uint16_t hint;
    uint8_t fmt;
    uint8_t frame;
    uint32_t interval;
    uint16_t key, pframe, quality, window, delay;
    uint32_t framesize, payload;
} __attribute__((packed));

static unsigned char image[3 << 20];
static int filled, fid = -1, done;

static void take(unsigned char *data, int len) {
    int hlen, info, n;
    unsigned char *payload;
    if (len < 2) return;
    hlen = data[0];
    if (hlen < 2 || hlen > len) return;
    info = data[1];
    payload = data + hlen;
    n = len - hlen;
    if ((info & 1) != fid) {
        fid = info & 1;
        filled = 0;
    }
    if (n > 0 && filled + n < (int)sizeof image) {
        memcpy(image + filled, payload, n);
        filled += n;
    }
    if (info & 2) done = 1;
}

static void cb(struct libusb_transfer *transfer) {
    int i;
    if (transfer->status) return;
    for (i = 0; i < transfer->num_iso_packets; i++) {
        if (transfer->iso_packet_desc[i].status) continue;
        take(libusb_get_iso_packet_buffer_simple(transfer, i),
             transfer->iso_packet_desc[i].actual_length);
    }
    if (!done) libusb_submit_transfer(transfer);
}

static int class_req(libusb_device_handle *handle, int request, int value,
                      unsigned char *buf, int len) {
    int type = (request & 0x80) ? 0xA1 : 0x21;
    return libusb_control_transfer(handle, type, request, value, 1, buf, len, 1000);
}

int main(int argc, char **argv) {
    libusb_context *ctx = NULL;
    libusb_device_handle *handle;
    struct libusb_transfer *transfers[4];
    unsigned char *buffers[4];
    struct ctrl probe;
    struct timeval tick = {0, 200000};
    const char *path = argc > 1 ? argv[1] : "/tmp/porch-grab.jpg";
    time_t started;
    int i;
    FILE *out;

    if (libusb_init(&ctx)) return 1;
    handle = libusb_open_device_with_vid_pid(ctx, 0x0c45, 0x6368);
    if (!handle) return 1;
    libusb_set_auto_detach_kernel_driver(handle, 1);
    if (libusb_claim_interface(handle, 0) || libusb_claim_interface(handle, 1)) return 2;

    memset(&probe, 0, sizeof probe);
    probe.hint = 1;
    probe.fmt = 1;
    probe.frame = 1;
    probe.interval = 2000000;
    if (class_req(handle, 0x01, 0x0100, (unsigned char *)&probe, 26) < 0) return 3;
    if (class_req(handle, 0x81, 0x0100, (unsigned char *)&probe, 26) != 26) return 3;
    if (class_req(handle, 0x01, 0x0200, (unsigned char *)&probe, 26) < 0) return 3;
    if (libusb_set_interface_alt_setting(handle, 1, 2)) return 3;

    for (i = 0; i < 4; i++) {
        buffers[i] = calloc(16, 256);
        transfers[i] = libusb_alloc_transfer(16);
        libusb_fill_iso_transfer(transfers[i], handle, 0x81, buffers[i], 16 * 256, 16,
                                 cb, NULL, 1000);
        libusb_set_iso_packet_lengths(transfers[i], 256);
        libusb_submit_transfer(transfers[i]);
    }
    started = time(NULL);
    while (!done && time(NULL) - started < 3)
        libusb_handle_events_timeout(ctx, &tick);

    libusb_set_interface_alt_setting(handle, 1, 0);
    libusb_release_interface(handle, 1);
    libusb_release_interface(handle, 0);
    libusb_close(handle);
    libusb_exit(ctx);

    if (filled < 4 || image[0] != 0xff || image[1] != 0xd8) return 4;
    out = fopen(path, "wb");
    if (!out) return 5;
    fwrite(image, 1, filled, out);
    fclose(out);
    return 0;
}
