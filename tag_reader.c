/* AprilTag adapter for the single local photo-test card. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "apriltag/apriltag.h"
#include "apriltag/tag16h5.h"

struct card_reader {
    apriltag_family_t *family;
    apriltag_detector_t *detector;
};

void *card_reader_create(void) {
    struct card_reader *reader = calloc(1, sizeof(*reader));
    if (!reader) return NULL;
    reader->family = tag16h5_create();
    reader->detector = apriltag_detector_create();
    apriltag_detector_add_family_bits(reader->detector, reader->family, 1);
    reader->detector->quad_decimate = 1.0f;
    reader->detector->nthreads = 1;
    return reader;
}

int card_reader_tag(uint8_t *pixels, int capacity) {
    apriltag_family_t *family = tag16h5_create();
    image_u8_t *image = apriltag_to_image(family, 0);
    int width = image->width;
    if (image->width != image->height || width * width > capacity) {
        width = 0;
    } else {
        for (int y = 0; y < width; y++) {
            memcpy(pixels + y * width, image->buf + y * image->stride, width);
        }
    }
    image_u8_destroy(image);
    tag16h5_destroy(family);
    return width;
}

int card_reader_detect(void *opaque, uint8_t *pixels, int width, int height, double *corners) {
    struct card_reader *reader = opaque;
    image_u8_t view = {.width = width, .height = height, .stride = width, .buf = pixels};
    zarray_t *detections = apriltag_detector_detect(reader->detector, &view);
    int found = 0;
    for (int i = 0; i < zarray_size(detections); i++) {
        apriltag_detection_t *detection;
        zarray_get(detections, i, &detection);
        if (detection->id == 0 && detection->decision_margin >= 22.0f) {
            memcpy(corners, detection->p, 8 * sizeof(*corners));
            found = 1;
            break;
        }
    }
    apriltag_detections_destroy(detections);
    return found;
}

void card_reader_close(void *opaque) {
    struct card_reader *reader = opaque;
    apriltag_detector_destroy(reader->detector);
    tag16h5_destroy(reader->family);
    free(reader);
}
