/* One averaged reading from the sensor head. Little-endian, packed, no padding.
 * The simulator reads and writes this same layout (simulator/sugar/protocol.py),
 * and a test checks that the two agree. Bump SUGAR_VERSION on any change. */
#ifndef SUGAR_SAMPLE_H
#define SUGAR_SAMPLE_H

#include <stdint.h>

#define SUGAR_VERSION 1
#define SUGAR_MAX_CHANNELS 16

/* Flag bits: a reading with any of these set should not be used for an estimate. */
#define SUGAR_FLAG_MOTION      (1u << 0)
#define SUGAR_FLAG_NO_CONTACT  (1u << 1)
#define SUGAR_FLAG_SATURATED   (1u << 2)

#pragma pack(push, 1)
typedef struct {
    uint8_t  version;                       /* SUGAR_VERSION */
    uint8_t  channels;                      /* optical channels in use */
    uint16_t flags;                         /* SUGAR_FLAG_* */
    uint32_t time_s;                        /* seconds since the device started */
    uint16_t wavelength_nm[SUGAR_MAX_CHANNELS];
    int32_t  absorbance_10nau[SUGAR_MAX_CHANNELS]; /* units of 1e-8 AU: resolves 0.01 micro-AU, range +-21 AU */
    int32_t  skin_temp_uc;                  /* micro-degrees C */
    int32_t  pressure_milli;                /* contact pressure, 1000 = nominal */
} sugar_sample_t;
#pragma pack(pop)

#endif
