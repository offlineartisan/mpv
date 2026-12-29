/*
 * This file is part of mpv.
 *
 * mpv is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * mpv is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with mpv.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "audio/aframe.h"
#include "audio/chmap.h"
#include "audio/format.h"
#include "common/av_common.h"
#include "common/common.h"
#include "common/global.h"
#include "filters/f_autoconvert.h"
#include "filters/filter.h"
#include "filters/filter_internal.h"
#include "filters/frame.h"
#include "filters/user_filters.h"
#include "options/m_option.h"
#include "video/hwdec.h"
#include "test_utils.h"

// Passthrough stub for mp_autoconvert since this test feeds exact S16/FLOAT
// frames that af_scaletempo accepts natively.
static void passthrough_process(struct mp_filter *f)
{
    if (mp_pin_can_transfer_data(f->ppins[1], f->ppins[0]))
        mp_pin_in_write(f->ppins[1], mp_pin_out_read(f->ppins[0]));
}

static const struct mp_filter_info passthrough_filter = {
    .name = "autoconvert-stub",
    .process = passthrough_process,
};

struct mp_autoconvert *mp_autoconvert_create(struct mp_filter *parent)
{
    struct mp_autoconvert *c = talloc_zero(parent, struct mp_autoconvert);
    c->f = mp_filter_create(parent, &passthrough_filter);
    assert_true(c->f);
    mp_filter_add_pin(c->f, MP_PIN_IN, "in");
    mp_filter_add_pin(c->f, MP_PIN_OUT, "out");
    return c;
}

void mp_autoconvert_add_afmt(struct mp_autoconvert *c, int afmt)
{
}

int64_t mp_pts_to_av(double mp_pts, AVRational *tb)
{
    abort();
}

double mp_pts_from_av(int64_t av_pts, AVRational *tb)
{
    abort();
}

void hwdec_devices_request_for_img_fmt(struct mp_hwdec_devices *devs,
                                       struct hwdec_imgfmt_request *params)
{
    abort();
}

struct mp_hwdec_ctx *hwdec_devices_get_by_imgfmt_and_type(
    struct mp_hwdec_devices *devs, int hw_imgfmt,
    enum AVHWDeviceType device_type)
{
    abort();
}

// Scalar reference implementation of af_scaletempo's overlap search and blend,
// used to verify exact S16 output and float offset/blend parity across vector
// and tail boundaries.
struct ref_opts {
    float scale;
    float ms_stride;
    float ms_search;
    float factor_overlap;
    int rate;
    int nch;
    int format;
};

static void ref_quad_f32(const float *y, float *x, float *val)
{
    const float b = (y[2] - y[0]) * 0.5f;
    const float c = y[1];
    const float a = y[0] + b - c;
    if (a == 0.f) {
        *x = 0;
        *val = c;
    } else {
        const float pos = -b / (2.f * a);
        *x = pos;
        *val = a * pos * pos + b * pos + c;
    }
}

static void ref_quad_s16(const int32_t *y, float *x, int32_t *val)
{
    const float b = (y[2] - y[0]) * 0.5f;
    const float c = y[1];
    const float a = y[0] + b - c;
    if (a == 0.f) {
        *x = 0;
        *val = c;
    } else {
        const float pos = -b / (2.f * a);
        *x = pos;
        *val = a * pos * pos + b * pos + c;
    }
}

static int ref_best_offset_f32(const float *buf_queue, const float *buf_overlap,
                               int nch, int samples_overlap, int frames_search)
{
    const float *source = buf_queue + nch;
    const float *target = buf_overlap + nch;
    int num_samples = samples_overlap - nch;
    int step = 3;
    float history[3] = {0};
    float best_dist = FLT_MAX;
    int best_approx = 0;

    for (int off = 0; off < frames_search; off += step) {
        float dist = 0;
        for (int i = 0; i < num_samples; i++)
            dist += fabsf(target[i] - source[off * nch + i]);
        int approx = off;
        history[0] = history[1];
        history[1] = history[2];
        history[2] = dist;
        if (off >= 2 && history[0] >= history[1] && history[1] <= history[2]) {
            float ext;
            ref_quad_f32(history, &ext, &dist);
            approx = off - step + (int)(ext * step + 0.5f);
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_approx = approx;
        }
    }

    best_dist = FLT_MAX;
    int best_off = 0;
    int min_off = MPMAX(0, best_approx - step + 1);
    int max_off = MPMIN(frames_search, best_approx + step);
    for (int off = min_off; off < max_off; off++) {
        float dist = 0;
        for (int i = 0; i < num_samples; i++)
            dist += fabsf(target[i] - source[off * nch + i]);
        if (dist < best_dist) {
            best_dist = dist;
            best_off = off;
        }
    }
    return best_off * 4 * nch;
}

static int ref_best_offset_s16(const int16_t *buf_queue,
                               const int16_t *buf_overlap,
                               int nch, int samples_overlap, int frames_search)
{
    const int16_t *source = buf_queue + nch;
    const int16_t *target = buf_overlap + nch;
    int num_samples = samples_overlap - nch;
    int step = 3;
    int32_t history[3] = {0};
    int32_t best_dist = INT32_MAX;
    int best_approx = 0;

    for (int off = 0; off < frames_search; off += step) {
        int32_t dist = 0;
        for (int i = 0; i < num_samples; i++)
            dist += abs((int32_t)target[i] - source[off * nch + i]);
        int approx = off;
        history[0] = history[1];
        history[1] = history[2];
        history[2] = dist;
        if (off >= 2 && history[0] >= history[1] && history[1] <= history[2]) {
            float ext;
            ref_quad_s16(history, &ext, &dist);
            approx = off - step + (int)(ext * step + 0.5f);
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_approx = approx;
        }
    }

    best_dist = INT32_MAX;
    int best_off = 0;
    int min_off = MPMAX(0, best_approx - step + 1);
    int max_off = MPMIN(frames_search, best_approx + step);
    for (int off = min_off; off < max_off; off++) {
        int32_t dist = 0;
        for (int i = 0; i < num_samples; i++)
            dist += abs((int32_t)target[i] - source[off * nch + i]);
        if (dist < best_dist) {
            best_dist = dist;
            best_off = off;
        }
    }
    return best_off * 2 * nch;
}

static size_t run_reference(const struct ref_opts *o, const uint8_t *in_bytes,
                            int in_frames, uint8_t **out_bytes)
{
    int use_int = o->format == AF_FORMAT_S16;
    int bps = use_int ? 2 : 4;
    int bpf = bps * o->nch;
    float srate = o->rate / 1000.0f;
    int frames_stride = srate * o->ms_stride;
    int bytes_stride = frames_stride * bpf;
    int frames_overlap = frames_stride * o->factor_overlap;
    int samples_overlap = frames_overlap * o->nch;
    int bytes_overlap = samples_overlap * bps;
    int bytes_standing = bytes_stride - bytes_overlap;
    int frames_search = (frames_overlap > 1) ? srate * o->ms_search : 0;
    int bytes_queue = (frames_search + frames_stride + frames_overlap) * bpf;

    uint8_t *buf_queue = calloc(1, bytes_queue);
    uint8_t *buf_overlap = frames_overlap > 0 ? calloc(1, bytes_overlap) : NULL;
    void *table_blend = frames_overlap > 0 ? calloc(1, bytes_overlap * 4) : NULL;
    assert_true(buf_queue);

    if (frames_overlap > 0) {
        const float scale = M_PI / frames_overlap;
        if (use_int) {
            int32_t *pb = table_blend;
            for (int i = 0; i < frames_overlap; i++) {
                int32_t v = 0.5f * (1.0f - cosf(i * scale)) * 65536 + 0.5;
                for (int j = 0; j < o->nch; j++)
                    *pb++ = v;
            }
        } else {
            float *pb = table_blend;
            for (int i = 0; i < frames_overlap; i++) {
                float v = 0.5f * (1.0f - cosf(i * scale));
                for (int j = 0; j < o->nch; j++)
                    *pb++ = v;
            }
        }
    }

    size_t in_total = (size_t)in_frames * bpf;
    size_t in_pos = 0;
    int bytes_queued = 0;
    int bytes_to_slide = 0;
    float stride_scaled = o->scale * frames_stride;
    float stride_err = 0;

    size_t out_cap = in_total * 2 + (size_t)bytes_queue * 2;
    uint8_t *out = malloc(out_cap);
    size_t out_len = 0;
    assert_true(out);

    for (;;) {
        if (bytes_to_slide > 0) {
            if (bytes_to_slide < bytes_queued) {
                int mv = bytes_queued - bytes_to_slide;
                memmove(buf_queue, buf_queue + bytes_to_slide, mv);
                bytes_to_slide = 0;
                bytes_queued = mv;
            } else {
                bytes_to_slide -= bytes_queued;
                size_t rem = in_total - in_pos;
                size_t skip = MPMIN((size_t)bytes_to_slide, rem);
                bytes_queued = 0;
                bytes_to_slide -= (int)skip;
                in_pos += skip;
            }
        }
        int needed = bytes_queue - bytes_queued;
        size_t rem = in_total - in_pos;
        size_t copy = MPMIN((size_t)needed, rem);
        if (copy > 0) {
            memcpy(buf_queue + bytes_queued, in_bytes + in_pos, copy);
            bytes_queued += (int)copy;
            in_pos += copy;
            needed -= (int)copy;
        }
        bool drain = (needed > 0);
        if (bytes_queued >= bytes_queue) {
            int bytes_off = 0;
            if (frames_overlap > 0) {
                if (frames_search > 0) {
                    if (use_int) {
                        bytes_off = ref_best_offset_s16(
                            (const int16_t *)buf_queue,
                            (const int16_t *)buf_overlap,
                            o->nch, samples_overlap, frames_search);
                    } else {
                        bytes_off = ref_best_offset_f32(
                            (const float *)buf_queue,
                            (const float *)buf_overlap,
                            o->nch, samples_overlap, frames_search);
                    }
                }
                if (use_int) {
                    int16_t *pout = (int16_t *)(out + out_len);
                    int32_t *pb = table_blend;
                    int16_t *po = (int16_t *)buf_overlap;
                    int16_t *pin = (int16_t *)(buf_queue + bytes_off);
                    for (int i = 0; i < samples_overlap; i++) {
                        int32_t ov = *po++;
                        int32_t prod = (int32_t)((uint32_t)*pb++ *
                                                 (uint32_t)(ov - *pin++));
                        *pout++ = ov - (prod >> 16);
                    }
                } else {
                    float *pout = (float *)(out + out_len);
                    float *pb = table_blend;
                    float *po = (float *)buf_overlap;
                    float *pin = (float *)(buf_queue + bytes_off);
                    for (int i = 0; i < samples_overlap; i++) {
                        float ov = *po++;
                        *pout++ = ov - *pb++ * (ov - *pin++);
                    }
                }
            }
            memcpy(out + out_len + bytes_overlap,
                   buf_queue + bytes_off + bytes_overlap, bytes_standing);
            out_len += bytes_stride;
            if (buf_overlap && bytes_overlap) {
                memcpy(buf_overlap, buf_queue + bytes_off + bytes_stride,
                       bytes_overlap);
            }
            float tf = stride_scaled + stride_err;
            int ti = (int)tf;
            stride_err = tf - ti;
            bytes_to_slide = ti * bpf;
        }
        if (drain) {
            if (bytes_queued > 0) {
                memcpy(out + out_len, buf_queue, bytes_queued);
                out_len += bytes_queued;
            }
            break;
        }
    }

    free(buf_queue);
    free(buf_overlap);
    free(table_blend);
    *out_bytes = out;
    return out_len;
}

static size_t run_filter(const struct ref_opts *o, const uint8_t *in_bytes,
                         int in_frames, uint8_t **out_bytes)
{
    struct mpv_global global = {0};
    struct mp_filter *root = mp_filter_create_root(&global);
    assert_true(root);

    // Match struct f_opts layout in af_scaletempo.c via m_option defaults.
    void *opts = talloc_size(root, af_scaletempo.desc.priv_size);
    assert_true(opts);
    memcpy(opts, af_scaletempo.desc.priv_defaults, af_scaletempo.desc.priv_size);
    // Set scale, stride, overlap, search via the public option descriptors.
    const struct { const char *name; float val; } params[] = {
        { "scale", o->scale },
        { "stride", o->ms_stride },
        { "overlap", o->factor_overlap },
        { "search", o->ms_search },
    };
    for (int i = 0; i < MP_ARRAY_SIZE(params); i++) {
        for (const struct m_option *opt = af_scaletempo.desc.options;
             opt->name; opt++)
        {
            if (strcmp(opt->name, params[i].name) == 0) {
                *(float *)((char *)opts + opt->offset) = params[i].val;
                break;
            }
        }
    }

    struct mp_filter *f = af_scaletempo.create(root, opts);
    assert_true(f);

    struct mp_chmap chmap;
    mp_chmap_from_channels(&chmap, o->nch);

    int bps = o->format == AF_FORMAT_S16 ? 2 : 4;
    int bpf = bps * o->nch;
    int pos = 0;
    bool eof_sent = false;

    size_t out_cap = (size_t)in_frames * bpf * 2 + 65536;
    uint8_t *out = malloc(out_cap);
    size_t out_len = 0;
    assert_true(out);

    for (int iter = 0; iter < 10000; iter++) {
        assert_false(mp_filter_has_failed(f));

        if (mp_pin_in_needs_data(f->pins[0])) {
            if (pos < in_frames) {
                int chunk = MPMIN(512, in_frames - pos);
                struct mp_aframe *af = mp_aframe_create();
                assert_true(mp_aframe_set_rate(af, o->rate));
                assert_true(mp_aframe_set_chmap(af, &chmap));
                assert_true(mp_aframe_set_format(af, o->format));
                assert_true(mp_aframe_alloc_data(af, chunk));
                uint8_t **planes = mp_aframe_get_data_rw(af);
                memcpy(planes[0], in_bytes + (size_t)pos * bpf,
                       (size_t)chunk * bpf);
                pos += chunk;
                mp_pin_in_write(f->pins[0], MAKE_FRAME(MP_FRAME_AUDIO, af));
            } else if (!eof_sent) {
                eof_sent = true;
                mp_pin_in_write(f->pins[0], MP_EOF_FRAME);
            }
        }

        mp_filter_graph_run(root);

        struct mp_frame frame = mp_pin_out_read(f->pins[1]);
        if (frame.type == MP_FRAME_AUDIO) {
            struct mp_aframe *af = frame.data;
            int n = mp_aframe_get_size(af);
            uint8_t **planes = mp_aframe_get_data_ro(af);
            size_t bytes = (size_t)n * bpf;
            if (out_len + bytes > out_cap) {
                out_cap = (out_len + bytes) * 2;
                out = realloc(out, out_cap);
                assert_true(out);
            }
            memcpy(out + out_len, planes[0], bytes);
            out_len += bytes;
            mp_frame_unref(&frame);
        } else if (frame.type == MP_FRAME_EOF) {
            break;
        }
    }

    talloc_free(root);
    *out_bytes = out;
    return out_len;
}

static void check_case(const struct ref_opts *o, int pattern)
{
    int in_frames = o->rate / 2; // 0.5s of audio
    int bps = o->format == AF_FORMAT_S16 ? 2 : 4;
    size_t n_samples = (size_t)in_frames * o->nch;
    uint8_t *in_bytes = malloc(n_samples * bps);
    assert_true(in_bytes);

    uint32_t rng = 0x13579BDFu ^ (uint32_t)(pattern * 2654435761u + o->nch * 97);
    if (o->format == AF_FORMAT_S16) {
        int16_t *p = (int16_t *)in_bytes;
        for (size_t i = 0; i < n_samples; i++) {
            int frame = (int)(i / o->nch);
            int ch = (int)(i % o->nch);
            if (pattern == 0) {
                // Multi-harmonic signal with distinct local minima
                double t = (double)frame / o->rate;
                double v = 0.5 * sin(2.0 * M_PI * (220.0 + ch * 17.0) * t) +
                           0.3 * sin(2.0 * M_PI * 587.3 * t) +
                           0.15 * cos(2.0 * M_PI * 1318.5 * t);
                p[i] = (int16_t)(v * 30000.0);
            } else if (pattern == 1) {
                // Extreme INT16_MIN / INT16_MAX alternating saturation
                rng = rng * 1664525u + 1013904223u;
                p[i] = (rng & 0x80000000u) ? INT16_MAX : INT16_MIN;
            } else {
                // Broadband pseudo-random waveform
                rng = rng * 1664525u + 1013904223u;
                p[i] = (int16_t)(rng >> 16);
            }
        }
    } else {
        float *p = (float *)in_bytes;
        for (size_t i = 0; i < n_samples; i++) {
            int frame = (int)(i / o->nch);
            int ch = (int)(i % o->nch);
            if (pattern == 0) {
                double t = (double)frame / o->rate;
                double v = 0.5 * sin(2.0 * M_PI * (220.0 + ch * 17.0) * t) +
                           0.3 * sin(2.0 * M_PI * 587.3 * t) +
                           0.15 * cos(2.0 * M_PI * 1318.5 * t);
                p[i] = (float)v;
            } else if (pattern == 1) {
                // Large dynamic range + negative zeros
                rng = rng * 1664525u + 1013904223u;
                p[i] = (i % 7 == 0) ? -0.0f : ((float)(int32_t)rng / 2147483648.0f);
            } else {
                rng = rng * 1664525u + 1013904223u;
                p[i] = (float)(int32_t)rng / 2147483648.0f;
            }
        }
    }

    uint8_t *got = NULL;
    uint8_t *ref = NULL;
    size_t got_len = run_filter(o, in_bytes, in_frames, &got);
    size_t ref_len = run_reference(o, in_bytes, in_frames, &ref);

    assert_int_equal((int64_t)got_len, (int64_t)ref_len);
    if (o->format == AF_FORMAT_S16) {
        // S16 taxicab distance is exact integer arithmetic: output must be bit-exact.
        assert_memcmp(got, ref, ref_len);
    } else {
        // For well-separated signals, float overlap selection and output match exactly.
        const float *fg = (const float *)got;
        const float *fr = (const float *)ref;
        size_t n = ref_len / sizeof(float);
        for (size_t i = 0; i < n; i++)
            assert_float_equal(fg[i], fr[i], 1e-5);
    }

    free(got);
    free(ref);
    free(in_bytes);
}

int main(void)
{
    // Exercise scalar-only (<16), exact vector boundaries (16, 32), non-multiples
    // with odd channel counts (tail + misaligned source offsets), and defaults.
    const struct ref_opts cases[] = {
        // Default 48 kHz stereo: num_samples = 575 * 2 = 1150 (main SIMD + 14 tail)
        { .scale = 1.5f, .ms_stride = 60, .ms_search = 14, .factor_overlap = 0.20f,
          .rate = 48000, .nch = 2, .format = AF_FORMAT_S16 },
        { .scale = 1.5f, .ms_stride = 60, .ms_search = 14, .factor_overlap = 0.20f,
          .rate = 48000, .nch = 2, .format = AF_FORMAT_FLOAT },
        // Mono (odd channel count -> misaligned offsets): num_samples = 575
        { .scale = 1.25f, .ms_stride = 60, .ms_search = 14, .factor_overlap = 0.20f,
          .rate = 48000, .nch = 1, .format = AF_FORMAT_S16 },
        { .scale = 1.25f, .ms_stride = 60, .ms_search = 14, .factor_overlap = 0.20f,
          .rate = 48000, .nch = 1, .format = AF_FORMAT_FLOAT },
        // 3 channels (odd misaligned offsets, num_samples = 17 * 3 = 51 -> 32 + 19 or 48 + 3)
        { .scale = 0.75f, .ms_stride = 18, .ms_search = 8, .factor_overlap = 0.10f,
          .rate = 10000, .nch = 3, .format = AF_FORMAT_S16 },
        { .scale = 0.75f, .ms_stride = 18, .ms_search = 8, .factor_overlap = 0.10f,
          .rate = 10000, .nch = 3, .format = AF_FORMAT_FLOAT },
        // Exact boundary num_samples = 16 (frames_overlap = 17, nch = 1)
        { .scale = 1.5f, .ms_stride = 17, .ms_search = 10, .factor_overlap = 1.0f,
          .rate = 1000, .nch = 1, .format = AF_FORMAT_S16 },
        { .scale = 1.5f, .ms_stride = 17, .ms_search = 10, .factor_overlap = 1.0f,
          .rate = 1000, .nch = 1, .format = AF_FORMAT_FLOAT },
        // Exact boundary num_samples = 32 (frames_overlap = 33, nch = 1)
        { .scale = 1.5f, .ms_stride = 33, .ms_search = 10, .factor_overlap = 1.0f,
          .rate = 1000, .nch = 1, .format = AF_FORMAT_S16 },
        { .scale = 1.5f, .ms_stride = 33, .ms_search = 10, .factor_overlap = 1.0f,
          .rate = 1000, .nch = 1, .format = AF_FORMAT_FLOAT },
        // Below SIMD threshold: num_samples = 11 (frames_overlap = 12, nch = 1)
        { .scale = 1.5f, .ms_stride = 12, .ms_search = 10, .factor_overlap = 1.0f,
          .rate = 1000, .nch = 1, .format = AF_FORMAT_S16 },
        { .scale = 1.5f, .ms_stride = 12, .ms_search = 10, .factor_overlap = 1.0f,
          .rate = 1000, .nch = 1, .format = AF_FORMAT_FLOAT },
        // 6 channels (5.1 surround): num_samples = 575 * 6 = 3450
        { .scale = 1.5f, .ms_stride = 60, .ms_search = 6, .factor_overlap = 0.20f,
          .rate = 48000, .nch = 6, .format = AF_FORMAT_S16 },
        { .scale = 1.5f, .ms_stride = 60, .ms_search = 6, .factor_overlap = 0.20f,
          .rate = 48000, .nch = 6, .format = AF_FORMAT_FLOAT },
    };

    for (int i = 0; i < MP_ARRAY_SIZE(cases); i++) {
        for (int pat = 0; pat < 3; pat++)
            check_case(&cases[i], pat);
    }

    return 0;
}
