/* Runs one TinyASR pack over a clip list; the same source on the Mac and on a phone.
 *
 *   bench <model.tzf> <silero.onnx> <file|live|live-low> <threads> <score> <clips.tsv> [lang]
 *
 * clips.tsv: id \t wav path (16-bit mono 16 kHz) \t context (may be empty). Each clip is scaled to a 0.5 peak,
 * as in bench/asr/fleurs. file: the whole-recording pass. live: 100 ms pushes, then finish;
 * live-low: the same with the library's low_cpu option. One JSON object per
 * clip on stdout; the library's own event arrays are passed through unparsed. score <= 0: the library's default. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "tinyasr.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static double peak_mb(void) {
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
#ifdef __APPLE__
    return r.ru_maxrss / 1048576.0;
#else
    return r.ru_maxrss / 1024.0;
#endif
}

static float *read_wav(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char h[12], c[8];
    short *pcm = NULL;
    *n = 0;
    if (fread(h, 1, 12, f) == 12) {
        while (fread(c, 1, 8, f) == 8) {
            unsigned len = c[4] | c[5] << 8 | c[6] << 16 | (unsigned)c[7] << 24;
            if (memcmp(c, "data", 4) == 0) {
                pcm = malloc(len);
                *n = fread(pcm, 2, len / 2, f);
                break;
            }
            fseek(f, len + (len & 1), SEEK_CUR);
        }
    }
    fclose(f);
    if (!pcm) return NULL;
    float *x = malloc(*n * sizeof *x), peak = 1e-6f;
    for (size_t i = 0; i < *n; i++) {
        x[i] = pcm[i] / 32768.0f;
        if (fabsf(x[i]) > peak) peak = fabsf(x[i]);
    }
    for (size_t i = 0; i < *n; i++) x[i] *= 0.5f / peak;
    free(pcm);
    return x;
}

int main(int argc, char **argv) {
    if (argc < 7) return fprintf(stderr, "usage: see the top of bench.c\n"), 2;
    int live = strncmp(argv[3], "live", 4) == 0, low = strcmp(argv[3], "live-low") == 0;
    float score = atof(argv[5]);
    const char *lang = argc > 7 ? argv[7] : "en";
    char err[512] = "", line[8192];
    double t = now();
    tinyasr_models *m = tinyasr_load_file(argv[1], argv[2], err, sizeof err);
    if (!m) return fprintf(stderr, "load: %s\n", err), 1;
    tinyasr_set_threads(m, atoi(argv[4]));
    fprintf(stderr, "version %u loadSeconds %.3f loadedPeakMb %.1f\n", tinyasr_version(), now() - t, peak_mb());
    FILE *clips = fopen(argv[6], "r");
    if (!clips) return fprintf(stderr, "no clip list\n"), 1;
    while (fgets(line, sizeof line, clips)) {
        line[strcspn(line, "\n")] = 0;
        char *id = line, *wav = strchr(id, '\t');
        if (!wav) continue;
        *wav++ = 0;
        char *ctx = strchr(wav, '\t');
        if (ctx) *ctx++ = 0;
        size_t n;
        float *x = read_wav(wav, &n);
        if (!x) return fprintf(stderr, "cannot read %s\n", wav), 1;
        printf("{\"id\":\"%s\",\"seconds\":%.3f,\"events\":[", id, n / 16000.0);
        const char *sep = "", *out;
        double worst = 0;
        t = now();
        if (live) {
            tinyasr_session *s = tinyasr_session_new(m, lang, NULL, 0, low, err, sizeof err);
            if (!s) return fprintf(stderr, "session: %s\n", err), 1;
            if (ctx && *ctx) tinyasr_session_set_context(s, ctx, NULL, NULL, score);
            for (size_t i = 0; i < n; i += 1600) {
                double p = now();
                out = tinyasr_session_push(s, x + i, n - i < 1600 ? n - i : 1600);
                p = now() - p;
                if (p > worst) worst = p;
                if (out && strcmp(out, "[]")) printf("%s{\"at\":%.1f,\"e\":%s}", sep, (i + 1600) / 16000.0, out), sep = ",";
            }
            double p = now();
            out = tinyasr_session_finish(s);
            printf("%s{\"at\":-1,\"e\":%s}],\"finishSeconds\":%.4f", sep, out ? out : "[]", now() - p);
            tinyasr_session_free(s);
        } else {
            tinyasr_file *f = tinyasr_file_new(m, lang, 0, err, sizeof err);
            if (!f) return fprintf(stderr, "file: %s\n", err), 1;
            if (ctx && *ctx) tinyasr_file_set_context(f, ctx, NULL, NULL, score);
            tinyasr_file_push(f, x, n);
            tinyasr_file_finish(f);
            while ((out = tinyasr_file_next(f))) printf("%s%s", sep, out), sep = ",";
            printf("]");
            tinyasr_file_free(f);
        }
        printf(",\"decodeSeconds\":%.4f,\"worstPushSeconds\":%.4f}\n", now() - t, worst);
        fflush(stdout);
        free(x);
    }
    fprintf(stderr, "peakMb %.1f\n", peak_mb());
    tinyasr_free(m);
    return 0;
}
