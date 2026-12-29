/* λM with a pure binary program format. Standalone C11, no trained data in this file.
 * cc -std=c11 -O2 -ffp-contract=off lambda-b.c -lm -o lambda-b
 *
 * Derived from λM (https://github.com/Gabfuwak/lambda-m), Copyright (c) 2026
 * Lambda M contributors. SPDX-License-Identifier: LicenseRef-MITNC-1.1
 * The lambda calculus evaluator is theirs; the program format, features and
 * weight code are new. See LICENSE.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* Size in bytes of the program consisting of M alone; fixes the width of M's
 * weights. Programs are only valid for the BYTES they were trained with. */
#ifndef BYTES
#define BYTES 19
#endif

enum {
    SIDE = 28, PIXELS = SIDE * SIDE,
    GRID = 5, TURNS = 8, EDGES = GRID * GRID * TURNS,     /* edge histogram */
    ROOMS = 3, KINDS = 16, OPEN = ROOMS * ROOMS * 11,     /* enclosure histogram */
    RAW = EDGES + OPEN,
    DIRS = 22, CODES = DIRS / 2,                          /* two directions per code */
    PAYLOAD = 8 * BYTES - 3                               /* bits after the tag of M */
};
static unsigned char image[PIXELS];

static uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15u;
    x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9u;
    x = (x ^ x >> 27) * 0x94d049bb133111ebu;
    return x ^ x >> 31;
}

/* ---- Raw features: where edges point, and where the background is enclosed ---- */

static float tent(float x) { return fmaxf(1 - fabsf(x), 0); }

static void raw_features(const unsigned char *p, float *out) {
    float mass = 0, mx = 0, my = 0, xx = 0, xy = 0, yy = 0;
    for (int i = 0; i < PIXELS; ++i) {
        float x = i % SIDE, y = i / SIDE, v = p[i];
        mass += v; mx += v * x; my += v * y;
        xx += v * (x * x); xy += v * (x * y); yy += v * (y * y);
    }
    mass = fmaxf(mass, 1);
    float cx = mx / mass, cy = my / mass;
    float vy = fmaxf(yy / mass - cy * cy, 1);
    float slope = (xy / mass - cx * cy) / vy;
    float sx = sqrtf(fmaxf(xx / mass - cx * cx - slope * slope * vy, 5)), sy = sqrtf(vy);
    memset(out, 0, RAW * sizeof *out);

    /* Gradient directions on a slant- and size-corrected 5 x 5 grid. */
    float total = 1e-9f;
    for (int y = 1; y < SIDE - 1; ++y) for (int x = 1; x < SIDE - 1; ++x) {
        int i = y * SIDE + x;
        float dx = p[i + 1] - p[i - 1], dy = p[i + SIDE] - p[i - SIDE];
        if (dx == 0 && dy == 0) continue;
        float gx = dx * sx, gy = (dy + slope * dx) * sy, size = sqrtf(gx * gx + gy * gy);
        float turn = atan2f(gy, gx) * (TURNS / 6.28318531f);
        if (turn < 0) turn += TURNS;
        int t = (int)turn;
        float part = turn - t;
        float v = (y - cy) / sy, u = (x - cx - slope * (y - cy)) / sx;
        for (int j = 0; j < GRID; ++j) for (int k = 0; k < GRID; ++k) {
            float w = tent(v / 0.7f - (j - 2)) * tent(u / 0.7f - (k - 2)) * size;
            float *h = out + (j * GRID + k) * TURNS;
            h[t % TURNS] += w * (1 - part);
            h[(t + 1) % TURNS] += w * part;
            total += w;
        }
    }
    for (int i = 0; i < EDGES; ++i) out[i] = sqrtf(out[i] / total);

    /* Background points by which of the rays left, right, up, down meet ink. */
    float ink[SIDE][SIDE], hit[4][SIDE][SIDE] = {{{0}}};
    for (int j = 0; j < SIDE; ++j) for (int i = 0; i < SIDE; ++i) {
        float v = (j - 13.5f) * 0.2f, u = (i - 13.5f) * 0.2f;
        float y = cy + v * sy, x = cx + slope * v * sy + u * sx, sum = 0;
        int x0 = (int)floorf(x), y0 = (int)floorf(y);
        float a = x - x0, b = y - y0;
        for (int q = 0; q < 4; ++q) {
            int c = x0 + (q & 1), r = y0 + (q >> 1);
            if (c >= 0 && c < SIDE && r >= 0 && r < SIDE)
                sum += p[r * SIDE + c] * (q & 1 ? a : 1 - a) * (q >> 1 ? b : 1 - b);
        }
        ink[j][i] = fminf(1, sum / 200);
    }
    for (int j = 0; j < SIDE; ++j) for (int i = 1; i < SIDE; ++i) {
        int k = SIDE - 1 - i;
        hit[0][j][i] = fmaxf(hit[0][j][i - 1], ink[j][i - 1]);
        hit[1][j][k] = fmaxf(hit[1][j][k + 1], ink[j][k + 1]);
        hit[2][i][j] = fmaxf(hit[2][i - 1][j], ink[i - 1][j]);
        hit[3][k][j] = fmaxf(hit[3][k + 1][j], ink[k + 1][j]);
    }
    total = 1e-3f;
    for (int j = 0; j < SIDE; ++j) for (int i = 0; i < SIDE; ++i) {
        float *h = out + EDGES;
        for (int r = 0; r < ROOMS; ++r) for (int c = 0; c < ROOMS; ++c) {
            float w = tent((j - 13.5f) * 0.2f - (r - 1)) * tent((i - 13.5f) * 0.2f - (c - 1));
            for (int kind = 0; kind < KINDS; ++kind) {
                int sides = (kind & 1) + (kind >> 1 & 1) + (kind >> 2 & 1) + (kind >> 3);
                if (sides < 2) continue;
                float share = w * (1 - ink[j][i]);
                for (int d = 0; d < 4; ++d)
                    share *= kind >> d & 1 ? hit[d][j][i] : 1 - hit[d][j][i];
                *h++ += share;
                total += share;
            }
        }
    }
    for (int i = EDGES; i < RAW; ++i) out[i] = sqrtf(out[i] / total);
}

/* ---- Generic handwriting: which feature directions matter is estimated from
 * random pen strokes that this file draws itself, never from digits. ---- */

enum { STROKES = 3000, POINTS = 7, ROUNDS = 100 };
static double center[RAW], axis[DIRS][RAW];

static double uniform(void) {
    static uint64_t state = 1;
    double u = (double)(mix(state += 0x9e3779b97f4a7c15u) >> 11) * 0x1p-53;
    return u;
}

static void scribble(unsigned char *p) {
    float x[POINTS], y[POINTS], near[PIXELS];
    for (int i = 0; i < PIXELS; ++i) near[i] = 1e4f;
    for (int i = 0; i < POINTS; ++i) {
        x[i] = (float)(14 + (uniform() - 0.5) * 10);
        y[i] = (float)(5 + 18.0 * i / (POINTS - 1) + (uniform() - 0.5) * 16);
    }
    /* Half of the scribbles lift the pen for one segment. */
    int lift = uniform() < 0.5 ? 1 + (int)(uniform() * (POINTS - 2)) : -1;
    for (int i = 0; i < POINTS - 1; ++i) {
        if (i == lift) continue;
        int a = i ? i - 1 : 0, b = i + 2 < POINTS ? i + 2 : POINTS - 1;
        for (int t = 0; t < 16; ++t) {
            float u = t / 15.0f, w[4] = {
                (-u + 2 * u * u - u * u * u) / 2, (2 - 5 * u * u + 3 * u * u * u) / 2,
                (u + 4 * u * u - 3 * u * u * u) / 2, (u * u * u - u * u) / 2};
            float px = w[0] * x[a] + w[1] * x[i] + w[2] * x[i + 1] + w[3] * x[b];
            float py = w[0] * y[a] + w[1] * y[i] + w[2] * y[i + 1] + w[3] * y[b];
            for (int k = 0; k < PIXELS; ++k) {
                float ex = k % SIDE - px, ey = k / SIDE - py;
                near[k] = fminf(near[k], ex * ex + ey * ey);
            }
        }
    }
    for (int i = 0; i < PIXELS; ++i)
        p[i] = (unsigned char)(255 * fminf(1, fmaxf(0, 2.3f - sqrtf(near[i]))));
}

/* Mean and leading principal axes of the scribbles, by orthogonal iteration. */
static void imagine(void) {
    static float sample[STROKES][RAW];
    static double cov[RAW][RAW], next[DIRS][RAW];
    unsigned char p[PIXELS];
    for (int s = 0; s < STROKES; ++s) {
        scribble(p);
        raw_features(p, sample[s]);
        for (int i = 0; i < RAW; ++i) center[i] += sample[s][i] / STROKES;
    }
    for (int s = 0; s < STROKES; ++s) {
        double d[RAW];
        for (int i = 0; i < RAW; ++i) d[i] = sample[s][i] - center[i];
        for (int i = 0; i < RAW; ++i) for (int j = 0; j < RAW; ++j) cov[i][j] += d[i] * d[j];
    }
    for (int a = 0; a < DIRS; ++a) for (int i = 0; i < RAW; ++i) axis[a][i] = uniform() - 0.5;
    for (int round = 0; round < ROUNDS; ++round) {
        for (int a = 0; a < DIRS; ++a) {
            double *n = next[a], norm = 0;
            memset(n, 0, sizeof next[a]);
            for (int i = 0; i < RAW; ++i) for (int j = 0; j < RAW; ++j) n[j] += axis[a][i] * cov[i][j];
            for (int twice = 0; twice < 2; ++twice) for (int b = 0; b < a; ++b) {
                double dot = 0;
                for (int i = 0; i < RAW; ++i) dot += n[i] * next[b][i];
                for (int i = 0; i < RAW; ++i) n[i] -= dot * next[b][i];
            }
            for (int i = 0; i < RAW; ++i) norm += n[i] * n[i];
            for (int i = 0; i < RAW; ++i) n[i] /= sqrt(norm);
        }
        memcpy(axis, next, sizeof axis);
    }
}

/* Coordinates along the axes, ordered so that code j reads axes j and 21 - j:
 * every code pairs a strong direction with a weak one. */
static void features(const unsigned char *p, float *out) {
    float raw[RAW];
    raw_features(p, raw);
    for (int d = 0; d < DIRS; ++d) {
        int a = d % 2 ? DIRS - 1 - d / 2 : d / 2;
        double sum = 0;
        for (int i = 0; i < RAW; ++i) sum += (raw[i] - center[i]) * axis[a][i];
        out[d] = (float)sum;
    }
}

/* ---- Weights: each code names one of CHOICES pseudo-random 2 x 10 matrices ---- */

static uint32_t choices(void) { return (uint32_t)floor(pow(2, (double)PAYLOAD / CODES)); }

static void expand(int j, uint32_t code, double w[2][10]) {
    double size = 0;
    for (int d = 0; d < 2; ++d) {
        double mean = 0;
        for (int k = 0; k < 10; ++k) {
            uint64_t h = mix(mix(mix((uint64_t)j) + code) + (uint64_t)(d * 10 + k)), g = mix(h);
            w[d][k] = sqrt(-2 * log((double)(h >> 11) * 0x1p-53 + 1e-18))
                    * cos(6.283185307179586 * (double)(g >> 11) * 0x1p-53);
            mean += w[d][k] / 10;
        }
        for (int k = 0; k < 10; ++k) { w[d][k] -= mean; size += w[d][k] * w[d][k]; }
    }
    for (int d = 0; d < 2; ++d) for (int k = 0; k < 10; ++k) w[d][k] /= sqrt(size);
}

static int predict(const uint32_t *code) {
    static int ready;
    if (!ready) { imagine(); ready = 1; }
    float x[DIRS];
    double score[10] = {0}, w[2][10];
    features(image, x);
    for (int j = 0; j < CODES; ++j) {
        expand(j, code[j], w);
        for (int k = 0; k < 10; ++k) score[k] += x[2 * j] * w[0][k] + x[2 * j + 1] * w[1][k];
    }
    int best = 0;
    for (int k = 1; k < 10; ++k) if (score[k] > score[best]) best = k;
    return best;
}

/* ---- Lambda calculus ---- */

/* Only indices, never pointers into nodes, survive an allocation. Slot zero
 * represents the image as a term, and nil as a stack or environment. */
typedef size_t Id;
typedef enum { IMAGE, VAR, LAM, APP, MODEL, LEVEL, LINK } Tag;
typedef struct {
    Tag tag;
    union {
        struct { Id a, b, next; };
        uint32_t code[CODES];
    };
} Node;
static Node *nodes;
static size_t used, capacity;

static Id add(Tag tag, Id a, Id b, Id next) {
    if (used == capacity) {
        if (capacity > SIZE_MAX / sizeof(Node) / 2) exit(EXIT_FAILURE);
        capacity = capacity ? 2 * capacity : 64;
        Node *new_nodes = realloc(nodes, capacity * sizeof(Node));
        if (!new_nodes) exit(EXIT_FAILURE);
        nodes = new_nodes;
    }
    nodes[used] = (Node){.tag = tag, .a = a, .b = b, .next = next};
    return used++;
}

static int bits_left, buffer;

static int bit(FILE *file) {
    if (!bits_left) {
        if ((buffer = fgetc(file)) == EOF) exit(EXIT_FAILURE);
        bits_left = 8;
    }
    return buffer >> --bits_left & 1;
}

/* 00 t: abstraction.  010 f t: application.  011 weights: M.
 * 1^(n+1) 0: variable with de Bruijn index n. */
static Id parse(FILE *file, size_t depth) {
    if (bit(file)) {
        size_t i = 0;
        while (bit(file)) if (++i >= depth) exit(EXIT_FAILURE);
        if (i >= depth) exit(EXIT_FAILURE);
        return add(VAR, i, 0, 0);
    }
    if (!bit(file)) return add(LAM, parse(file, depth + 1), 0, 0);
    if (!bit(file)) {
        Id f = parse(file, depth);
        return add(APP, f, parse(file, depth), 0);
    }
    /* The weights are one PAYLOAD-bit number, written in base CHOICES. */
    unsigned char big[PAYLOAD];
    for (int i = 0; i < PAYLOAD; ++i) big[i] = (unsigned char)bit(file);
    Id t = add(MODEL, 0, 0, 0);
    uint32_t base = choices();
    for (int j = CODES - 1; j >= 0; --j) {
        uint64_t rest = 0;
        for (int i = 0; i < PAYLOAD; ++i) {
            rest = rest * 2 + big[i];
            big[i] = rest >= base;
            if (big[i]) rest -= base;
        }
        nodes[t].code[j] = (uint32_t)rest;
    }
    return t;
}

static Id church(int n) {
    Id f = add(VAR, 1, 0, 0);
    Id t = add(VAR, 0, 0, 0);
    while (n--) t = add(APP, f, t, 0);
    return add(LAM, add(LAM, t, 0, 0), 0, 0);
}

/* Krivine machine. A LINK holds a suspended (term, environment) and a tail.
 * Readback uses absolute levels to avoid capture beneath fresh binders. */
static Id eval(Id t, Id env, size_t depth) {
    Id stack = 0;
    for (;;) {
        switch (nodes[t].tag) {
        case APP:
            stack = add(LINK, nodes[t].b, env, stack);
            t = nodes[t].a;
            break;
        case VAR:
            for (Id i = nodes[t].a; i; --i) env = nodes[env].next;
            t = nodes[env].a;
            env = nodes[env].b;
            break;
        case LAM:
            t = nodes[t].a;
            if (!stack) {
                Id v = add(LEVEL, depth, 0, 0);
                env = add(LINK, v, 0, env);
                return add(LAM, eval(t, env, depth + 1), 0, 0);
            }
            env = add(LINK, nodes[stack].a, nodes[stack].b, env);
            stack = nodes[stack].next;
            break;
        case LINK:
            abort(); /* links never occur in term position */
        default:
            if (nodes[t].tag == LEVEL) t = add(VAR, depth - 1 - nodes[t].a, 0, 0);
            for (;;) {
                if (!stack) return t;
                Id arg = eval(nodes[stack].a, nodes[stack].b, depth);
                stack = nodes[stack].next;
                if (nodes[t].tag == MODEL && arg == 0) {
                    t = church(predict(nodes[t].code));
                    env = 0;
                    break; /* resume with the remaining arguments */
                }
                t = add(APP, t, arg, 0);
            }
        }
    }
}

static void show(Id t) {
    switch (nodes[t].tag) {
    case VAR:
        for (Id i = nodes[t].a / 10; i; --i) putchar('+');
        putchar('0' + (int)(nodes[t].a % 10));
        break;
    case LAM: putchar('\\'); show(nodes[t].a); break;
    case APP: putchar('@'); show(nodes[t].a); show(nodes[t].b); break;
    case MODEL: fputs("<classifier>", stdout); break;
    case IMAGE: fputs("<image>", stdout); break;
    default: abort();
    }
}

static int numeral(Id t) {
    for (int i = 0; i < 2; ++i) {
        if (nodes[t].tag != LAM) return 0;
        t = nodes[t].a;
    }
    size_t n = 0;
    while (nodes[t].tag == APP) {
        Id f = nodes[t].a;
        if (nodes[f].tag != VAR || nodes[f].a != 1) return 0;
        t = nodes[t].b;
        ++n;
    }
    if (nodes[t].tag != VAR || nodes[t].a != 0) return 0;
    printf("%zu", n);
    return 1;
}

int main(int argc, char **argv) {
    int i = 1;
    int raw = i < argc && !strcmp(argv[i], "--term");
    i += raw;
    int batch = i < argc && !strcmp(argv[i], "--batch");
    i += batch;
    if (argc - i != 1 && (batch || argc - i != 2)) return EXIT_FAILURE;
    FILE *program = fopen(argv[i++], "rb");
    if (!program) return EXIT_FAILURE;
    add(IMAGE, 0, 0, 0);
    Id root = parse(program, 0);
    /* Only the zero padding of the last byte may follow the term. */
    while (bits_left) if (bit(program)) return EXIT_FAILURE;
    if (fgetc(program) != EOF || ferror(program) || fclose(program)) return EXIT_FAILURE;
    FILE *input = NULL;
    if (batch || i < argc) {
        input = batch || !strcmp(argv[i], "-") ? stdin : fopen(argv[i], "rb");
        if (!input) return EXIT_FAILURE;
        root = add(APP, root, 0, 0);
    }
    do {
        if (input) {
            size_t n = fread(image, 1, PIXELS, input);
            if (batch && !n && !ferror(input)) break;
            if (n != PIXELS || (!batch && fgetc(input) != EOF) || ferror(input))
                return EXIT_FAILURE;
        }
        used = root + 1; /* discard the previous frame's scratch nodes */
        Id result = eval(root, 0, 0);
        if (raw || !numeral(result)) show(result);
        putchar('\n');
        if (ferror(stdout)) return EXIT_FAILURE;
    } while (batch);
    free(nodes);
    return fflush(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
