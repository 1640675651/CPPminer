#define _POSIX_C_SOURCE 200809L
#include "scan.h"
#include <yyjson.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define CONST64_PROFILE "pearl-int8-contig16-const64-v1"
#define SPARSE1_PROFILE "pearl-int8-contig16-sparse1-v1"

enum { FRAME_CAP = 16384, MAX_DIM = 1u << 24 };
typedef struct {
    uint32_t m, n;
} matrix_shape;
typedef struct {
    int fd;
    char input[FRAME_CAP];
    size_t used;
    assignment active;
    uint32_t hits;
} connection;
static int send_text(connection *c, const char *s) {
    size_t n = strlen(s);
    while (n) {
        ssize_t sent = send(c->fd, s, n, 0);
        if (sent < 0 && errno == EINTR)
            continue;
        if (sent <= 0)
            return -1;
        s += sent;
        n -= (size_t)sent;
    }
    return 0;
}
static int error_frame(connection *c, const char *code) {
    char text[100];
    snprintf(text, sizeof(text), "{\"type\":\"error\",\"code\":\"%s\"}\n", code);
    send_text(c, text);
    fprintf(stderr, "proxy protocol error: %s\n", code);
    return -1;
}
static int unique_keys(yyjson_val *value, unsigned depth) {
    if (depth > 64)
        return 0;
    size_t i, n;
    yyjson_val *key, *v;
    if (yyjson_is_obj(value)) {
        yyjson_obj_foreach(value, i, n, key, v) {
            if (yyjson_obj_getn(value, yyjson_get_str(key), yyjson_get_len(key)) != v ||
                !unique_keys(v, depth + 1))
                return 0;
        }
    } else if (yyjson_is_arr(value)) {
        yyjson_arr_foreach(value, i, n, v) if (!unique_keys(v, depth + 1)) return 0;
    }
    return 1;
}
/* 1 frame, 0 no complete frame yet, -1 error, -2 orderly EOF. */
static int receive_frame(connection *c, int wait, yyjson_doc **out) {
    *out = NULL;
    for (;;) {
        char *end = memchr(c->input, '\n', c->used);
        if (end) {
            size_t len = (size_t)(end - c->input) + 1;
            yyjson_doc *doc = yyjson_read(c->input, len, 0);
            c->used -= len;
            memmove(c->input, c->input + len, c->used);
            if (!doc || !yyjson_is_obj(yyjson_doc_get_root(doc)) ||
                !unique_keys(yyjson_doc_get_root(doc), 0)) {
                if (doc)
                    yyjson_doc_free(doc);
                return error_frame(c, "bad_frame");
            }
            *out = doc;
            return 1;
        }
        if (c->used == sizeof(c->input))
            return error_frame(c, "bad_frame");
        ssize_t n =
            recv(c->fd, c->input + c->used, sizeof(c->input) - c->used, wait ? 0 : MSG_DONTWAIT);
        if (n > 0) {
            c->used += (size_t)n;
            continue;
        }
        if (n == 0)
            return c->used ? error_frame(c, "bad_frame") : -2;
        if (errno == EINTR)
            continue;
        if (!wait && (errno == EAGAIN || errno == EWOULDBLOCK))
            return 0;
        return -1;
    }
}
static int string_is(yyjson_val *v, const char *text) {
    return yyjson_is_str(v) && yyjson_get_len(v) == strlen(text) &&
           !memcmp(yyjson_get_str(v), text, strlen(text));
}
static int field_is(yyjson_val *v, const char *name, const char *text) {
    return string_is(yyjson_obj_get(v, name), text);
}
static int nibble(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    return -1;
}
static int bytes_field(yyjson_val *v, const char *name, uint8_t *dst, size_t n) {
    yyjson_val *a = yyjson_obj_get(v, name);
    const char *s = yyjson_get_str(a);
    if (!s || yyjson_get_len(a) != n * 2)
        return -1;
    for (size_t j = 0; j < n; j++) {
        int x = nibble(s[j * 2]), y = nibble(s[j * 2 + 1]);
        if (x < 0 || y < 0)
            return -1;
        if (dst)
            dst[j] = (uint8_t)(x * 16 + y);
    }
    return 0;
}
static int u32(yyjson_val *v, const char *name, uint32_t *out) {
    yyjson_val *x = yyjson_obj_get(v, name);
    if (!yyjson_is_uint(x) || yyjson_get_uint(x) > UINT32_MAX)
        return -1;
    *out = (uint32_t)yyjson_get_uint(x);
    return 0;
}
/* 0 valid; 1 unsupported assignment; -1 malformed. */
static int read_work(yyjson_val *v, assignment *w) {
    yyjson_val *p = yyjson_obj_get(v, "params");
    uint32_t cert;
    if (bytes_field(v, "job", NULL, 16) || bytes_field(v, "attempt", NULL, 16) ||
        bytes_field(v, "work", NULL, 16) || u32(v, "first", &w->first) ||
        u32(v, "count", &w->count) || !yyjson_is_obj(p) || u32(p, "m", &w->m) ||
        u32(p, "n", &w->n) || u32(p, "cert", &cert) ||
        (w->profile == SG_SPARSE1 && bytes_field(p, "signal_seed", w->signal_seed, 8)) ||
        bytes_field(p, "a_noise", w->a_noise, 32) || bytes_field(p, "b_noise", w->b_noise, 32) ||
        bytes_field(p, "bound_be", w->bound_be, 32))
        return -1;
    memcpy(w->work, yyjson_get_str(yyjson_obj_get(v, "work")), 32);
    w->work[32] = 0;
    uint64_t end = (uint64_t)w->first + w->count;
    if (!w->count || !w->m || !w->n || w->m % 16 || w->n % 16 ||
        end > ((uint64_t)w->m / 16) * (w->n / 16) || end > (uint64_t)UINT32_MAX + 1)
        return -1;
    return cert != 3 || w->m > MAX_DIM || w->n > MAX_DIM || w->count > SG_MAX_UNITS;
}
static int poll_control(void *user) {
    connection *c = user;
    for (;;) {
        yyjson_doc *doc;
        int got = receive_frame(c, 0, &doc);
        if (got <= 0)
            return got < 0 ? -1 : 0;
        yyjson_val *v = yyjson_doc_get_root(doc);
        int result = 0;
        if (!field_is(v, "type", "cancel"))
            result = error_frame(c, "bad_state");
        else if (bytes_field(v, "work", NULL, 16))
            result = error_frame(c, "bad_frame");
        else if (field_is(v, "work", c->active.work))
            result = 1;
        yyjson_doc_free(doc);
        if (result)
            return result;
    }
}
static int emit_hit(void *user, uint32_t unit) {
    connection *c = user;
    char line[128];
    snprintf(line, sizeof(line), "{\"type\":\"hit\",\"work\":\"%s\",\"unit\":%u}\n", c->active.work,
             unit);
    c->hits++;
    return send_text(c, line);
}
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static int valid_shape(matrix_shape shape) {
    return shape.m && shape.n && shape.m <= MAX_DIM && shape.n <= MAX_DIM &&
           shape.m % 128 == 0 && shape.n % 128 == 0 &&
           (uint64_t)(shape.m / 16) * (shape.n / 16) <= UINT32_MAX;
}
static int serve(sg_engine *engine, int fd, matrix_shape requested, sg_profile offer) {
    connection c = {.fd = fd};
    matrix_shape negotiated = {0};
    char fields[48] = "";
    if (requested.m)
        snprintf(fields, sizeof(fields), ",\"m\":%u,\"n\":%u", requested.m, requested.n);
    const char *profiles = "\"" CONST64_PROFILE "\",\"" SPARSE1_PROFILE "\"";
    if (offer == SG_CONST64)
        profiles = "\"" CONST64_PROFILE "\"";
    else if (offer == SG_SPARSE1)
        profiles = "\"" SPARSE1_PROFILE "\"";
    char msg[256];
    snprintf(msg, sizeof(msg),
             "{\"type\":\"hello\",\"agent\":\"SG2002 "
             "NPU\",\"versions\":[1],\"profiles\":[%s],\"max_units\":%u%s}\n",
             profiles, SG_MAX_UNITS, fields);
    if (send_text(&c, msg))
        return -1;
    yyjson_doc *doc;
    if (receive_frame(&c, 1, &doc) != 1)
        return -1;
    yyjson_val *root = yyjson_doc_get_root(doc);
    uint32_t version;
    if (field_is(root, "profile", CONST64_PROFILE))
        c.active.profile = SG_CONST64;
    else if (field_is(root, "profile", SPARSE1_PROFILE))
        c.active.profile = SG_SPARSE1;
    int welcome = field_is(root, "type", "welcome") && !u32(root, "version", &version) &&
                  version == 1 && c.active.profile != SG_ANY &&
                  (offer == SG_ANY || offer == c.active.profile);
    if (field_is(root, "type", "error")) {
        const char *code = yyjson_get_str(yyjson_obj_get(root, "code"));
        const char *detail = yyjson_get_str(yyjson_obj_get(root, "detail"));
        fprintf(stderr, "proxy rejected hello: %.80s %.200s\n", code ? code : "", detail ? detail : "");
        yyjson_doc_free(doc);
        return -1;
    }
    int check_shape = requested.m || yyjson_obj_get(root, "m") || yyjson_obj_get(root, "n");
    if (welcome && check_shape &&
        (u32(root, "m", &negotiated.m) || u32(root, "n", &negotiated.n) ||
         !valid_shape(negotiated) || (requested.m &&
         (requested.m != negotiated.m || requested.n != negotiated.n)))) {
        yyjson_doc_free(doc);
        return error_frame(&c, "bad_shape");
    }
    yyjson_doc_free(doc);
    if (!welcome)
        return error_frame(&c, "no_match");
    fprintf(stderr, "proxy profile: %s\n",
            c.active.profile == SG_CONST64 ? CONST64_PROFILE : SPARSE1_PROFILE);
    if (negotiated.m)
        fprintf(stderr, "proxy matrix: %u x %u\n", negotiated.m, negotiated.n);
    for (;;) {
        int got = receive_frame(&c, 1, &doc);
        if (got == -2)
            return 0;
        if (got != 1)
            return -1;
        root = yyjson_doc_get_root(doc);
        if (field_is(root, "type", "cancel")) {
            int valid = bytes_field(root, "work", NULL, 16) == 0;
            yyjson_doc_free(doc);
            if (!valid)
                return error_frame(&c, "bad_frame");
            continue;
        }
        if (!field_is(root, "type", "work")) {
            yyjson_doc_free(doc);
            return error_frame(&c, "bad_state");
        }
        int supported = read_work(root, &c.active);
        yyjson_doc_free(doc);
        if (supported < 0)
            return error_frame(&c, "bad_frame");
        if (negotiated.m && (c.active.m != negotiated.m || c.active.n != negotiated.n))
            return error_frame(&c, "bad_shape");
        const char *status = "unsupported";
        uint32_t prefix = 0;
        c.hits = 0;
        double t = seconds();
        if (!supported) {
            int rc = sg_scan(engine, &c.active, poll_control, emit_hit, &c, &prefix);
            if (rc == -1)
                return -1;
            status = rc == 1 ? "cancelled" : rc == 0 ? "complete" : "failed";
        }
        snprintf(msg, sizeof(msg),
                 "{\"type\":\"done\",\"work\":\"%s\",\"status\":\"%s\",\"prefix\":%u}\n",
                 c.active.work, status, prefix);
        if (send_text(&c, msg))
            return -1;
        fprintf(stderr, "work=%s first=%u count=%u status=%s prefix=%u hits=%u elapsed_ms=%.3f\n",
                c.active.work, c.active.first, c.active.count, status, prefix, c.hits,
                (seconds() - t) * 1000);
    }
}
static int dial(const char *host, const char *port) {
    struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM}, *addresses;
    int err = getaddrinfo(host, port, &hints, &addresses);
    if (err) {
        fprintf(stderr, "resolve: %s\n", gai_strerror(err));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *a = addresses; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0)
            continue;
        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0) {
            int rc = connect(fd, a->ai_addr, a->ai_addrlen);
            if (rc != 0 && errno == EINPROGRESS) {
                struct pollfd pending = {.fd = fd, .events = POLLOUT};
                int ready;
                do {
                    ready = poll(&pending, 1, 5000);
                } while (ready < 0 && errno == EINTR);
                if (ready > 0) {
                    int result = 0;
                    socklen_t size = sizeof(result);
                    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &result, &size) == 0) {
                        if (!result)
                            rc = 0;
                        else
                            errno = result;
                    }
                } else if (!ready)
                    errno = ETIMEDOUT;
            }
            if (rc == 0 && fcntl(fd, F_SETFL, flags) == 0)
                break;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(addresses);
    return fd;
}
static int parse_options(int argc, char **argv, matrix_shape *shape, int *once, sg_profile *offer) {
    if (argc < 3)
        return -1;
    int profile_seen = 0;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--one-session") && !*once) {
            *once = 1;
            continue;
        }
        if (!strcmp(argv[i], "--proxy-profile")) {
            if (profile_seen || ++i == argc)
                return -1;
            profile_seen = 1;
            if (!strcmp(argv[i], "const64"))
                *offer = SG_CONST64;
            else if (!strcmp(argv[i], "sparse1"))
                *offer = SG_SPARSE1;
            else if (strcmp(argv[i], "any"))
                return -1;
            continue;
        }
        uint32_t *dim;
        if (!strcmp(argv[i], "--m"))
            dim = &shape->m;
        else if (!strcmp(argv[i], "--n"))
            dim = &shape->n;
        else
            return -1;
        if (*dim || ++i == argc || argv[i][0] < '0' || argv[i][0] > '9')
            return -1;
        char *end;
        errno = 0;
        unsigned long value = strtoul(argv[i], &end, 10);
        if (errno || *end || !value || value > MAX_DIM)
            return -1;
        *dim = (uint32_t)value;
    }
    return (shape->m || shape->n) && !valid_shape(*shape) ? -1 : 0;
}
int main(int argc, char **argv) {
    matrix_shape requested = {0};
    int once = 0;
    sg_profile offer = SG_ANY;
    if (parse_options(argc, argv, &requested, &once, &offer)) {
        fputs("usage: sg2002-worker HOST PORT [--m ROWS --n COLS] "
              "[--proxy-profile any|const64|sparse1] [--one-session]\n", stderr);
        return 2;
    }
    signal(SIGPIPE, SIG_IGN);
    sg_engine *engine = sg_open();
    if (!engine) {
        fputs("could not initialize the SG2002 NPU\n", stderr);
        return 1;
    }
    int rc;
    do {
        int fd = dial(argv[1], argv[2]);
        if (fd < 0) {
            perror("connect");
            rc = -1;
        } else {
            rc = serve(engine, fd, requested, offer);
            close(fd);
        }
        if (once)
            break;
        sleep(1);
    } while (1);
    sg_close(engine);
    return rc ? 1 : 0;
}
