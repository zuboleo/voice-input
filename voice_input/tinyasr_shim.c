/* Thin C shim over upstream tinyasr (dkaraush/tinyasr, Apache-2.0).
 *
 * Built by voice_input/tinyasr_runtime.py into a shared library and loaded
 * with ctypes. Transcription uses the streaming session API and collects
 * final "commit" words, returning a malloc'd JSON array of texts,
 * e.g. ["Hello.", "World."].
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "tinyasr.h"

typedef tinyasr_models vi_handle;

void *vi_tinyasr_load(const char *asr_path, const char *vad_path, char *err, size_t err_len) {
    return tinyasr_load_file(asr_path, vad_path, err, err_len);
}

void vi_tinyasr_free(void *handle) {
    tinyasr_free((tinyasr_models *)handle);
}

uint32_t vi_tinyasr_lang_count(void *handle) {
    return tinyasr_lang_count((const tinyasr_models *)handle);
}

const char *vi_tinyasr_lang(void *handle, uint32_t i) {
    return tinyasr_lang((const tinyasr_models *)handle, i);
}

void vi_tinyasr_set_threads(void *handle, uint32_t n) {
    tinyasr_set_threads((tinyasr_models *)handle, n);
}

void vi_tinyasr_free_string(char *s) {
    free(s);
}

/* Parse one JSON string starting at *p (which points at the opening quote).
 * On success *p moves past the closing quote and a malloc'd UTF-8 copy is
 * returned; on failure NULL is returned. */
static char *parse_json_string(const char **p) {
    const char *s = *p;
    if (*s != '"') return NULL;
    s++;
    size_t cap = 32, len = 0;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    while (*s && *s != '"') {
        char c = *s++;
        if (c == '\\' && *s) {
            char e = *s++;
            switch (e) {
                case 'n': c = '\n'; break;
                case 't': c = '\t'; break;
                case 'r': c = '\r'; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'u': {
                    /* \uXXXX: decode only the common BMP range; surrogate
                     * pairs are emitted as '?' (rare in ASR text). */
                    unsigned cp = 0;
                    int ok = 1;
                    for (int k = 0; k < 4; k++) {
                        char h = *s++;
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                        else ok = 0;
                    }
                    if (!ok) { free(out); return NULL; }
                    if (cp < 0x80) {
                        if (len + 1 >= cap) { cap *= 2; out = (char *)realloc(out, cap); if (!out) return NULL; }
                        out[len++] = (char)cp;
                    } else if (cp < 0x800) {
                        if (len + 2 >= cap) { cap *= 2; out = (char *)realloc(out, cap); if (!out) return NULL; }
                        out[len++] = (char)(0xC0 | (cp >> 6));
                        out[len++] = (char)(0x80 | (cp & 0x3F));
                    } else {
                        if (len + 3 >= cap) { cap *= 2; out = (char *)realloc(out, cap); if (!out) return NULL; }
                        out[len++] = (char)(0xE0 | (cp >> 12));
                        out[len++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[len++] = (char)(0x80 | (cp & 0x3F));
                    }
                    continue;
                }
                default: break; /* \" \\ \/ etc.: keep the escaped char */
            }
        }
        if (len + 1 >= cap) { cap *= 2; out = (char *)realloc(out, cap); if (!out) return NULL; }
        out[len++] = c;
    }
    if (*s != '"') { free(out); return NULL; }
    s++;
    out[len] = '\0';
    *p = s;
    return out;
}

static void append_escaped(char **buf, size_t *len, size_t *cap, const char *text) {
    for (const unsigned char *s = (const unsigned char *)text; *s; s++) {
        char tmp[8];
        const char *piece;
        size_t plen;
        switch (*s) {
            case '"': piece = "\\\""; plen = 2; break;
            case '\\': piece = "\\\\"; plen = 2; break;
            case '\n': piece = "\\n"; plen = 2; break;
            case '\r': piece = "\\r"; plen = 2; break;
            case '\t': piece = "\\t"; plen = 2; break;
            default:
                if (*s < 0x20) {
                    snprintf(tmp, sizeof tmp, "\\u%04x", *s);
                    piece = tmp; plen = 6;
                } else {
                    tmp[0] = (char)*s; tmp[1] = '\0';
                    piece = tmp; plen = 1;
                }
        }
        if (*len + plen + 1 > *cap) {
            while (*len + plen + 1 > *cap) *cap *= 2;
            *buf = (char *)realloc(*buf, *cap);
            if (!*buf) return;
        }
        memcpy(*buf + *len, piece, plen);
        *len += plen;
    }
}

/* Collect "text" values from "commit" events only (partials are non-final). */
static void collect_commits(const char *json, char **buf, size_t *len, size_t *cap, int *first) {
    const char *p = json;
    int in_commit = 0;
    while (*p) {
        if (strncmp(p, "\"type\"", 6) == 0) {
            p += 6;
            while (*p && *p != ':') p++;
            if (*p) p++;
            while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
            char *val = parse_json_string(&p);
            if (!val) return;
            in_commit = strcmp(val, "commit") == 0;
            free(val);
            continue;
        }
        if (in_commit && strncmp(p, "\"text\"", 6) == 0) {
            p += 6;
            while (*p && *p != ':') p++;
            if (!*p) return;
            p++;
            while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
            char *text = parse_json_string(&p);
            if (!text) return;
            if (text[0] != '\0') {
                if (!*first) {
                    if (*len + 2 > *cap) { *cap *= 2; *buf = (char *)realloc(*buf, *cap); if (!*buf) { free(text); return; } }
                    (*buf)[(*len)++] = ',';
                    (*buf)[*len] = '\0';
                }
                *first = 0;
                if (*len + 2 > *cap) { *cap *= 2; *buf = (char *)realloc(*buf, *cap); if (!*buf) { free(text); return; } }
                (*buf)[(*len)++] = '"';
                (*buf)[*len] = '\0';
                append_escaped(buf, len, cap, text);
                if (*len + 2 > *cap) { *cap *= 2; *buf = (char *)realloc(*buf, *cap); if (!*buf) { free(text); return; } }
                (*buf)[(*len)++] = '"';
                (*buf)[*len] = '\0';
            }
            free(text);
            continue;
        }
        p++;
    }
}

char *vi_tinyasr_transcribe(void *handle, const char *lang, uint32_t beam,
                            const float *pcm, size_t n, char *err, size_t err_len) {
    tinyasr_session *s = tinyasr_session_new((const tinyasr_models *)handle, lang, NULL, beam, 0, err, err_len);
    if (!s) return NULL;
    size_t cap = 64, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) { tinyasr_session_free(s); return NULL; }
    buf[0] = '['; len = 1; buf[len] = '\0';
    int first = 1;
    size_t off = 0;
    while (off < n) {
        size_t chunk = n - off > 8000 ? 8000 : n - off;
        const char *json = tinyasr_session_push(s, pcm + off, chunk);
        off += chunk;
        if (json && *json) collect_commits(json, &buf, &len, &cap, &first);
    }
    const char *fin = tinyasr_session_finish(s);
    if (fin && *fin) collect_commits(fin, &buf, &len, &cap, &first);
    tinyasr_session_free(s);
    if (len + 2 > cap) { cap *= 2; buf = (char *)realloc(buf, cap); if (!buf) return NULL; }
    buf[len++] = ']';
    buf[len] = '\0';
    return buf;
}
