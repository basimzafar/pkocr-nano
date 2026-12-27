// Language helper: counts of character runs and words from our own text, and a CTC beam search that uses them.
// Compiled on first use by pkocr/langhelp.py. Text is in visual order, one byte per character (class index
// from the codec, 1..255), lines separated by 0 and padded with a space on each side.
// Builds with g++ (Linux, MinGW), clang++ (macOS) and Microsoft's cl (Windows).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <atomic>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#define API extern "C" __declspec(dllexport)
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define API extern "C"
#endif
#if defined(__GLIBCXX__) && defined(_OPENMP)  // GNU's parallel sort: only speeds up building the helper
#include <parallel/algorithm>
#define SORT(a, b) __gnu_parallel::sort(a, b)
#else
#define SORT(a, b) std::sort(a, b)
#endif
#include <unordered_map>
#include <vector>
typedef uint64_t u64; typedef uint32_t u32; typedef uint8_t u8;

// A whole file mapped into memory, read only.
struct Mapped {
    const u8* data = nullptr; u64 size = 0;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
#endif
};
static bool map_file(const char* path, Mapped& m) {  // path: UTF-8
#ifdef _WIN32
    wchar_t wide[4096];
    if (!MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, 4096)) return false;
    m.file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (m.file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER n; if (!GetFileSizeEx(m.file, &n) || n.QuadPart == 0) { CloseHandle(m.file); return false; }
    m.size = (u64)n.QuadPart;
    m.map = CreateFileMappingW(m.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m.map) { CloseHandle(m.file); return false; }
    m.data = (const u8*)MapViewOfFile(m.map, FILE_MAP_READ, 0, 0, 0);
    if (!m.data) { CloseHandle(m.map); CloseHandle(m.file); return false; }
    return true;
#else
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size == 0) { if (fd >= 0) close(fd); return false; }
    void* d = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0); close(fd);
    if (d == MAP_FAILED) return false;
    m.data = (const u8*)d; m.size = st.st_size; return true;
#endif
}
static void unmap_file(Mapped& m) {
    if (!m.data) return;
#ifdef _WIN32
    UnmapViewOfFile(m.data); CloseHandle(m.map); CloseHandle(m.file);
#else
    munmap((void*)m.data, m.size);
#endif
    m.data = nullptr;
}
static u64 file_pos(FILE* f) {
#ifdef _WIN32
    return (u64)_ftelli64(f);
#else
    return (u64)ftello(f);
#endif
}

static const int ORDER = 8;            // characters per run: 8 bytes fit one 64-bit key exactly
static const int TABLES = ORDER + 2;   // [0..7] runs of 1..8 characters, [8] words, [9] word pairs
struct Entry { u64 key; u32 count, types; };
struct Header { u64 magic, chars, words, vocab, size[TABLES], offset[TABLES]; };
static const u64 MAGIC = 0x314d4c524b50ULL;

static inline u64 mix(u64 x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; return x ^ (x >> 33); }
static inline u64 word_step(u64 h, u8 c) { return (h ^ c) * 0x100000001b3ULL; }
static const u64 WORD0 = 0xcbf29ce484222325ULL;
static inline u64 pair_key(u64 a, u64 b) { return mix(a) * 3 + b; }

static void write_table(FILE* f, Header& h, int t, const std::vector<Entry>& es) {
    u64 cap = 16; while (cap * 0.65 < es.size()) cap = cap + cap / 4 + 1;
    std::vector<Entry> tab(cap, Entry{0, 0, 0});
    for (auto& e : es) { u64 i = mix(e.key) % cap; while (tab[i].count) i = i + 1 == cap ? 0 : i + 1; tab[i] = e; }
    h.size[t] = cap; h.offset[t] = file_pos(f);
    fwrite(tab.data(), sizeof(Entry), cap, f);
}

API int lh_build(const char* text_path, const char* out_path, const int* min_count, int min_word, int min_pair,
                        void (*tick)(int, int)) {
    Mapped text; if (!map_file(text_path, text)) return 1;
    const u8* s = text.data; u64 n = text.size;
    u8 space = s[0];
    FILE* f = fopen(out_path, "wb"); if (!f) return 2;
    Header h; memset(&h, 0, sizeof h); h.magic = MAGIC; fwrite(&h, sizeof h, 1, f);
    std::vector<std::pair<u64, u32>> ctx, next;  // (context, distinct characters seen after it)
    for (int o = ORDER; o >= 1; o--) {
        std::vector<u64> keys; keys.reserve(n);
        u64 k = 0, mask = o == 8 ? ~0ULL : (1ULL << (8 * o)) - 1; int have = 0;
        for (u64 i = 0; i < n; i++) {
            if (!s[i]) { have = 0; k = 0; continue; }
            k = ((k << 8) | s[i]) & mask; if (++have >= o) keys.push_back(k);
        }
        if (o == 1) h.chars = keys.size();
        SORT(keys.begin(), keys.end());
        std::vector<Entry> es; next.clear(); size_t c = 0;
        for (u64 i = 0; i < keys.size();) {
            u64 j = i; while (j < keys.size() && keys[j] == keys[i]) j++;
            u64 up = keys[i] >> 8;
            if (o > 1) { if (next.empty() || next.back().first != up) next.push_back({up, 1}); else next.back().second++; }
            if (j - i >= (u64)min_count[o - 1]) {
                while (c < ctx.size() && ctx[c].first < keys[i]) c++;
                es.push_back({keys[i], (u32)(j - i), c < ctx.size() && ctx[c].first == keys[i] ? ctx[c].second : 0});
            }
            i = j;
        }
        std::vector<u64>().swap(keys); ctx.swap(next);
        write_table(f, h, o - 1, es);
        tick(ORDER - o + 1, ORDER + 1);
    }
    {
        std::vector<std::pair<u64, u64>> ps; std::vector<u64> ws; u64 w = WORD0, prev = 0;
        for (u64 i = 0; i < n; i++) {
            if (s[i] && s[i] != space) { w = word_step(w, s[i]); continue; }
            if (w != WORD0) { ws.push_back(w); ps.push_back({prev, w}); prev = w; w = WORD0; }
            if (!s[i]) prev = 0;
        }
        h.words = ws.size();
        SORT(ws.begin(), ws.end()); SORT(ps.begin(), ps.end());
        std::vector<Entry> es; std::vector<std::pair<u64, u32>> follow;
        for (u64 i = 0; i < ps.size();) {
            u64 j = i; while (j < ps.size() && ps[j] == ps[i]) j++;
            if (follow.empty() || follow.back().first != ps[i].first) follow.push_back({ps[i].first, 1}); else follow.back().second++;
            if (ps[i].first && j - i >= (u64)min_pair) es.push_back({pair_key(ps[i].first, ps[i].second), (u32)(j - i), 0});
            i = j;
        }
        std::vector<std::pair<u64, u64>>().swap(ps);
        write_table(f, h, 9, es); es.clear(); size_t c = 0;
        for (u64 i = 0; i < ws.size();) {
            u64 j = i; while (j < ws.size() && ws[j] == ws[i]) j++;
            h.vocab++;
            if (j - i >= (u64)min_word) {
                while (c < follow.size() && follow[c].first < ws[i]) c++;
                es.push_back({ws[i], (u32)(j - i), c < follow.size() && follow[c].first == ws[i] ? follow[c].second : 0});
            }
            i = j;
        }
        write_table(f, h, 8, es);
        tick(ORDER + 1, ORDER + 1);
    }
    rewind(f); fwrite(&h, sizeof h, 1, f);
    int bad = ferror(f); fclose(f); unmap_file(text); return bad ? 3 : 0;
}

struct LM {
    Header h; Mapped file; const u8* base; int space;
    const Entry* find(int t, u64 key) const {
        const Entry* tab = (const Entry*)(base + h.offset[t]); u64 cap = h.size[t], i = mix(key) % cap;
        while (tab[i].count) { if (tab[i].key == key) return &tab[i]; i = i + 1 == cap ? 0 : i + 1; }
        return nullptr;
    }
    // log P(c | last characters), Witten-Bell: each longer run is trusted as far as it was seen with few followers.
    float chr(u64 hist, int have, int c) const {
        const Entry* e = find(0, c);
        double p = ((e ? e->count : 0) + 0.5) / (h.chars + 128.0);
        for (int o = 1; o < ORDER && o <= have; o++) {
            u64 ctx = hist & ((1ULL << (8 * o)) - 1);
            const Entry* x = find(o - 1, ctx); if (!x || !x->types) break;
            const Entry* y = find(o, (ctx << 8) | c);
            p = ((y ? y->count : 0) + x->types * p) / ((double)x->count + x->types);
        }
        return (float)std::log(p);
    }
    float word(u64 prev, u64 w) const {
        const Entry* e = find(8, w);
        double p = (e ? e->count : 0.3) / (double)(h.words + h.vocab);
        if (prev) { const Entry* x = find(8, prev);
            if (x && x->types) { const Entry* y = find(9, pair_key(prev, w));
                p = ((y ? y->count : 0) + x->types * p) / ((double)x->count + x->types); } }
        return (float)std::log(p);
    }
};

API void* lh_open(const char* path, int space) {
    LM* lm = new LM; lm->space = space;
    if (!map_file(path, lm->file) || lm->file.size < sizeof(Header)) { unmap_file(lm->file); delete lm; return nullptr; }
    lm->base = lm->file.data; memcpy(&lm->h, lm->base, sizeof(Header));
    if (lm->h.magic != MAGIC) { unmap_file(lm->file); delete lm; return nullptr; }
    return lm;
}
API void lh_close(void* p) { LM* lm = (LM*)p; unmap_file(lm->file); delete lm; }
API float lh_text_score(void* p, const u8* s, int n) {  // mean log P per character, for tests
    LM* lm = (LM*)p; u64 hist = lm->space; int have = 1; double t = 0;
    for (int i = 0; i < n; i++) { t += lm->chr(hist, have, s[i]); hist = (hist << 8) | s[i]; have++; }
    return (float)(t / std::max(n, 1));
}

API u32 lh_word_count(void* p, const u8* s, int n) {  // how often the word is in our text (0: rare or never)
    u64 w = WORD0; for (int i = 0; i < n; i++) w = word_step(w, s[i]);
    const Entry* e = ((LM*)p)->find(8, w); return e ? e->count : 0;
}

static const float NEG = -1e30f;
static inline float ladd(float a, float b) { if (a < b) std::swap(a, b); return b <= NEG / 2 ? a : a + std::log1p(std::exp(b - a)); }

struct Node { int parent, c, have; u64 hist, word, prev; float lm, wd; int len, words;
              float pb, pnb, nb, nnb; int stamp; std::vector<std::pair<int, int>> kids; };

static void decode(const LM& lm, const float* lp, int T, int C, int beam, float cut, float a, float w, float b, float wb,
                  int keep, int max_len, u8* out, int* out_len, float* score) {
    std::vector<Node> ns; ns.reserve(4096);
    Node r{}; r.parent = -1; r.hist = lm.space; r.have = 1; r.word = WORD0; r.pb = 0; r.pnb = NEG; r.nb = r.nnb = NEG; r.stamp = -1;
    ns.push_back(r);
    std::vector<int> cur{0}, nxt; std::vector<std::pair<int, float>> cand;
    auto total = [&](const Node& x) { return ladd(x.pb, x.pnb) + a * x.lm + w * x.wd + b * x.len + wb * x.words; };
    for (int t = 0; t < T; t++, lp += C) {
        nxt.clear(); cand.clear();
        for (int c = 1; c < C; c++) if (lp[c] > cut) cand.push_back({c, lp[c]});
        auto touch = [&](int i) { if (ns[i].stamp != t) { ns[i].stamp = t; ns[i].nb = ns[i].nnb = NEG; nxt.push_back(i); } };
        for (int i : cur) {
            float all = ladd(ns[i].pb, ns[i].pnb); touch(i);
            ns[i].nb = ladd(ns[i].nb, all + lp[0]);
            if (ns[i].c) ns[i].nnb = ladd(ns[i].nnb, ns[i].pnb + lp[ns[i].c]);
            for (auto& q : cand) {
                int c = q.first; float from = c == ns[i].c ? ns[i].pb : all;
                if (from <= NEG / 2) continue;
                int k = -1; for (auto& d : ns[i].kids) if (d.first == c) { k = d.second; break; }
                if (k < 0) {
                    const Node& p = ns[i]; Node x{}; x.parent = i; x.c = c; x.stamp = -1; x.pb = x.pnb = NEG; x.len = p.len + 1;
                    x.lm = p.lm + lm.chr(p.hist, p.have, c); x.hist = (p.hist << 8) | c; x.have = p.have + 1;
                    x.wd = p.wd; x.words = p.words; x.word = p.word; x.prev = p.prev;
                    if (c == lm.space) { if (p.word != WORD0) { x.wd += lm.word(p.prev, p.word); x.words++; x.prev = p.word; x.word = WORD0; } }
                    else x.word = word_step(p.word, c);
                    k = ns.size(); ns.push_back(x); ns[i].kids.push_back({c, k});
                }
                touch(k); ns[k].nnb = ladd(ns[k].nnb, from + q.second);
            }
        }
        // prefixes that dropped out of the beam must not bring old scores back later
        for (int i : cur) ns[i].pb = ns[i].pnb = NEG;
        for (int i : nxt) { ns[i].pb = ns[i].nb; ns[i].pnb = ns[i].nnb; }
        if ((int)nxt.size() > beam) {
            std::vector<std::pair<float, int>> sc; for (int i : nxt) sc.push_back({-total(ns[i]), i});
            std::nth_element(sc.begin(), sc.begin() + beam, sc.end());
            cur.clear(); for (size_t j = 0; j < sc.size(); j++) { int i = sc[j].second; if ((int)j < beam) cur.push_back(i); else ns[i].pb = ns[i].pnb = NEG; }
        } else cur = nxt;
    }
    std::vector<std::pair<float, int>> fin;
    for (int i : cur) { const Node& x = ns[i]; float s = total(x); if (x.word != WORD0) s += w * lm.word(x.prev, x.word) + wb; fin.push_back({-s, i}); }
    std::sort(fin.begin(), fin.end());
    for (int j = 0; j < keep; j++) {  // the best readings, best first; length -1: no more
        out_len[j] = -1; if (j >= (int)fin.size()) continue;
        int i = fin[j].second; score[j] = -fin[j].first; out_len[j] = ns[i].len;
        for (int k = ns[i].len; i > 0; i = ns[i].parent) out[(u64)j * max_len + --k] = ns[i].c;
    }
}

// lp: all lines' log-probabilities one after another (T[i] x C each); out: `keep` readings of max_len bytes per line.
API void lh_decode(void* p, const float* lp, const int* T, int lines, int C, int beam, float cut, float a, float w,
                          float b, float wb, int threads, int keep, int max_len, u8* out, int* out_len, float* score) {
    std::vector<u64> at(lines + 1, 0); for (int i = 0; i < lines; i++) at[i + 1] = at[i] + (u64)T[i] * C;
    std::atomic<int> next(0); std::vector<std::thread> ts;
    for (int t = 0; t < threads; t++) ts.emplace_back([&] {
        for (int i; (i = next++) < lines;) decode(*(LM*)p, lp + at[i], T[i], C, beam, cut, a, w, b, wb, keep, max_len,
                                                     out + (u64)i * keep * max_len, out_len + (u64)i * keep, score + (u64)i * keep);
    });
    for (auto& t : ts) t.join();
}
