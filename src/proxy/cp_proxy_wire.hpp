// Wire helpers for the proxy protocol: a small strict JSON reader (objects, arrays, strings,
// integers, true/false/null; duplicate keys rejected), frame writers and LF line buffering.
#ifndef CP_PROXY_WIRE_HPP
#define CP_PROXY_WIRE_HPP

#include "cp_platform.h"
#include "cp_proxy.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cp_proxy {

struct JValue {
    enum Kind { Null, Bool, Int, Str, Arr, Obj } kind = Null;
    bool b = false;
    bool neg = false;      // Int: sign
    uint64_t u = 0;        // Int: magnitude (up to 2^64-1)
    bool int_ok = false;   // Int: fits uint64 without fraction/exponent
    std::string s;
    std::vector<JValue> arr;
    std::map<std::string, JValue> obj;

    const JValue* get(const char* key) const {
        if(kind != Obj) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    bool is_u32() const { return kind == Int && int_ok && !neg && u <= 0xFFFFFFFFull; }
};

class JParser {
public:
    JParser(const char* p, size_t n) : p_(p), end_(p + n) {}
    bool parse(JValue& out) {
        ws_();
        if(!value_(out, 0)) return false;
        ws_();
        return p_ == end_;
    }

private:
    const char* p_;
    const char* end_;

    void ws_() {
        while(p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }
    bool lit_(const char* w) {
        const size_t n = strlen(w);
        if((size_t)(end_ - p_) < n || memcmp(p_, w, n) != 0) return false;
        p_ += n;
        return true;
    }
    static void put_utf8_(std::string& s, uint32_t cp) {
        if(cp < 0x80) s += (char)cp;
        else if(cp < 0x800) { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 0x3F)); }
        else if(cp < 0x10000) {
            s += (char)(0xE0 | (cp >> 12)); s += (char)(0x80 | ((cp >> 6) & 0x3F));
            s += (char)(0x80 | (cp & 0x3F));
        } else {
            s += (char)(0xF0 | (cp >> 18)); s += (char)(0x80 | ((cp >> 12) & 0x3F));
            s += (char)(0x80 | ((cp >> 6) & 0x3F)); s += (char)(0x80 | (cp & 0x3F));
        }
    }
    bool hex4_(uint32_t& v) {
        if(end_ - p_ < 4) return false;
        v = 0;
        for(int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if(c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if(c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if(c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    bool str_(std::string& s) {
        if(p_ >= end_ || *p_ != '"') return false;
        ++p_;
        while(p_ < end_) {
            const unsigned char c = (unsigned char)*p_++;
            if(c == '"') return true;
            if(c < 0x20) return false;
            if(c != '\\') { s += (char)c; continue; }
            if(p_ >= end_) return false;
            const char e = *p_++;
            switch(e) {
            case '"': s += '"'; break;
            case '\\': s += '\\'; break;
            case '/': s += '/'; break;
            case 'b': s += '\b'; break;
            case 'f': s += '\f'; break;
            case 'n': s += '\n'; break;
            case 'r': s += '\r'; break;
            case 't': s += '\t'; break;
            case 'u': {
                uint32_t cp;
                if(!hex4_(cp)) return false;
                if(cp >= 0xD800 && cp < 0xDC00) {
                    uint32_t lo;
                    if(!lit_("\\u") || !hex4_(lo) || lo < 0xDC00 || lo >= 0xE000) return false;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                } else if(cp >= 0xDC00 && cp < 0xE000) {
                    return false;
                }
                put_utf8_(s, cp);
                break;
            }
            default: return false;
            }
        }
        return false;
    }
    bool num_(JValue& v) {
        v.kind = JValue::Int;
        if(p_ < end_ && *p_ == '-') { v.neg = true; ++p_; }
        if(p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
        if(*p_ == '0' && p_ + 1 < end_ && p_[1] >= '0' && p_[1] <= '9') return false;
        bool overflow = false;
        while(p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            const uint64_t d = (uint64_t)(*p_++ - '0');
            if(v.u > (UINT64_MAX - d) / 10) overflow = true;
            else v.u = v.u * 10 + d;
        }
        bool frac = false;
        if(p_ < end_ && *p_ == '.') {
            ++p_;
            frac = true;
            if(p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
            while(p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if(p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            frac = true;
            if(p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if(p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
            while(p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        v.int_ok = !overflow && !frac;
        return true;
    }
    bool value_(JValue& v, int depth) {
        if(depth > 16 || p_ >= end_) return false;
        const char c = *p_;
        if(c == '{') {
            ++p_;
            v.kind = JValue::Obj;
            ws_();
            if(p_ < end_ && *p_ == '}') { ++p_; return true; }
            for(;;) {
                ws_();
                std::string key;
                if(!str_(key)) return false;
                ws_();
                if(p_ >= end_ || *p_ != ':') return false;
                ++p_;
                ws_();
                JValue child;
                if(!value_(child, depth + 1)) return false;
                if(!v.obj.emplace(std::move(key), std::move(child)).second) return false; // duplicate
                ws_();
                if(p_ < end_ && *p_ == ',') { ++p_; continue; }
                if(p_ < end_ && *p_ == '}') { ++p_; return true; }
                return false;
            }
        }
        if(c == '[') {
            ++p_;
            v.kind = JValue::Arr;
            ws_();
            if(p_ < end_ && *p_ == ']') { ++p_; return true; }
            for(;;) {
                ws_();
                JValue child;
                if(!value_(child, depth + 1)) return false;
                v.arr.push_back(std::move(child));
                ws_();
                if(p_ < end_ && *p_ == ',') { ++p_; continue; }
                if(p_ < end_ && *p_ == ']') { ++p_; return true; }
                return false;
            }
        }
        if(c == '"') { v.kind = JValue::Str; return str_(v.s); }
        if(c == 't') { v.kind = JValue::Bool; v.b = true; return lit_("true"); }
        if(c == 'f') { v.kind = JValue::Bool; v.b = false; return lit_("false"); }
        if(c == 'n') { v.kind = JValue::Null; return lit_("null"); }
        return num_(v);
    }
};

inline bool parse_json(const std::string& line, JValue& out) {
    out = JValue();
    JParser p(line.data(), line.size());
    return p.parse(out) && out.kind == JValue::Obj;
}

/* Lowercase fixed-length hex -> bytes. */
inline bool hex_to_bytes(const std::string& s, uint8_t* out, size_t n) {
    if(s.size() != n * 2) return false;
    for(size_t i = 0; i < n; ++i) {
        int v = 0;
        for(int j = 0; j < 2; ++j) {
            const char c = s[i * 2 + j];
            v <<= 4;
            if(c >= '0' && c <= '9') v |= c - '0';
            else if(c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else return false;
        }
        out[i] = (uint8_t)v;
    }
    return true;
}

inline std::string bytes_to_hex(const uint8_t* p, size_t n) {
    static const char hx[] = "0123456789abcdef";
    std::string s(n * 2, '0');
    for(size_t i = 0; i < n; ++i) {
        s[i * 2] = hx[p[i] >> 4];
        s[i * 2 + 1] = hx[p[i] & 15];
    }
    return s;
}

inline bool is_id(const JValue* v) {
    if(!v || v->kind != JValue::Str || v->s.size() != 32) return false;
    for(char c : v->s)
        if(!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

/* Blocking full write of one frame (adds the LF). Returns false on a socket error. */
inline bool send_line(cp_sock_t s, const std::string& json) {
    std::string line = json;
    line += '\n';
    const char* p = line.data();
    size_t left = line.size();
    while(left > 0) {
        const int w = (int)send(s, p, (int)left, 0);
        if(w <= 0) return false;
        p += w;
        left -= (size_t)w;
    }
    return true;
}

/* LF framing over a byte stream. */
class LineReader {
public:
    /* 1 = line in `out`, 0 = need more bytes, -1 = line too long. */
    int next(std::string& out) {
        const size_t lf = buf_.find('\n');
        if(lf == std::string::npos) return buf_.size() >= CP_PROXY_MAX_LINE ? -1 : 0;
        if(lf + 1 > CP_PROXY_MAX_LINE) return -1;
        out.assign(buf_, 0, lf);
        if(!out.empty() && out.back() == '\r') out.pop_back();
        buf_.erase(0, lf + 1);
        return 1;
    }
    void feed(const char* p, size_t n) { buf_.append(p, n); }
    /* Reads once from the socket. Returns bytes read, 0 on orderly close, <0 on error. */
    int fill(cp_sock_t s) {
        char tmp[4096];
        const int r = (int)recv(s, tmp, (int)sizeof(tmp), 0);
        if(r > 0) buf_.append(tmp, (size_t)r);
        return r;
    }

private:
    std::string buf_;
};

inline std::string jstr(const char* key, const std::string& v) {
    return std::string("\"") + key + "\":\"" + v + "\"";
}
inline std::string jnum(const char* key, uint64_t v) {
    return std::string("\"") + key + "\":" + std::to_string(v);
}

inline std::string error_frame(const char* code, const char* detail) {
    std::string s = "{\"type\":\"error\"," + jstr("code", code);
    if(detail && *detail) {
        std::string d;
        for(const char* p = detail; *p; ++p)
            if(*p != '"' && *p != '\\' && (unsigned char)*p >= 0x20) d += *p;
        s += "," + jstr("detail", d);
    }
    return s + "}";
}

/* "[HOST:]PORT", "HOST[:PORT]" or "PORT". */
inline int parse_endpoint(const char* spec, char* host, size_t host_len, int* port, int default_port) {
    if(!spec || !*spec || !host || host_len == 0 || !port) return -1;
    std::string s(spec);
    std::string h;
    int p = default_port;
    const size_t colon = s.rfind(':');
    bool all_digits = !s.empty();
    for(char ch : s) if(ch < '0' || ch > '9') all_digits = false;
    if(all_digits) {
        p = atoi(s.c_str());
    } else if(colon != std::string::npos && s.find(':') == colon) {
        h = s.substr(0, colon);
        const std::string ps = s.substr(colon + 1);
        if(ps.empty()) return -1;
        for(char ch : ps) if(ch < '0' || ch > '9') return -1;
        p = atoi(ps.c_str());
    } else {
        h = s;
    }
    if(p <= 0 || p > 65535) return -1;
    if(h.size() + 1 > host_len) return -1;
    memcpy(host, h.c_str(), h.size() + 1);
    *port = p;
    return 0;
}

inline int be_hex_to_le_words(const char* hex, uint32_t out[8]) {
    uint8_t be[32];
    if(!hex || !hex_to_bytes(hex, be, 32)) return -1;
    for(int i = 0; i < 8; ++i) {
        const uint8_t* p = be + 32 - 4 * (i + 1);
        out[i] = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
    }
    return 0;
}

} // namespace cp_proxy

#endif
