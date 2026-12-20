// Proxy protocol helpers: JSON reader, framing, endpoints, bound conversion.
#include "cp_proxy_wire.hpp"

#include <cstdio>
#include <cstring>

using namespace cp_proxy;

static int g_fail = 0;
#define CHECK(c) do { if(!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while(0)

static void test_json() {
    JValue v;
    // The fixture's work frame (docs/proxy/example.ndjson line 3).
    const std::string work =
        "{\"type\":\"work\",\"job\":\"00000000000000000000000000000001\",\"attempt\":\"00000000000000000000000000000002\","
        "\"work\":\"00000000000000000000000000000003\",\"first\":1,\"count\":3,\"params\":{\"m\":32,\"n\":32,\"cert\":3,"
        "\"signal_seed\":\"0102030405060708\",\"a_noise\":\"df86975134032972ee42fccd2746b53a5609ad6936f4eeab5174c04d7bf8d884\","
        "\"b_noise\":\"8497857bd3c1fe9f5f1563b11afaae55ed6cbfe5e597feed88940819b5cc1aac\","
        "\"bound_be\":\"255aa008f31bec2ad4a2983602a6c9a357a258b60735142f55fa5a3b93300000\"}}";
    CHECK(parse_json(work, v));
    CHECK(v.get("type") && v.get("type")->s == "work");
    CHECK(is_id(v.get("work")));
    CHECK(v.get("first")->is_u32() && v.get("first")->u == 1);
    const JValue* p = v.get("params");
    CHECK(p && p->kind == JValue::Obj && p->get("m")->u == 32);
    uint8_t seed[8];
    CHECK(hex_to_bytes(p->get("signal_seed")->s, seed, 8) && seed[0] == 1 && seed[7] == 8);

    CHECK(!parse_json("{\"a\":1,\"a\":2}", v));             // duplicate key
    CHECK(!parse_json("{\"a\":1", v));                      // truncated
    CHECK(!parse_json("[1,2]", v));                         // not an object
    CHECK(!parse_json("{\"a\":01}", v));                    // leading zero
    CHECK(parse_json("{\"a\":4294967296}", v) && !v.get("a")->is_u32());
    CHECK(parse_json("{\"a\":-1}", v) && !v.get("a")->is_u32());
    CHECK(parse_json("{\"a\":1.5}", v) && !v.get("a")->is_u32());
    CHECK(parse_json(" {\"s\":\"x\\u00e9\\n\",\"t\":true,\"n\":null,\"l\":[]} ", v));
    CHECK(v.get("s")->s == "x\xc3\xa9\n" && v.get("t")->b && v.get("l")->arr.empty());
    CHECK(!is_id(v.get("s")));
    JValue upper;
    CHECK(parse_json("{\"w\":\"0000000000000000000000000000000A\"}", upper) && !is_id(upper.get("w")));
    uint8_t b[2];
    CHECK(!hex_to_bytes("0A", b, 1));                         // lowercase only
    CHECK(bytes_to_hex((const uint8_t*)"\x01\xab", 2) == "01ab");
}

static void test_endpoint() {
    char h[64];
    int port = 0;
    CHECK(parse_endpoint("41000", h, sizeof(h), &port, 1) == 0 && h[0] == 0 && port == 41000);
    CHECK(parse_endpoint("10.0.0.2:5000", h, sizeof(h), &port, 1) == 0 && !strcmp(h, "10.0.0.2") && port == 5000);
    CHECK(parse_endpoint("board.local", h, sizeof(h), &port, 41381) == 0 && !strcmp(h, "board.local") && port == 41381);
    CHECK(parse_endpoint("host:", h, sizeof(h), &port, 1) != 0);
    CHECK(parse_endpoint("host:99999", h, sizeof(h), &port, 1) != 0);
    CHECK(parse_endpoint("", h, sizeof(h), &port, 1) != 0);
}

static void test_bound() {
    uint32_t w[8];
    CHECK(be_hex_to_le_words("255aa008f31bec2ad4a2983602a6c9a357a258b60735142f55fa5a3b93300000", w) == 0);
    CHECK(w[7] == 0x255aa008u && w[0] == 0x93300000u && w[1] == 0x55fa5a3bu);
    CHECK(be_hex_to_le_words("00", w) != 0);
}

static void test_lines() {
    LineReader rd;
    std::string out;
    CHECK(rd.next(out) == 0);
    rd.feed("{\"a\":1}\n{\"b\"", 12);      // one whole frame + half of the next
    CHECK(rd.next(out) == 1 && out == "{\"a\":1}");
    CHECK(rd.next(out) == 0);
    rd.feed(":2}\r\n", 5);
    CHECK(rd.next(out) == 1 && out == "{\"b\":2}");
    std::string big(CP_PROXY_MAX_LINE, 'x');
    rd.feed(big.data(), big.size());
    CHECK(rd.next(out) == -1);                  // no LF within 16 KiB
}

int main() {
    test_json();
    test_endpoint();
    test_bound();
    test_lines();
    if(g_fail) { printf("%d check(s) failed\n", g_fail); return 1; }
    printf("cp_proxy_test: all checks passed\n");
    return 0;
}
