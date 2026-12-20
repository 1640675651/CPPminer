# CC is the compiler for the board firmware. All paths can be overridden.
SDK ?= /opt/tpu-sdk-sg200x
BLAKE3_C ?= /opt/BLAKE3/c
YYJSON_SRC ?= /opt/yyjson/src
CFLAGS ?= -O3
CPPFLAGS += -I"$(SDK)/include" -I"$(BLAKE3_C)" -I"$(YYJSON_SRC)" \
            -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX2 -DBLAKE3_NO_AVX512

sg2002-worker: worker.c scan.c scan.h $(BLAKE3_C)/blake3.c $(BLAKE3_C)/blake3_dispatch.c \
                $(BLAKE3_C)/blake3_portable.c $(YYJSON_SRC)/yyjson.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(filter %.c,$^) $(LDFLAGS) \
	    -L"$(SDK)/lib" -Wl,-rpath-link,"$(SDK)/lib" -lcviruntime -pthread -o $@
