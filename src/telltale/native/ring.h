/* Telltale optional native span rings (M9; never core acceptance).
 *
 * A bounded, fixed-size POD span record and a C ABI. Each producer thread owns one single-producer/single-consumer
 * ring; one drainer reads every ring. A full ring drops the record and counts it: a push never blocks and never
 * allocates. Records carry ids, start/end tick counters, an operation enum and bounded integers only (no content).
 * Timestamps are rdtscp ticks on x86-64 with an invariant TSC, otherwise CLOCK_MONOTONIC_RAW nanoseconds; the
 * Python driver calibrates ticks against the wall/monotonic contract once per batch.
 */
#ifndef TELLTALE_NATIVE_RING_H
#define TELLTALE_NATIVE_RING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TT_RING_ABI_VERSION 1
#define TT_RING_MAX_PRODUCERS 256
#define TT_RING_MAX_CAPACITY (1u << 20)

typedef struct tt_span_record {
    uint8_t trace_id[16];
    uint8_t span_id[8];
    uint8_t parent_span_id[8];
    uint64_t start_ticks;
    uint64_t end_ticks;
    uint32_t operation;
    uint32_t status;
    int64_t values[4];
} tt_span_record;

typedef struct tt_ring_stats {
    uint64_t pushed;
    uint64_t dropped;
    uint64_t drained;
    uint64_t capacity;
    uint64_t producers;
} tt_ring_stats;

typedef struct tt_clock_sample {
    uint64_t ticks;
    int64_t monotonic_raw_ns;
    int64_t wall_ns;
    int32_t source; /* 1: rdtscp, 0: CLOCK_MONOTONIC_RAW nanoseconds */
} tt_clock_sample;

int tt_abi_version(void);
size_t tt_record_size(void);
void *tt_rings_create(uint32_t producers, uint32_t capacity_pow2);
void tt_rings_destroy(void *rings);
int tt_ring_push(void *rings, uint32_t producer, const tt_span_record *record);
size_t tt_rings_drain(void *rings, tt_span_record *out, size_t max_records);
void tt_rings_stats(void *rings, tt_ring_stats *out);
int tt_clock_sample_now(int use_tsc, tt_clock_sample *out);
int tt_stress(uint32_t producers, uint32_t per_producer, uint32_t capacity_pow2, tt_ring_stats *stats,
              uint64_t *pushed_checksum, uint64_t *drained_checksum);
int tt_bench(uint32_t producers, uint32_t per_producer, uint32_t capacity_pow2, uint64_t *latencies_ns,
             size_t latency_slots, tt_ring_stats *stats);

#ifdef __cplusplus
}
#endif

#endif
