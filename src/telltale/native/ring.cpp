// Telltale optional per-thread SPSC span rings (M9; never core acceptance). See ring.h.
//
// One ring per producer thread: the producer owns `tail`, the single drainer owns `head`. A push that finds the ring
// full increments that ring's drop counter and returns 0 at once; it never blocks, spins or allocates. The drainer
// visits rings round-robin and copies at most `max_records` per call (bounded work per drain).

#include "ring.h"

#include <atomic>
#include <cstring>
#include <ctime>
#include <memory>
#include <new>
#include <thread>
#include <vector>

#if defined(__x86_64__)
#include <x86intrin.h>
#endif

namespace {

struct alignas(64) Ring {
    std::unique_ptr<tt_span_record[]> slots;
    uint64_t mask = 0;
    alignas(64) std::atomic<uint64_t> head{0};
    alignas(64) std::atomic<uint64_t> tail{0};
    alignas(64) std::atomic<uint64_t> dropped{0};
};

struct Rings {
    std::vector<std::unique_ptr<Ring>> rings;
    uint64_t capacity = 0;
    std::atomic<uint64_t> drained{0};
    size_t cursor = 0;
};

bool power_of_two(uint32_t value) { return value != 0 && (value & (value - 1)) == 0; }

int64_t to_ns(const timespec &value) { return int64_t(value.tv_sec) * 1000000000LL + value.tv_nsec; }

int64_t monotonic_ns() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &now);
    return to_ns(now);
}

tt_span_record make_record(uint32_t producer, uint64_t index) {
    tt_span_record record{};
    std::memcpy(record.trace_id, &producer, sizeof(producer));
    std::memcpy(record.span_id, &index, sizeof(index));
    record.start_ticks = index;
    record.end_ticks = index + 1;
    record.operation = producer % 8;
    record.values[0] = int64_t(index) + 1;
    record.values[1] = producer;
    return record;
}

}  // namespace

extern "C" {

int tt_abi_version(void) { return TT_RING_ABI_VERSION; }

size_t tt_record_size(void) { return sizeof(tt_span_record); }

void *tt_rings_create(uint32_t producers, uint32_t capacity_pow2) {
    if (producers == 0 || producers > TT_RING_MAX_PRODUCERS || !power_of_two(capacity_pow2) ||
        capacity_pow2 > TT_RING_MAX_CAPACITY) {
        return nullptr;
    }
    auto *rings = new (std::nothrow) Rings();
    if (rings == nullptr) {
        return nullptr;
    }
    rings->capacity = capacity_pow2;
    try {
        for (uint32_t i = 0; i < producers; ++i) {
            auto ring = std::make_unique<Ring>();
            ring->slots.reset(new tt_span_record[capacity_pow2]);
            ring->mask = capacity_pow2 - 1;
            rings->rings.push_back(std::move(ring));
        }
    } catch (...) {
        delete rings;
        return nullptr;
    }
    return rings;
}

void tt_rings_destroy(void *rings) { delete static_cast<Rings *>(rings); }

int tt_ring_push(void *handle, uint32_t producer, const tt_span_record *record) {
    auto *rings = static_cast<Rings *>(handle);
    if (rings == nullptr || record == nullptr || producer >= rings->rings.size()) {
        return -1;
    }
    Ring &ring = *rings->rings[producer];
    const uint64_t tail = ring.tail.load(std::memory_order_relaxed);
    if (tail - ring.head.load(std::memory_order_acquire) >= rings->capacity) {
        ring.dropped.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    ring.slots[tail & ring.mask] = *record;
    ring.tail.store(tail + 1, std::memory_order_release);
    return 1;
}

size_t tt_rings_drain(void *handle, tt_span_record *out, size_t max_records) {
    auto *rings = static_cast<Rings *>(handle);
    if (rings == nullptr || out == nullptr || rings->rings.empty()) {
        return 0;
    }
    size_t n = 0;
    const size_t count = rings->rings.size();
    for (size_t visited = 0; visited < count && n < max_records; ++visited) {
        Ring &ring = *rings->rings[(rings->cursor + visited) % count];
        uint64_t head = ring.head.load(std::memory_order_relaxed);
        const uint64_t tail = ring.tail.load(std::memory_order_acquire);
        while (head < tail && n < max_records) {
            out[n++] = ring.slots[head & ring.mask];
            ++head;
        }
        ring.head.store(head, std::memory_order_release);
    }
    rings->cursor = (rings->cursor + 1) % count;
    rings->drained.fetch_add(n, std::memory_order_relaxed);
    return n;
}

void tt_rings_stats(void *handle, tt_ring_stats *out) {
    auto *rings = static_cast<Rings *>(handle);
    if (rings == nullptr || out == nullptr) {
        return;
    }
    tt_ring_stats stats{};
    for (const auto &ring : rings->rings) {
        stats.pushed += ring->tail.load(std::memory_order_acquire);
        stats.dropped += ring->dropped.load(std::memory_order_relaxed);
    }
    stats.drained = rings->drained.load(std::memory_order_relaxed);
    stats.capacity = rings->capacity;
    stats.producers = rings->rings.size();
    *out = stats;
}

int tt_clock_sample_now(int use_tsc, tt_clock_sample *out) {
    if (out == nullptr) {
        return -1;
    }
    timespec wall{};
#if defined(__x86_64__)
    if (use_tsc) {
        unsigned int aux = 0;
        out->monotonic_raw_ns = monotonic_ns();
        out->ticks = __rdtscp(&aux);
        clock_gettime(CLOCK_REALTIME, &wall);
        out->wall_ns = to_ns(wall);
        out->source = 1;
        return 1;
    }
#endif
    if (use_tsc) {
        return -1;
    }
    out->monotonic_raw_ns = monotonic_ns();
    out->ticks = uint64_t(out->monotonic_raw_ns);
    clock_gettime(CLOCK_REALTIME, &wall);
    out->wall_ns = to_ns(wall);
    out->source = 0;
    return 0;
}

static int run_producers(uint32_t producers, uint32_t per_producer, uint32_t capacity_pow2, tt_ring_stats *stats,
                         uint64_t *pushed_checksum, uint64_t *drained_checksum, uint64_t *latencies_ns,
                         size_t latency_slots) {
    void *rings = tt_rings_create(producers, capacity_pow2);
    if (rings == nullptr) {
        return -1;
    }
    std::vector<uint64_t> sums(producers, 0);
    std::atomic<uint32_t> finished{0};
    uint64_t drained_sum = 0;
    std::thread drainer([&] {
        std::vector<tt_span_record> batch(1024);
        for (;;) {
            const bool done = finished.load(std::memory_order_acquire) == producers;
            const size_t n = tt_rings_drain(rings, batch.data(), batch.size());
            for (size_t i = 0; i < n; ++i) {
                drained_sum += uint64_t(batch[i].values[0]);
            }
            if (done && n == 0) {
                break;
            }
            if (n == 0) {
                std::this_thread::yield();
            }
        }
    });
    std::vector<std::thread> threads;
    for (uint32_t p = 0; p < producers; ++p) {
        threads.emplace_back([&, p] {
            uint64_t sum = 0;
            for (uint32_t i = 0; i < per_producer; ++i) {
                const uint64_t index = uint64_t(p) * per_producer + i;
                const tt_span_record record = make_record(p, index);
                const int64_t started = latencies_ns != nullptr ? monotonic_ns() : 0;
                const int pushed = tt_ring_push(rings, p, &record);
                if (latencies_ns != nullptr && index < latency_slots) {
                    latencies_ns[index] = uint64_t(monotonic_ns() - started);
                }
                if (pushed == 1) {
                    sum += uint64_t(record.values[0]);
                }
            }
            sums[p] = sum;
            finished.fetch_add(1, std::memory_order_release);
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    drainer.join();
    tt_rings_stats(rings, stats);
    tt_rings_destroy(rings);
    uint64_t pushed_sum = 0;
    for (uint64_t value : sums) {
        pushed_sum += value;
    }
    if (pushed_checksum != nullptr) {
        *pushed_checksum = pushed_sum;
    }
    if (drained_checksum != nullptr) {
        *drained_checksum = drained_sum;
    }
    const uint64_t attempts = uint64_t(producers) * per_producer;
    return stats->pushed == stats->drained && stats->pushed + stats->dropped == attempts && pushed_sum == drained_sum
               ? 1
               : 0;
}

int tt_stress(uint32_t producers, uint32_t per_producer, uint32_t capacity_pow2, tt_ring_stats *stats,
              uint64_t *pushed_checksum, uint64_t *drained_checksum) {
    if (stats == nullptr) {
        return -1;
    }
    return run_producers(producers, per_producer, capacity_pow2, stats, pushed_checksum, drained_checksum, nullptr, 0);
}

int tt_bench(uint32_t producers, uint32_t per_producer, uint32_t capacity_pow2, uint64_t *latencies_ns,
             size_t latency_slots, tt_ring_stats *stats) {
    if (stats == nullptr || latencies_ns == nullptr) {
        return -1;
    }
    return run_producers(producers, per_producer, capacity_pow2, stats, nullptr, nullptr, latencies_ns, latency_slots);
}

}  // extern "C"
