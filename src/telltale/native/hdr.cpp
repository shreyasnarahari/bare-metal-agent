// Telltale optional HdrHistogram_c exporter (M9; never core acceptance).
//
// Built only against the lock-pinned HdrHistogram_c 0.12.1 source (commit 30e9ce6e...), whose header and license
// hashes the driver verifies first. Raw values are recorded into histograms with bounded relative error; per-window
// histograms are merged (hdr_add) before any percentile is read, so window percentiles are never averaged.

#include <cstdint>

extern "C" {
#include <hdr/hdr_histogram.h>
}

extern "C" {

int tt_hdr_abi_version(void) { return 1; }

void *tt_hdr_create(int64_t lowest, int64_t highest, int significant_figures) {
    struct hdr_histogram *histogram = nullptr;
    if (hdr_init(lowest, highest, significant_figures, &histogram) != 0) {
        return nullptr;
    }
    return histogram;
}

void tt_hdr_destroy(void *histogram) {
    if (histogram != nullptr) {
        hdr_close(static_cast<struct hdr_histogram *>(histogram));
    }
}

int tt_hdr_record(void *histogram, int64_t value) {
    return histogram != nullptr && hdr_record_value(static_cast<struct hdr_histogram *>(histogram), value) ? 1 : 0;
}

int64_t tt_hdr_merge(void *into, void *from) {
    if (into == nullptr || from == nullptr) {
        return -1;
    }
    return hdr_add(static_cast<struct hdr_histogram *>(into), static_cast<const struct hdr_histogram *>(from));
}

int64_t tt_hdr_value_at(void *histogram, double percentile) {
    return histogram == nullptr ? -1
                                : hdr_value_at_percentile(static_cast<const struct hdr_histogram *>(histogram),
                                                          percentile);
}

int64_t tt_hdr_count(void *histogram) {
    return histogram == nullptr ? -1 : static_cast<const struct hdr_histogram *>(histogram)->total_count;
}

int tt_hdr_equivalent(void *histogram, int64_t a, int64_t b) {
    return histogram != nullptr &&
           hdr_values_are_equivalent(static_cast<const struct hdr_histogram *>(histogram), a, b);
}

}  // extern "C"
