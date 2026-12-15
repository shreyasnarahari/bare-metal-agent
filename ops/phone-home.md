# Offline and phone-home inventory

Keystone process mode and its images set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`, and `DO_NOT_TRACK=1`. `trust_remote_code` is disabled unless a separate reviewed local pin explicitly permits it. `llama-server --offline` is added only after the digest-matched binary's help output proves support; llama.cpp b5401 is not assumed to implement the later interface.

These flags reduce hidden downloads; they do not prove isolation. Model/tokenizer/index provisioning is the only online phase and uses the existing Toolsmith canonical caches. Service startup resolves verified local bytes. A cache miss, dynamic-code request, version check, or download attempt is a startup failure, not an invitation to fall back to the network. Whetstone exports, Telltale frozen configuration, and SLO approval remain missing inputs rather than substitute downloads.

The production Trivy command requires `--offline-scan`, `--skip-version-check`, and `--disable-telemetry`, plus a dated, digest-pinned vulnerability database. A missing, stale, or undeclared database is `unsupported`. Offline cosign key verification is not transparency-log public verifiability. Syft SBOM generation and image builds are isolated online build actions and their exact outputs are hashed into the outer bundle.

Docker `internal: true` is not evidence. The gateway's management bridge has an uplink, embedded DNS may generate traffic, and the toolhost has a separate reviewed lab network. Core and observability networks are internal; only the gateway publishes a host port. The host firewall review artifact is never auto-applied.

Air-gap evidence requires every service's DNS, TCP 80/443, and HTTP probes plus a host-uplink packet capture covering the complete declared run. Missing privileges, an unknown interface, an empty or truncated pcap, unsupported framing, fragments, or an unparsable packet produce `insufficient_evidence`. Loopback and approved lab/customer flows are reported separately. Colab has internet access and therefore supplies offline-miss/control evidence only, never air-gap certification.

Residual risks include runtime dependencies with undocumented telemetry, external traffic before firewall installation, DNS resolver behavior outside the container, host traffic sharing the uplink, and allowed customer flows carrying unintended data. Review the exact package lock and capture; do not infer zero egress from configuration flags.
