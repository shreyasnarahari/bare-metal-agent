# Local observability operations

Collector, Jaeger, and Prometheus listen only on the internal observability network. No UI or metrics port is published by Compose. Traces remain content-free: use the existing Telltale instrumentation and never add prompt, memory, API-key, packet-payload, or ticket-body attributes.

For an interactive UI, use an authenticated SSH local forward to the customer host and address the container from that host. First inspect the reviewed container address with `docker compose -f deployment/docker-compose.yml inspect`. A typical administrative tunnel is `ssh -N -L 16686:CONTAINER_IP:16686 ops@CUSTOMER_HOST` for Jaeger and `ssh -N -L 9090:CONTAINER_IP:9090 ops@CUSTOMER_HOST` for Prometheus. These forwards bind the client's loopback by default. Do not use a public tunnel service, `0.0.0.0` local bind, or a new Compose published port.

The systemd unit is optional and uses the locked `/opt/keystone/runtime` environment. Application drain is bounded by measured p99 step time plus a declared margin. If that exceeds systemd's default stop timeout, add a reviewed drop-in with a larger finite `TimeoutStopSec`; never use an infinite timeout. Stop order is gateway intake, task/checkpoint drain, journal/store/WAL flush, then owned model/guard/observability processes in reverse order.

Retention is configured independently for journal, memory, tickets, traces, and Prometheus. At 80% usage the service emits an alert; at 95% it refuses new admissions with `Retry-After`. Reserved journal space remains available for running-task checkpoints. Never remove `tasks.sqlite-wal`, `tasks.sqlite-shm`, an active journal, or a live Prometheus block to relieve pressure.

Drive mirroring is asynchronous and object-first/manifest-last. Local SSD is authoritative and a mirror is durable only after every size/SHA-256 receipt verifies. Restore into a new directory, validate the store and all objects, reconcile effects, and never restore live claims or forgotten memory. Ordinary replay does not start processes, open network connections, export traces, or write Drive.

For incident review retain readiness transitions, bounded redacted process logs, task/event/approval/effect records, mirror receipts, resource samples, and pcap summaries. Use pseudonymous tenant/task identifiers and redact file contents and secrets before export.
