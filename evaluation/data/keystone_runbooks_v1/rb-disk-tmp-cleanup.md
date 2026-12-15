# Clearing reclaimable /tmp space

## When
The root disk is above 90% used and the host reports more than 1 GB of reclaimable /tmp space.

## Steps
1. Confirm the disk usage with the disk_used_pct metric.
2. Request approval for the /tmp cleanup on that host only.
3. After cleanup, read the disk usage back and comment on the ticket.

## Not for
Hosts with little reclaimable /tmp space: follow the capacity escalation runbook instead.
