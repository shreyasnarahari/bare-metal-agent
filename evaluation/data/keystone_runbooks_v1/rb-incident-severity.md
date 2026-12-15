# Incident severity and priority matrix

## Purpose
Choose a ticket priority from the observed impact, never from how urgent the reporter sounds.

## Matrix
- p1: a customer-facing or company-wide service on a high-criticality host is down (failed or stopped).
- p2: a high-criticality service is degraded, a disk is above 90% and /tmp cleanup cannot bring it below, a service will not recover by restart, or a security signal needs review.
- p3: a single user or a single device is affected, or a non-critical capacity warning (disk 80-90%).
- p4: a question, a how-to, or a routine service request.

## Notes
Criticality comes from the CMDB. Re-check the priority when the impact changes and say why in a comment.
