# nginx failure and restart

## Symptoms
HTTP errors from a web host, svc_status shows nginx failed, logs show worker crashes or out-of-memory kills.

## Steps
1. Check svc_status and recent error logs.
2. If the configuration is valid, request approval to restart nginx on that host.
3. Read the status back and record it on the ticket.
