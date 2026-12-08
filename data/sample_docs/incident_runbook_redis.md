# Redis Cache Incident Runbook

## High Latency Alerts (P95 > 45ms)
When Redis p95 latency exceeds 45ms for 3 consecutive minutes, first inspect slowlog entries using `SLOWLOG GET 20` and check connection pool saturation in Prometheus metric `redis_pool_exhausted_total`.

## Error Code ERR_REDIS_OOM_503
If services return `ERR_REDIS_OOM_503`, verify `maxmemory-policy` is set to `allkeys-lru` rather than `noeviction`. Flush stale `rag:embedding_cache:*` keys using `SCAN` (never run blocking `KEYS *` in production).

## Failover Verification
During primary failover, confirm Sentinel quorum (`quorum >= 2`) promoted a replica within 15 seconds and restart worker pods only if stale TCP sockets persist.
