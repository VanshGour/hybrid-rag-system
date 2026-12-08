# API Rate Limiting and Auth Policy

## Tier Quotas
Public developer keys are capped at 60 requests per minute with a burst allowance of 15 concurrent connections. Enterprise tenants receive 1,200 requests per minute via dedicated token buckets in Envoy.

## Header Contract
Every throttled request returns HTTP `429 Too Many Requests` along with `Retry-After` (in seconds) and `X-RateLimit-Remaining` response headers.

## Key Rotation
API keys must be rotated every 90 days. Compromised tokens should be revoked immediately via `POST /admin/tokens/revoke` which invalidates edge JWT caches within 5 seconds.
