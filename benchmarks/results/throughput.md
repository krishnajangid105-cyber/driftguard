CPUs: 1, Redis 7.0.15, Python 3.12.3

| stage | events/sec |
|---|---|
| Monitor only, 6 features + score, labels | 41,475 |
| Monitor only, + 16-d embedding MMD | 25,154 |
| Redis Streams -> worker -> SQLite (drain) | 21,826 |
| HTTP ingest -> Redis (250-event requests, 8 clients) | 18,803 |
