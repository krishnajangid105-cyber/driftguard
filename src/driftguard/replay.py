from __future__ import annotations

import argparse
import time

import httpx

from driftguard.injector import DriftSpec, SyntheticStream


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a synthetic drifting stream into DriftGuard")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="demo")
    ap.add_argument("--events", type=int, default=20000)
    ap.add_argument("--drift-at", type=int, default=8000)
    ap.add_argument("--kind", choices=["covariate", "prior", "concept"], default="covariate")
    ap.add_argument("--magnitude", type=float, default=2.5)
    ap.add_argument("--feature", type=int, default=0)
    ap.add_argument("--slice-feature", type=int, default=None)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--rate", type=float, default=0.0, help="events/sec cap; 0 = unthrottled")
    ap.add_argument("--label-rate", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    stream = SyntheticStream(seed=args.seed, label_rate=args.label_rate)
    drift = DriftSpec(args.kind, args.magnitude, args.feature, args.slice_feature, 0.5)
    sent = 0
    with httpx.Client(base_url=args.url, timeout=30) as client:
        while sent < args.events:
            spec = drift if sent >= args.drift_at else DriftSpec()
            payload = stream.to_payload(stream.sample(args.batch, spec), args.model)
            resp = client.post("/v1/events", json=payload)
            if resp.status_code == 429:
                time.sleep(float(resp.headers.get("retry-after", 1)))
                continue
            resp.raise_for_status()
            sent += args.batch
            if args.rate:
                time.sleep(args.batch / args.rate)
        print(f"sent {sent} events to {args.url} (drift '{args.kind}' from event {args.drift_at})")


if __name__ == "__main__":
    main()
