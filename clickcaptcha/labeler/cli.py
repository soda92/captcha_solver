"""Argument parsing and server startup for `python -m clickcaptcha.labeler`."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from .config import (
    app_config_dir,
    default_inbox,
    default_samples,
    default_webui,
    inbox_images,
    load_profile,
)
from .fetch import make_fetcher
from .web import create_app


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inbox", type=Path)
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument(
        "--mode",
        choices=["auto", "click", "text"],
        default="auto",
        help="labeling mode; auto = text for vone, click otherwise",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open the browser")
    parser.add_argument("--webui-dir", type=Path, default=default_webui())
    parser.add_argument("--profile", help="vpngui profile (id or name) to fetch with")
    parser.add_argument("--gateway", help="gateway URL to fetch with (instead of --profile)")
    parser.add_argument("--insecure", action="store_true", help="skip TLS verification")
    parser.add_argument("--ca-file", help="CA bundle (PEM)")
    parser.add_argument(
        "--fetch-interval",
        type=float,
        default=None,
        help="minimum seconds between fetches (default: 10 aTrust, 20 vone)",
    )
    parser.add_argument(
        "--fetch-jitter",
        type=float,
        default=None,
        help="random extra delay in seconds (default: 3 aTrust, 5 vone)",
    )
    parser.add_argument(
        "--max-per-day",
        type=int,
        default=200,
        help="daily fetch cap (0 = unlimited, default: %(default)s)",
    )
    parser.add_argument(
        "--prefetch",
        type=int,
        default=None,
        help="fetch when fewer than N images are queued "
        "(default: 1 for vone so the displayed image matches the session, else 4)",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="label existing images only (no gateway access)",
    )
    args = parser.parse_args(argv)

    if not (args.webui_dir / "index.html").is_file():
        print(
            f"labeler: web UI not built at {args.webui_dir}\n"
            "  pnpm --dir clickcaptcha/webui install\n"
            "  pnpm --dir clickcaptcha/webui build",
            file=sys.stderr,
        )
        return 1
    provider = args.provider.strip().lower() or "atrust"
    mode = args.mode
    if mode == "auto":
        mode = "text" if provider == "vone" else "click"
    inbox = args.inbox or default_inbox(provider)
    args.inbox = inbox
    if not inbox.is_dir():
        inbox.mkdir(parents=True, exist_ok=True)

    fetch_interval = (
        args.fetch_interval
        if args.fetch_interval is not None
        else (20.0 if provider == "vone" else 10.0)
    )
    fetch_jitter = (
        args.fetch_jitter
        if args.fetch_jitter is not None
        else (5.0 if provider == "vone" else 3.0)
    )
    fetcher = None
    if not args.no_fetch:
        gateway = args.gateway
        verify: object = False if args.insecure else (args.ca_file or True)
        if not gateway and args.profile:
            gateway, profile_verify = load_profile(args.profile, app_config_dir())
            if not args.insecure and not args.ca_file:
                verify = profile_verify
        if gateway:
            fetcher = make_fetcher(
                provider,
                gateway=gateway,
                verify=verify,
                inbox=inbox,
                interval=fetch_interval,
                jitter=fetch_jitter,
                max_per_day=args.max_per_day,
                logf=lambda message: print(f"labeler: {message}", file=sys.stderr),
            )
        else:
            print(
                "labeler: no --profile/--gateway, existing images only",
                file=sys.stderr,
            )

    prefetch = args.prefetch if args.prefetch is not None else (1 if provider == "vone" else 4)
    app = create_app(
        inbox=args.inbox,
        sample_root=args.samples,
        provider=provider,
        mode=mode,
        webui=args.webui_dir,
        fetcher=fetcher,
        prefetch=max(1, prefetch),
    )
    url = f"http://127.0.0.1:{args.port}/"
    print(f"labeler: {len(inbox_images(args.inbox))} image(s) in {args.inbox}")
    print(f"labeler: {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
