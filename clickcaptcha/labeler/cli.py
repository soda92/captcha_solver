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
from .web import LabelerContext, create_site


def _accounts(args, parser) -> list[tuple[str, str | None]]:
    accounts: list[tuple[str, str | None]] = []
    for item in args.account:
        if "=" not in item:
            parser.error("--account must be PROVIDER=PROFILE (or PROVIDER=)")
        provider, profile = item.split("=", 1)
        provider = provider.strip().lower()
        if not provider:
            parser.error("--account provider is empty")
        accounts.append((provider, profile.strip() or None))
    if accounts:
        return accounts
    provider = args.provider.strip().lower() or "atrust"
    return [(provider, args.profile)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inbox", type=Path)
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument(
        "--account",
        action="append",
        default=[],
        metavar="PROVIDER=PROFILE",
        help="serve another provider/profile (repeatable); e.g. "
        "--account atrust=玉桥VPN-1 --account vone=大红门Vone-AI6",
    )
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
        help="minimum seconds between fetches (default: 10)",
    )
    parser.add_argument(
        "--fetch-jitter",
        type=float,
        default=None,
        help="random extra delay in seconds (default: 3 aTrust, 2 vone)",
    )
    parser.add_argument(
        "--max-per-day",
        type=int,
        default=200,
        help="default daily fetch cap (0 = unlimited, default: %(default)s)",
    )
    parser.add_argument(
        "--provider-max",
        action="append",
        default=[],
        metavar="PROVIDER=N",
        help="per-provider daily fetch cap, overriding --max-per-day "
        "(repeatable), e.g. --provider-max atrust=100 --provider-max vone=400",
    )
    parser.add_argument(
        "--prefetch",
        type=int,
        default=None,
        help="fetch when fewer than N images are queued "
        "(default: 3 vone (cgid-bound verification), else 4)",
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

    accounts = _accounts(args, parser)
    provider_max: dict[str, int] = {}
    for item in args.provider_max:
        if "=" not in item:
            parser.error("--provider-max must be PROVIDER=N")
        name, raw = item.split("=", 1)
        try:
            value = int(raw)
        except ValueError:
            parser.error(f"--provider-max {item}: N must be an integer")
        if value < 0:
            parser.error("--provider-max cannot be negative")
        provider_max[name.strip().lower()] = value
    multi = len(accounts) > 1
    if multi and args.inbox:
        print("labeler: --inbox only applies to a single account", file=sys.stderr)
        return 1
    if multi and args.gateway:
        print(
            "labeler: with several accounts, use --account PROVIDER=PROFILE "
            "(not --gateway)",
            file=sys.stderr,
        )
        return 1

    contexts: list[LabelerContext] = []
    for provider, profile in accounts:
        mode = args.mode
        if mode == "auto":
            mode = "text" if provider == "vone" else "click"
        inbox = args.inbox or default_inbox(provider)
        inbox.mkdir(parents=True, exist_ok=True)
        interval = (
            args.fetch_interval
            if args.fetch_interval is not None
            else 10.0
        )
        jitter = (
            args.fetch_jitter
            if args.fetch_jitter is not None
            else (2.0 if provider == "vone" else 3.0)
        )
        prefetch = (
            args.prefetch
            if args.prefetch is not None
            else (3 if provider == "vone" else 4)
        )
        max_per_day = provider_max.get(provider, args.max_per_day)
        fetcher = None
        if not args.no_fetch:
            gateway = args.gateway
            verify: object = False if args.insecure else (args.ca_file or True)
            if not gateway and profile:
                gateway, profile_verify = load_profile(profile, app_config_dir())
                if not args.insecure and not args.ca_file:
                    verify = profile_verify
            if gateway:
                fetcher = make_fetcher(
                    provider,
                    gateway=gateway,
                    verify=verify,
                    inbox=inbox,
                    interval=interval,
                    jitter=jitter,
                    max_per_day=max_per_day,
                    logf=lambda message, name=provider: print(
                        f"labeler[{name}]: {message}", file=sys.stderr
                    ),
                )
            else:
                print(
                    f"labeler[{provider}]: no profile/gateway, existing images only",
                    file=sys.stderr,
                )
        contexts.append(
            LabelerContext(
                provider=provider,
                mode=mode,
                inbox=inbox,
                sample_root=args.samples,
                fetcher=fetcher,
                prefetch=max(1, prefetch),
            )
        )

    app = create_site(contexts, args.webui_dir)
    url = f"http://127.0.0.1:{args.port}/"
    for context in contexts:
        print(
            f"labeler: {context.provider}: {len(inbox_images(context.inbox))} "
            f"image(s) in {context.inbox} ({context.mode})"
        )
    print(f"labeler: {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
