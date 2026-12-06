"""Headless entry points.

`serve` is what the Tauri app talks to. `run` is what proves the simulation
works without any frontend at all: it drives a scenario, injects a hazard, and
prints a reaction log you can read to see the car respond. Both accept
`--source {synthetic,osm}` to pick which `SceneSource` they drive, via
`scene_source_for`.

`build` fetches and caches a location's real OpenStreetMap data ahead of time
so `serve --source osm` does not pay the geocode/Overpass round trip on first
connect.

`export-dataset`, `train` and `eval` exist as stubs and were never built; the
work they would have wrapped shipped through `scripts/` instead. Saying so
explicitly, and naming the script that does the job, is far more useful than a
traceback or a silently missing subcommand.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from map.cache import DiskCache, default_cache_dir
from map.geocode import GeocodeError, NominatimGeocoder
from map.lanes import NoDrivableRoad
from map.osm_source import LocationSpec, OsmSceneSource, default_source
from map.elevation import ElevationClient, HttpxTileFetcher
from map.overpass import HttpxFetcher, OverpassClient, OverpassError
from map.scene_build import SceneSource, SyntheticGrid, TrafficOverrideError
from perception.capture import CaptureSink
from perception.detector import OnnxDetector, build_session
from perception.model_cache import DEFAULT_MODEL, ModelCache
from perception.pipeline import Detector, PerceptionPipeline, StubDetector
from schema import PROTOCOL_VERSION, SEED_MAX
from sim.loop import DEFAULT_DT, SimLoop, Simulation
from sim.presets import PRESETS

log = logging.getLogger("streetlab.cli")

# Every failure mode a real-network SceneSource build can raise, on top of the
# KeyError an unknown scenario id already produced when the source was always
# SyntheticGrid. Caught wherever `Simulation(...)` or `OsmSceneSource.build`
# runs so a DNS failure or an Overpass outage prints one clean line instead
# of a raw traceback.
#
# TrafficOverrideError is here because `scene_source_for` constructs
# SyntheticGrid *inside* those same try blocks, after
# `perception_pipeline_for` has already allocated a live ThreadPoolExecutor.
# Leaving it out did not merely print a traceback for `--traffic -1`: it
# skipped the `pipeline.shutdown()` on the except path, so the one rejection
# this flag can raise leaked a thread pool every time it fired.
_SOURCE_ERRORS = (
    KeyError,
    GeocodeError,
    OverpassError,
    NoDrivableRoad,
    TrafficOverrideError,
)

MPS_TO_MPH = 2.236936292054402
DEFAULT_PORT = 8765

#: Subcommands that were scoped and never landed. Cycle 5 is closed and its
#: capture -> label -> train -> export -> score loop shipped end to end, but it
#: ran through `scripts/` (`run_capture.sh`, `finetune_detector.py`,
#: `export_detector.py`, `sweep_threshold.py`), never through these three. They
#: used to advertise themselves as "arrives in Cycle 5", which read as a
#: promise still outstanding once the roadmap marked that cycle Built.
DEFERRED = {
    "export-dataset": "auto-labelled COCO export from the simulation",
    "train": "MPS fine-tuning of the Apache-2.0 detector",
    "eval": "mAP evaluation on a held-out simulation split",
}

#: Where the work these three would have wrapped actually lives.
DEFERRED_SCRIPTS = {
    "export-dataset": "scripts/run_capture.sh + scripts/dataset_manifest.py",
    "train": "scripts/finetune_detector.py",
    "eval": "scripts/sweep_threshold.py",
}


_DETECTOR_MODEL_HELP = (
    "path to a local .onnx detector; omit to resolve the shipped model "
    "through the weights cache, downloading it once"
)

# Enough for a handful of model variants side by side (the shipped one is
# ~21 MB), so switching between an exported build and the default does not
# mean re-downloading each time.
MODEL_CACHE_BUDGET_BYTES = 128 * 1024 * 1024

# Low enough to see traffic at a distance, high enough to keep the tracker
# out of a fog of spurious boxes. Phase 2 makes the number real; tuning it
# for quality is Phase 3's job, once there is a score to tune against.
DETECTOR_SCORE_THRESHOLD = 0.5


#: What `serve` drives at unless told otherwise: dense. `Simulation` itself
#: defaults to none, so tests, contract fixtures and benchmarks stay pinned.
DEFAULT_SERVE_DENSITY = 12.0
#: Walkers per crossing per minute under `serve` (`sim.pedestrians`).
DEFAULT_SERVE_PEDESTRIANS = 2.0

def scene_source_for(source: str, traffic: int | None = None) -> SceneSource:
    """Pick a world. The seam that makes real map data a one-flag change.

    `traffic` overrides the synthetic scenarios' agent counts, for Phase 3b's
    captures. It is meaningless for `osm` -- `OsmSceneSource` builds its agent
    routes from the ingested graph -- so callers must reject that combination
    before reaching here rather than have it silently ignored.
    """
    return default_source() if source == "osm" else SyntheticGrid(traffic)


def _is_loopback(host: str) -> bool:
    """Whether `serve --host` only accepts connections from this machine."""
    return host in ("localhost", "127.0.0.1", "::1") or host.startswith("127.")


def model_cache_dir() -> Path:
    """Where downloaded weights live: beside the map extracts, not among them.

    Same platform root `map.cache.default_cache_dir` picks, one directory
    over, so there is a single place that knows what a cache directory is on
    this OS and both caches evict independently.
    """
    return default_cache_dir().parent / "models"


def fetch_weights(url: str, dest: Path) -> None:
    """Stream a weights file to `dest`. The one place perception downloads.

    Injected into `ModelCache.ensure` rather than imported by it, which is
    what keeps the backend tests offline. Streamed rather than read whole:
    the file is tens of megabytes and there is no reason for all of it to be
    resident at once.
    """
    import httpx

    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
        response.raise_for_status()
        with dest.open("wb") as out:
            for chunk in response.iter_bytes(1024 * 1024):
                out.write(chunk)


def build_detector(model_path: str | None) -> Detector:
    """Resolve weights once, at startup, and wrap them in a detector.

    Once, never per frame: `ModelCache.ensure` re-hashes the whole file on
    every call, which is exactly right for integrity and ruinous in a hot
    path. The ONNX session itself is built lazily on the executor, inside
    `OnnxDetector`, so a slow first load costs a frame rather than the boot.

    Any failure to resolve weights degrades to `StubDetector`, loudly. A
    backend that will not start because a download failed is worse than one
    that starts with perception reporting nothing: the sim, the map and the
    planner all still work, and the missing piece is named in the log.
    """
    try:
        if model_path is not None:
            path = Path(model_path)
            if not path.is_file():
                raise FileNotFoundError(f"no detector model at {path}")
        else:
            cache = ModelCache(model_cache_dir(), MODEL_CACHE_BUDGET_BYTES)
            path = cache.ensure(DEFAULT_MODEL, fetch_weights)
            cache.evict_to_budget()
    except Exception as exc:
        log.warning(
            "detector weights unavailable (%s); perception will report nothing "
            "until they can be resolved",
            exc,
        )
        return StubDetector()

    log.info("detector weights: %s", path)
    return OnnxDetector(
        lambda: build_session(str(path)), score_threshold=DETECTOR_SCORE_THRESHOLD
    )


def _seed(text: str) -> int:
    """`--seed`, held to the range the wire accepts (`schema.SEED_MAX`)."""
    value = int(text)
    if not 0 <= value <= SEED_MAX:
        raise argparse.ArgumentTypeError(f"seed must be 0..{SEED_MAX}, not {value}")
    return value


def perception_pipeline_for(args) -> PerceptionPipeline | None:
    """The pipeline `--perception ml` asks for, or None for ground truth.

    `serve` and `run` both build it from here rather than each rolling their
    own: Phase 1 shipped a resource leak precisely because a fix landed on
    one of those two paths and not the other.
    """
    if args.perception != "ml":
        return None
    return PerceptionPipeline(build_detector(args.detector_model))


def capture_sink_for(args) -> CaptureSink | None:
    """The `CaptureSink` `--capture <dir>` asks for, or `None` for a plain run.

    Only `serve` defines `--capture` (see Amendment 1 on this task: `run`
    builds a bare `Simulation` with no WebSocket and no `_ingest_frame`, so a
    capture directory there would accept the flag and produce an empty
    `labels.json` -- worse than not offering it), so `getattr` rather than
    `args.capture` directly, since `args` from `run` has no such attribute.

    Warns rather than staying silent when `--capture` is given without
    `--perception ml`: capture rides two independent gates it does not
    control -- `perception_pipeline is None` short-circuits `_ingest_frame`
    before any frame is even decoded, and the frontend never sends a
    `camera_frame` at all while `perception` is null in `useSimStore` (see
    `_ingest_frame` in `server/ws_server.py` and the `Renderer.tsx` comment
    it references). Neither gate lives here, and neither should move to
    accommodate this -- ML-off users should not pay for an offscreen render,
    GPU readback, JPEG encode and ~0.5 MB/s over the socket that would be
    discarded on arrival. So the only thing left to do is say so loudly:
    without this, a mistyped command line looks identical to a working one
    until someone notices `DIR` never got anything written to it.
    """
    directory = getattr(args, "capture", None)
    if directory is None:
        return None
    if args.perception != "ml":
        log.warning(
            "--capture %s given without --perception ml: no camera frame will "
            "ever reach the sink (perception_pipeline gates decoding in "
            "_ingest_frame, and the frontend only streams frames once an ML "
            "pipeline is attached), so %s will stay empty for the whole run",
            directory,
            directory,
        )
    return CaptureSink(Path(directory))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="streetlab", description="StreetLab simulation backend."
    )
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="run the WebSocket server for the frontend")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument(
        "--port",
        type=int,
        default=None,
        help="0 for an ephemeral port; omit to use STREETLAB_PORT or 8765",
    )
    serve.add_argument("--scenario", default=None)
    serve.add_argument("--seed", type=_seed, default=0)
    serve.add_argument(
        "--traffic",
        type=int,
        default=None,
        help=(
            "override the scenario's agent count (synthetic scenarios only). "
            "Agents are spaced route_length/(traffic+1) along the ego's own "
            "route, so raising this is how a capture gets vehicles close "
            "enough to label. Omit to use each scenario's shipped count."
        ),
    )
    serve.add_argument("--sim-hz", type=float, default=1 / DEFAULT_DT)
    serve.add_argument("--tick-hz", type=float, default=60.0)
    serve.add_argument(
        "--max-sessions",
        type=int,
        default=int(os.environ.get("STREETLAB_MAX_SESSIONS", "0")),
        help="hosted mode: give every WebSocket connection its own private "
        "simulation, at most this many at once (further connections wait in "
        "line, see --queue-max). 0, the default, is the "
        "desktop sidecar's single shared world. Defaults to "
        "$STREETLAB_MAX_SESSIONS. Not combinable with --perception ml or "
        "--capture, which own a single process-wide pipeline.",
    )
    serve.add_argument(
        "--queue-max",
        type=int,
        default=int(os.environ.get("STREETLAB_QUEUE_MAX", "20")),
        help="hosted mode: connections over --max-sessions wait in a FIFO line "
        "of at most this many; beyond it they get 4429. Defaults to "
        "$STREETLAB_QUEUE_MAX or 20.",
    )
    serve.add_argument(
        "--idle-timeout",
        type=float,
        default=float(os.environ.get("STREETLAB_IDLE_TIMEOUT", "180")),
        help="hosted mode: close a session (4408) after this many seconds with "
        "no input. Defaults to $STREETLAB_IDLE_TIMEOUT or 180.",
    )
    serve.add_argument(
        "--session-max",
        type=float,
        default=float(os.environ.get("STREETLAB_SESSION_MAX", "900")),
        help="hosted mode: close a session (4409) after this many seconds, but "
        "only while someone is waiting in line. Defaults to "
        "$STREETLAB_SESSION_MAX or 900.",
    )
    serve.add_argument("--source", choices=("synthetic", "osm"), default="synthetic")
    serve.add_argument(
        "--no-stdin-watchdog",
        action="store_true",
        help="do not exit when stdin closes. The Tauri sidecar relies on that "
        "exit; a container or service manager has no parent pipe, so "
        "stdin is already at EOF and the watchdog would stop the server "
        "right after it starts.",
    )
    serve.add_argument(
        "--perception",
        choices=("ground-truth", "noisy-truth", "ml"),
        default="ground-truth",
        help="ground-truth drives on perfect sensing; noisy-truth on seeded "
        "degraded sensing; ml additionally runs the detector pipeline and "
        "reports it (shadow mode)",
    )
    serve.add_argument("--detector-model", default=None, help=_DETECTOR_MODEL_HELP)
    serve.add_argument(
        "--traffic-density",
        type=float,
        default=DEFAULT_SERVE_DENSITY,
        help="ambient cars per lane-km on every street, both ways (0 = only the "
        "ego-lane traffic the scenario defines); the slider changes it live",
    )
    serve.add_argument(
        "--pedestrian-density",
        type=float,
        default=DEFAULT_SERVE_PEDESTRIANS,
        help="walkers released per crossing per minute, plus a few on the "
        "pavements (0 = none)",
    )
    serve.add_argument(
        "--capture",
        default=None,
        metavar="DIR",
        help="write a COCO-format labelled capture (frames/ + labels.json) to DIR, "
        "built from simulation truth, never from annotation; requires "
        "--perception ml -- capture rides the same ML pipeline that gates frame "
        "decoding in _ingest_frame and the frontend's perception-attached gate "
        "in Renderer.tsx, so without --perception ml no camera_frame ever "
        "reaches the sink and DIR stays empty for the whole run. Not available "
        "on `run`, which has no WebSocket and so no frames to capture at all.",
    )

    run_ = sub.add_parser("run", help="drive a scenario headlessly and log the reactions")
    run_.add_argument("--scenario", default=None)
    run_.add_argument(
        "--preset",
        default=None,
        help="load a walkthrough preset (sim/presets.py); --seed pins its seed for replay",
    )
    run_.add_argument(
        "--seed",
        type=_seed,
        default=None,
        help="omit for 0, or for a preset's own seed policy",
    )
    run_.add_argument(
        "--duration",
        type=float,
        default=None,
        help="simulated seconds; omit for 30, or for a preset's own duration",
    )
    run_.add_argument("--hz", type=float, default=1 / DEFAULT_DT)
    run_.add_argument("--source", choices=("synthetic", "osm"), default="synthetic")
    run_.add_argument("--interval", type=float, default=2.0, help="log every N seconds")
    run_.add_argument("--inject", default="sudden_brake", help="hazard kind to inject")
    run_.add_argument(
        "--inject-at",
        type=float,
        default=None,
        help="simulated seconds at which to inject the hazard; omit to skip",
    )
    run_.add_argument(
        "--perception",
        choices=("ground-truth", "noisy-truth", "ml"),
        default=None,
        help="ground-truth (the default) drives on perfect sensing; noisy-truth "
        "on seeded degraded sensing; ml additionally runs the detector pipeline "
        "and reports it (shadow mode). Overrides a --preset's own perception",
    )
    run_.add_argument("--detector-model", default=None, help=_DETECTOR_MODEL_HELP)

    sub.add_parser("scenarios", help="list the scenario catalog")

    build_ = sub.add_parser("build", help="fetch and cache a location's map data")
    build_.add_argument("address", help="address or place name to ingest")
    build_.add_argument("--radius", type=float, default=500.0, help="metres")

    for name, what in DEFERRED.items():
        sub.add_parser(name, help=f"[not built] {what}")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.command is None:
        parser.print_help(sys.stdout)
        return 1
    if args.command in DEFERRED:
        print(
            f"`streetlab {args.command}` was never implemented "
            f"({DEFERRED[args.command]}). Cycle 5 shipped this work through "
            f"scripts instead: {DEFERRED_SCRIPTS[args.command]}."
        )
        return 2
    if args.command == "scenarios":
        return _scenarios()
    if args.command == "serve":
        if args.traffic is not None and args.source == "osm":
            parser.error(
                "--traffic applies to synthetic scenarios only; OsmSceneSource "
                "builds its agent routes from the ingested graph and would ignore it"
            )
        if args.max_sessions < 0:
            parser.error("--max-sessions must be >= 0")
        if args.queue_max < 0 or args.idle_timeout <= 0 or args.session_max <= 0:
            parser.error("--queue-max must be >= 0; --idle-timeout and --session-max > 0")
        if args.max_sessions and (args.perception == "ml" or args.capture):
            parser.error(
                "--max-sessions cannot be combined with --perception ml or --capture: "
                "both own one process-wide pipeline that sessions would share"
            )
        return _serve(args)
    if args.command == "build":
        return _build(args)
    return _run(args)


def _scenarios() -> int:
    for summary in SyntheticGrid().scenarios():
        star = "*" if summary.bookmarked else " "
        print(
            f"{summary.index:02d}{star} {summary.id:<16} {summary.difficulty:<9} "
            f"{summary.duration_s:>6.0f}s  {summary.name}"
        )
    return 0


def _build_source(address: str, radius: float) -> OsmSceneSource:
    """The real `OsmSceneSource` for whatever address the caller typed, not
    one of the bundled catalog's fixed locations.

    Building an ad-hoc `LocationSpec` around the actual input is what makes
    `address` and `--radius` do what they say. An earlier version geocoded
    `address`, printed the resolved place, and then unconditionally built
    `BUNDLED[0]` (Nob Hill) regardless of what was typed or resolved — so
    `streetlab build "Times Square, New York"` printed a New York address
    and then silently fetched and cached San Francisco. `--radius` reached
    nothing for the same reason: `BUNDLED[0]`'s own fixed 500 m always won.
    """
    spec = LocationSpec("cli-adhoc", address, address, radius)
    return OsmSceneSource(
        NominatimGeocoder(),
        OverpassClient(HttpxFetcher(), DiskCache(default_cache_dir())),
        locations=(spec,),
        elevation=ElevationClient(HttpxTileFetcher(), DiskCache(default_cache_dir())),
    )


def _build(args, source: OsmSceneSource | None = None) -> int:
    """`source` is overridable so a test can substitute a `StubGeocoder` and
    a replay `OverpassClient` without touching the network; `main()` always
    calls this with `source=None`, so the CLI itself goes through the real
    `_build_source`.
    """
    source = source or _build_source(args.address, args.radius)
    spec_id = source.locations[0].id
    try:
        scene = source.build(spec_id)
    except _SOURCE_ERRORS as exc:
        print(f"error: {exc}")
        return 1

    print(f"resolved: {scene.description.location}")
    print(
        f"built {len(scene.description.roads)} roads, "
        f"{len(scene.description.buildings)} buildings, "
        f"route {scene.ego_route.length_m:.0f} m"
    )
    return 0


def _resolve_port(requested: int | None) -> int:
    if requested is not None:
        return requested
    env = os.environ.get("STREETLAB_PORT")
    return int(env) if env else DEFAULT_PORT


def _bind(host: str, port: int) -> socket.socket:
    """Bind and listen on a socket the way uvicorn's own ``Config.bind_socket``
    does, so ``--port 0`` resolves to a real ephemeral port before anything is
    printed. uvicorn's ``asyncio.loop.create_server`` is then handed this
    socket directly.

    It must already be *listening*, not just bound: ``STREETLAB_READY`` is
    printed well before uvicorn starts, and a bound-only socket refuses a
    client that connects in that gap. Connections now queue in the backlog
    until uvicorn begins accepting them.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(socket.SOMAXCONN)
    sock.set_inheritable(True)
    return sock


def _start_stdin_watchdog(sink: CaptureSink | None) -> None:
    """Exit the moment the parent's stdin pipe closes.

    Tauri gives this process a piped stdin; when the app dies the pipe
    closes, the blocking read returns EOF, and the process exits itself. This
    is the layer that survives a ``SIGKILL`` of the parent app — no Rust
    teardown hook runs in that case, so nothing else would catch it.

    This path used to call ``os._exit(0)`` directly, which wins the race
    against ``_serve``'s own ``finally`` and its ``sink.finalize()`` --
    every JPEG already on disk survives (each `write()` call is its own
    file), but every annotation, which lives only in `CaptureSink`'s memory
    until `finalize()` runs, is lost. That is not a `SIGTERM`-specific
    problem: this watchdog fires on *any* parent-death path, which is the
    common case when this process runs under a supervisor rather than a
    terminal -- and the failure looks exactly like success, since the
    frames directory is still there. Finalizing here, before the exit,
    closes that gap for a cooperative parent death; `CaptureSink.write`'s
    own periodic rewrite (see its docstring) is the other half of this
    guarantee, for a kill that skips even this thread (`SIGKILL` of this
    process itself, not just its parent).
    """

    def _watch() -> None:
        sys.stdin.read()
        if sink is not None:
            try:
                sink.finalize()
            except Exception:
                # Losing labels.json is bad; taking down the exit path
                # entirely because finalize() hit a full disk or similar
                # would be worse -- log and still exit.
                log.exception("capture sink finalize failed during stdin-watchdog shutdown")
        os._exit(0)

    threading.Thread(target=_watch, daemon=True, name="stdin-watchdog").start()


def _serve(args) -> int:
    import uvicorn

    from server.ws_server import create_app

    # The human-readable lines below go to stderr so that stdout carries
    # exactly one line — STREETLAB_READY — for the parent process to parse.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    pipeline = perception_pipeline_for(args)
    # Built before `Simulation` so its warning (if any) appears before the
    # scene build's own log lines -- a user staring at a wall of startup
    # output is more likely to see a mistake called out first.
    sink = capture_sink_for(args)

    try:
        source = scene_source_for(args.source, args.traffic)
        sim = Simulation(
            source,
            args.scenario,
            seed=args.seed,
            dt=1 / args.sim_hz,
            perception_pipeline=pipeline,
            capture=sink is not None,
        )
    except _SOURCE_ERRORS as exc:
        # The pipeline's worker thread already exists by this point -- if
        # construction fails there is no later `finally` to reach, so it is
        # torn down here instead of leaking a live `ThreadPoolExecutor`. `sink`
        # never had `write` called on it, so there is nothing worth flushing.
        if pipeline is not None:
            pipeline.shutdown()
        print(f"error: {exc}")
        return 1
    if args.perception == "noisy-truth":
        sim.select_perception("noisy-truth")
    sim.apply_dict({"id": "cli", "cmd": "set_param", "key": "traffic_density", "value": args.traffic_density})
    sim.apply_dict({"id": "cli", "cmd": "set_param", "key": "pedestrian_density", "value": args.pedestrian_density})

    port = _resolve_port(args.port)
    sock = _bind(args.host, port)
    real_port = sock.getsockname()[1]

    # Address suggestions need a real geocoder; SyntheticGrid has none, and
    # asking it for one would be a lie the dropdown would then show as an
    # empty result anyway -- `None` here makes that explicit instead.
    geocoder = source.geocoder if isinstance(source, OsmSceneSource) else None
    if args.max_sessions:
        # `sim` above exists to fail fast on a bad scenario and to warm the
        # source's scene cache; each connection gets its own from the factory.
        def make_session() -> SimLoop:
            src = source.fork() if isinstance(source, OsmSceneSource) else scene_source_for(
                args.source, args.traffic
            )
            session_sim = Simulation(src, args.scenario, seed=args.seed, dt=1 / args.sim_hz)
            if args.perception == "noisy-truth":
                session_sim.select_perception("noisy-truth")
            return SimLoop(session_sim, hz=args.sim_hz)

        app = create_app(
            tick_hz=args.tick_hz,
            geocoder=geocoder,
            session_factory=make_session,
            max_sessions=args.max_sessions,
            queue_max=args.queue_max,
            idle_timeout_s=args.idle_timeout,
            session_max_s=args.session_max,
        )
    else:
        loop = SimLoop(sim, hz=args.sim_hz, capture_sink=sink)
        app = create_app(loop, tick_hz=args.tick_hz, geocoder=geocoder)

    print(
        f"StreetLab serving {sim.scene.description.scenario_id} on "
        f"ws://{args.host}:{real_port} (sim {args.sim_hz:g} Hz, tick {args.tick_hz:g} Hz)",
        file=sys.stderr,
    )
    print(f"Point the frontend at:  ?backend=ws://{args.host}:{real_port}", file=sys.stderr)

    if not args.no_stdin_watchdog:
        _start_stdin_watchdog(sink)

    ready = {
        "ws": f"ws://{args.host}:{real_port}",
        "http": f"http://{args.host}:{real_port}",
        "pid": os.getpid(),
        "protocol": PROTOCOL_VERSION,
    }
    print(f"STREETLAB_READY {json.dumps(ready)}", flush=True)

    try:
        # No permessage-deflate over loopback (the desktop app, local dev):
        # compressing 60 frames a second, and base64 JPEG that barely
        # compresses, buys nothing between two processes on one machine.
        # Hosted (0.0.0.0) keeps it for real networks.
        uvicorn.Server(
            uvicorn.Config(app, log_level="warning", ws_per_message_deflate=not _is_loopback(args.host))
        ).run(sockets=[sock])
    finally:
        # Same lifecycle spot `loop.stop()` uses inside `create_app`'s
        # lifespan: process teardown, not a per-request concern.
        if pipeline is not None:
            pipeline.shutdown()
        # The *final, authoritative* write of `labels.json` happens here --
        # `CaptureSink` accumulates every COCO record in memory and
        # `finalize()` (idempotent -- see its docstring) flushes the
        # complete, correct set. This `finally` is reached by `SIGINT`
        # (confirmed empirically: uvicorn's own graceful shutdown) and by
        # `.run()` simply returning. It is *not* reached by `SIGKILL`, nor
        # by the stdin watchdog's exit path when the parent (not this
        # process) dies -- both were observed, before this task's fix, to
        # lose every annotation while leaving the JPEGs on disk under
        # `frames/`, because they bypass this `finally` entirely (no Python
        # frame to unwind). Plain `SIGTERM` to *this* process was also
        # observed, in this environment, to exit without reaching here --
        # `_start_stdin_watchdog` now finalizes the sink itself before its
        # own `os._exit(0)`, which closes that gap for any parent-death or
        # signal path that races the watchdog rather than this `finally`.
        # `CaptureSink.write`'s periodic rewrite (see its docstring) is the
        # last line of defence, for a `SIGKILL` of this process itself,
        # which no userspace code -- this `finally`, the watchdog, nothing
        # -- can ever run code in response to.
        if sink is not None:
            sink.finalize()
    return 0


@dataclass
class _Trace:
    """Running extremes worth reporting at the end of a headless run."""

    distance_m: float = 0.0
    max_offset_m: float = 0.0
    top_speed_mps: float = 0.0
    min_ttc_s: float | None = None
    speed_before_hazard: float | None = None
    #: The LOWEST speed reached after the injection, not a single later
    #: sample. A hazard the car brakes for and then clears -- `obstacle`
    #: expires after `OBSTACLE_LIFE_S`, `cut_in`'s merger pulls away -- is
    #: fully recovered from within a second or two, so one instant three
    #: seconds downstream reported "held speed 18.2 -> 18.6 mph" for a car
    #: whose target had been driven from 25 mph to 9.9 mph in between.
    min_speed_after_hazard: float | None = None


def _run(args) -> int:
    preset = None
    if args.preset is not None:
        preset = PRESETS.get(args.preset)
        if preset is None:
            print(f"error: unknown preset {args.preset!r}; one of: {', '.join(PRESETS)}")
            return 1
    if args.duration is None:
        args.duration = preset.duration_s if preset is not None else 30.0
    pipeline = perception_pipeline_for(args)

    try:
        sim = Simulation(
            scene_source_for(args.source),
            args.scenario,
            seed=args.seed if args.seed is not None else 0,
            dt=1 / args.hz,
            perception_pipeline=pipeline,
        )
    except _SOURCE_ERRORS as exc:
        # Same leak as `_serve`'s: the pipeline's worker thread already
        # exists, and this early return skips the `finally` below entirely.
        if pipeline is not None:
            pipeline.shutdown()
        print(f"error: {exc}")
        return 1

    if preset is not None:
        raw = {"id": "cli", "cmd": "load_preset", "preset_id": preset.id, "seed": args.seed}
        sim.apply_dict(raw)
    # After the preset load, so an explicit flag wins over the preset's mode.
    if args.perception is not None and args.perception != sim.perception_mode:
        mode = sim.select_perception(args.perception)
        if mode != args.perception:
            print(f"note: {args.perception} perception is unavailable; running on {mode}")

    try:
        return _run_loop(args, sim)
    finally:
        # Same shutdown the sim thread itself never has to do: `run` is a
        # single process with no server lifespan to hook, so the pipeline's
        # worker thread is torn down explicitly here instead.
        if pipeline is not None:
            pipeline.shutdown()


def _run_loop(args, sim: Simulation) -> int:
    scene = sim.scene.description
    print(
        f"scenario {scene.scenario_id}  seed {sim.seed}  perception {sim.perception_mode}  "
        f"{args.duration:g}s @ {args.hz:g} Hz"
    )
    print(f"route {sim.scene.ego_route.length_m:.0f} m, limit {sim.scene.speed_limit_mps * MPS_TO_MPH:.0f} mph")
    print("-" * 72)

    trace = _Trace()
    steps = int(args.duration * args.hz)
    log_every = max(1, int(args.interval * args.hz))
    inject_at = None if args.inject_at is None else int(args.inject_at * args.hz)

    for i in range(steps):
        if inject_at is not None and i == inject_at:
            trace.speed_before_hazard = sim.ego.speed_mps
            outcome = sim.apply_dict({"id": "cli", "cmd": "inject_hazard", "kind": args.inject})
            print(f"t={sim.t:6.2f}  INJECT {args.inject}: {outcome.message}")

        sim.step()
        frame = sim.state_update()

        trace.distance_m += sim.ego.speed_mps * sim.dt
        trace.top_speed_mps = max(trace.top_speed_mps, sim.ego.speed_mps)
        trace.max_offset_m = max(trace.max_offset_m, abs(frame.telemetry.lane.offset_m))
        if frame.telemetry.ttc_s is not None:
            trace.min_ttc_s = min(trace.min_ttc_s or 1e9, frame.telemetry.ttc_s)
        if inject_at is not None and i > inject_at:
            trace.min_speed_after_hazard = (
                sim.ego.speed_mps
                if trace.min_speed_after_hazard is None
                else min(trace.min_speed_after_hazard, sim.ego.speed_mps)
            )

        for event in frame.events:
            print(f"t={event.t:6.2f}  [{event.level}] {event.code}: {event.message}")
            if event.code == "run_summary" and event.summary is not None:
                print(json.dumps(event.summary.model_dump(mode="json")))

        if i % log_every == 0:
            _log_frame(frame)

    print("-" * 72)
    _summarise(trace, sim)
    return 0


def _log_frame(frame) -> None:
    ttc = f"{frame.telemetry.ttc_s:5.1f}s" if frame.telemetry.ttc_s is not None else "   —  "
    hazards = sum(1 for d in frame.detections if d.hazard)
    green = sum(1 for s in frame.signals if s.phase == "green")
    print(
        f"t={frame.t:6.2f}  {frame.ego.speed_mps * MPS_TO_MPH:5.1f} mph  "
        f"target {frame.plan.target_speed_mps * MPS_TO_MPH:5.1f}  "
        f"{frame.plan.maneuver:<12} lane {frame.telemetry.lane.offset_m:+5.2f} m  "
        f"ttc {ttc}  seen {len(frame.detections)}  haz {hazards}  green {green}"
    )


def _summarise(trace: _Trace, sim: Simulation) -> None:
    print(f"distance      {trace.distance_m:8.1f} m")
    print(f"top speed     {trace.top_speed_mps * MPS_TO_MPH:8.1f} mph")
    print(f"max lane offset {trace.max_offset_m:6.2f} m")
    if trace.min_ttc_s is not None:
        print(f"min TTC       {trace.min_ttc_s:8.2f} s")
    if (
        trace.speed_before_hazard is not None
        and trace.min_speed_after_hazard is not None
    ):
        delta = trace.speed_before_hazard - trace.min_speed_after_hazard
        verdict = "slowed" if delta > 0.1 else "held speed"
        print(
            f"hazard response: {verdict} "
            f"{trace.speed_before_hazard * MPS_TO_MPH:.1f} -> "
            f"{trace.min_speed_after_hazard * MPS_TO_MPH:.1f} mph (lowest)"
        )
    print(f"laps          {trace.distance_m / sim.scene.ego_route.length_m:8.2f}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
