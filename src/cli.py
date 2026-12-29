import argparse
import json
from dataclasses import asdict
import uvicorn
from src.hardware.profiler import probe_hardware


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="edgellmx", description="EDGE-LLM-X Optimization Studio CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    studio_parser = subparsers.add_parser("studio", help="Launch EdgeLLM-X Optimization Studio web UI")
    studio_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    studio_parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")

    subparsers.add_parser("profile", help="Print local hardware profile as JSON")

    args = parser.parse_args(argv)
    if args.command == "studio":
        uvicorn.run("src.studio.api:app", host=args.host, port=args.port, reload=False)
        return 0
    if args.command == "profile":
        prof = probe_hardware()
        print(json.dumps(asdict(prof), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
