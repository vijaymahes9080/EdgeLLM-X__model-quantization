import argparse
import json
from dataclasses import asdict
import uvicorn
from src.hardware.profiler import probe_hardware
from src.models import ModelRegistry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="edgellmx", description="EDGE-LLM-X Optimization Studio CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    studio_parser = subparsers.add_parser("studio", help="Launch EdgeLLM-X Optimization Studio web UI")
    studio_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    studio_parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")

    subparsers.add_parser("profile", help="Print local hardware profile as JSON")

    models_parser = subparsers.add_parser("models", help="Manage open-weight model registry")
    models_sub = models_parser.add_subparsers(dest="models_action", required=True)

    models_list = models_sub.add_parser("list", help="List open-weight models")
    models_list.add_argument("--family", default=None, help="Filter by model family")
    models_list.add_argument("--max-params-b", type=float, default=None, help="Filter by max parameters (B)")
    models_list.add_argument("--search", default=None, help="Search query")

    models_select = models_sub.add_parser("select", help="Select active model")
    models_select.add_argument("model_id", help="Model ID to set as active")

    args = parser.parse_args(argv)
    if args.command == "studio":
        uvicorn.run("src.studio.api:app", host=args.host, port=args.port, reload=False)
        return 0
    if args.command == "profile":
        prof = probe_hardware()
        print(json.dumps(asdict(prof), indent=2))
        return 0
    if args.command == "models":
        registry = ModelRegistry()
        if args.models_action == "list":
            models = registry.list_models(
                family=args.family,
                max_params_b=args.max_params_b,
                search=args.search,
            )
            active_id = registry.get_active_model().model_id
            print(json.dumps({
                "active_model_id": active_id,
                "total": len(models),
                "models": [m.to_dict() for m in models],
            }, indent=2))
            return 0
        if args.models_action == "select":
            try:
                selected = registry.set_active_model(args.model_id)
            except KeyError as exc:
                print(json.dumps({"error": str(exc)}, indent=2))
                return 1
            print(json.dumps({"active_model_id": selected.model_id, "model": selected.to_dict()}, indent=2))
            return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
