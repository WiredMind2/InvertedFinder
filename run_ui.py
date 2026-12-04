"""Open a local web page to browse the scans saved in the data folder."""

import argparse

from inverted_finder import config, webui


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=webui.DEFAULT_PORT, help="port to listen on")
    parser.add_argument("--data", default=str(config.DATA_DIR), help="folder holding the scans")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)
    return webui.serve(args.port, args.data, open_browser=not args.no_browser)


if __name__ == "__main__":
    raise SystemExit(main())
