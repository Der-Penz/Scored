import logging
import sys

import darkdetect
import ttkbootstrap as ttk
from scored_lib.logging_setup import setup_logging
from simple_parsing import ArgumentParser

from gui.controller.app_controller import AppController
from gui.helper import enable_full_dark_mode_windows
from gui.model.args import AppConfig
from gui.model.model import AppModel
from gui.view.app_view import AppView


def main() -> None:
    parser = ArgumentParser()
    parser.add_arguments(AppConfig, dest="config")
    args = parser.parse_args()

    log_file = setup_logging(
        log_dir=args.config.log_dir,
        filename=args.config.log_filename,
        level=args.config.log_level,
    )

    logging.info("Starting Scored GUI")
    logging.info(f"Config: {args.config}")
    logging.info(f"Logging to file: {log_file if log_file else 'disabled'}")

    model = AppModel(config=args.config)
    root = ttk.Window(
        title="Scored GUI",
        minsize=None,
        theme=f"bootstrap-{'dark' if darkdetect.isDark() else 'light'}",
    )
    is_dark = darkdetect.isDark()

    if sys.platform.startswith("win") and is_dark:
        enable_full_dark_mode_windows(root)

    view = AppView(root, args.config.app_mode)

    controller = AppController(view, model, args.config)
    controller.start()

    logging.info("Scored GUI stopped")


if __name__ == "__main__":
    main()
