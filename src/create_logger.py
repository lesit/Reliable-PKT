#!/usr/bin/env python
# -*- coding: utf-8 -*-

import datetime
import logging
import os
import sys
from pathlib import Path


DEFAULT_FORMAT = "%(asctime)s.%(msecs)03d | %(levelname)-7s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def file_logger(
    logger_name,
    level=logging.INFO,
    save_dir=".",
    normal_filename=False,
    console_out=True,
    reset_handlers=True,
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    filename = logger_name

    if not normal_filename:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S.%f")
        filename = f"{filename}.{timestamp}"

    log_path = save_dir / f"{filename}.log"

    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    if reset_handlers:
        for handler in logger.handlers[:]:
            handler.flush()
            handler.close()
            logger.removeHandler(handler)

    formatter = logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATE_FORMAT)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if console_out:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger

def write_exception(exception, msg="", logger=None):
    if msg:
        msg = f"{msg} : "

    if logger is None:
        logger = stdout_logger()

    logger.error(f"{msg}{type(exception).__name__}: {exception}", exc_info=True)


def stdout_logger():
    logger_name = "_stdout_logger"
    logger = logging.getLogger(logger_name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATE_FORMAT))
    logger.addHandler(handler)

    return logger