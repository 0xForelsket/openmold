# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenMold headless simulation job and live telemetry daemon."""

from .daemon import app, create_app

__all__ = ["app", "create_app"]
