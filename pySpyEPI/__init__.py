#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Full license can be found in License.md
# ----------------------------------------------------------------------------
"""Package to find EPIs."""

import logging

try:
    from importlib import metadata
except ImportError:
    import importlib_metadata as metadata


# Import the package modules and top-level classes
from pySpyEPI import barrel  # noqa F401
from pySpyEPI import io  # noqa F401
from pySpyEPI import detection  # noqa F401
from pySpyEPI import tests  # noqa F401
from pySpyEPI import utils  # noqa F401
from pySpyEPI import plotting  # noqa F401
from pySpyEPI import validation  # noqa F401

# Define the global variables
__version__ = metadata.version('pySpyEPI')
