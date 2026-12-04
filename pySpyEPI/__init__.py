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
from pySpyEPI import barrel
from pySpyEPI import io
from pySpyEPI import detection
from pySpyEPI import tests
from pySpyEPI import utils
from pySpyEPI import plotting
from pySpyEPI import validation

# Define the global variables
__version__ = metadata.version('pySpyEPI')
