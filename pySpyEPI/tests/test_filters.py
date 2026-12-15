#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Full license can be found in License.md
# Original Author: Angeline G. Burrell, NRL (December 2026)
# -----------------------------------------------------------------------------
"""Tests for functions in `utils.filters`."""

import numpy as np
import unittest
from pySpyEPI.utils import filters


class TestFilters(unittest.TestCase):
    """Tests for fitlers functions."""

    def setUp(self):
        """Set up the test runs."""
        self.in_arr = np.ones(shape=10)
        self.in_arr[2] = np.nan
        self.out = None
        return

    def tearDown(self):
        """Tear down the test environment."""
        del self.in_arr, self.out
        return

    def test_naninterp_success(self):
        """Test success of interpolating through NaN values."""
        # Find outliers
        self.out = filters.naninterp(self.in_arr)

        # Test output for the same shape as input, no NaN, and expected
        # values from the linear interpolation
        self.assertTupleEqual(self.in_arr.shape, self.out.shape)
        self.assertTrue(np.isnan(self.in_arr).any())
        self.assertFalse(np.isnan(self.out).any())
        self.assertTrue((self.out == 1).all())
        return

    def test_naninterp_bad_input_shape(self):
        """Test raises ValueError with an unexpted input shape."""
        # Reshape the input
        self.in_arr = np.ones(shape=(3, 3, 3))

        # Find outliers
        with self.assertRaisesRegex(ValueError, "1D or 2D"):
            filters.naninterp(self.in_arr)
        return
