#!/usr/bin/env python
# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility wrapper for ``memor-benchmark-memory``."""

from memor.cli.benchmark_memory import main

if __name__ == "__main__":
    main()
