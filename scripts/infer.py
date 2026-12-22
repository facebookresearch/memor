#!/usr/bin/env python
# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility wrapper for ``memor-infer``."""

from memor.cli._arguments import video_frames as video_frames
from memor.cli.infer import main

if __name__ == "__main__":
    main()
