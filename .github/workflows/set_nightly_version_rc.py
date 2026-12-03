# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This module bumps the Lightning release-candidate version by one unit.
"""

import os
import re

version_file_path = os.path.join(os.path.dirname(__file__), "../../pennylane_lightning/core/_version.py")

assert os.path.isfile(version_file_path)

with open(version_file_path, "r+", encoding="UTF-8") as f:
    lines = f.readlines()

    version_line = lines[-1]
    assert "__version__ = " in version_line
    pre_release_pattern = r"(\d+\.\d+\.\d+(?:a|b)\d+)[-.]dev(\d+)"
    pre_release_match = re.search(pre_release_pattern, version_line)
    pattern = r"(\d+)\.(\d+)\.(\d+)[-_]rc(\d+)"
    match = re.search(pattern, version_line)
    if pre_release_match:
        # Case 1: Version is a pre-release RC build (e.g. 0.46.0b1-dev3)
        pre_release, dev = pre_release_match.groups()
        replacement = f'__version__ = "{pre_release}-dev{int(dev)+1}"\n'
    elif match:
        # Case 2: Version has RC suffix
        major, minor, bug, rc = match.groups()
        replacement = f'__version__ = "{major}.{minor}.{bug}_rc{int(rc)+1}"\n'
    else:
        # Case 3: Version has no RC suffix
        base_pattern = r"(\d+)\.(\d+)\.(\d+)"
        base_match = re.search(base_pattern, version_line)
        assert base_match, "Version string must be in format X.Y.Z, X.Y.Z-rcN or X.Y.ZbN-devN"
        major, minor, bug = base_match.groups()
        replacement = f'__version__ = "{major}.{minor}.{bug}_rc0"\n'

    lines[-1] = replacement

    f.seek(0)
    f.writelines(lines)
    f.truncate()
