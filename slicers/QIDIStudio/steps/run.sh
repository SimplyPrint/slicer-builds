#!/bin/bash
set -euo pipefail

bash ./tools/run_config_dump.sh \
  --source slicer-src \
  --output slicer-out \
  --translation-domain QIDIStudio \
  --executable build/src/qidi-studio \
  --executable build/src/Release/qidi-studio
