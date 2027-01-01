#!/usr/bin/env bash
# Downloads the speech model (~1.8 GB) into ./asr_models with resume + auto-retry on stalls.
set -u
DEST="$(dirname "$0")/asr_models"
BASE="https://huggingface.co/ailabpvtltd/sravaani-nepali-english-codemix-asr/resolve/main"
f="sravaani-ne-en-codemix-12ep.nemo"
mkdir -p "$DEST"
if [ ! -f "$DEST/$f" ]; then
  for attempt in $(seq 1 100); do
    # -C - resumes; speed-limit/time aborts a stalled connection so we can retry
    if curl -L -f -sS -C - --speed-limit 50000 --speed-time 60 -o "$DEST/$f.part" "$BASE/$f"; then
      mv "$DEST/$f.part" "$DEST/$f"; echo "OK $f"; break
    fi
    echo "retry $f (attempt $attempt, have $(du -m "$DEST/$f.part" 2>/dev/null | cut -f1) MB)"; sleep 3
  done
fi
[ -f "$DEST/$f" ] && echo "MODEL_READY $DEST/$f" || echo "MODEL_FAILED"
