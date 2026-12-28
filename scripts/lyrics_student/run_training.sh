#!/usr/bin/env bash
# Train the lyrics student from zero and export it to ONNX for the app.
#
# These are the runs of the released model, in the same order and with the same
# options (there, the first runs heard only a part of the songs). A finished step
# is skipped and a stopped one goes on, so after a stop start the script again.
#
# Needs a GPU, the GTE model in ./model and these libraries (tested versions):
# Python 3.12, torch 2.13, transformers 5.27, soundfile 0.14, soxr 1.2, onnx 1.22,
# onnxscript 0.7, onnxruntime 1.28.
#
# Settings:
#   SOURCE   SQLite file with the songs, see train_lyrics_student.py for its table
#   HELD     text file with the ids of the songs kept out of the training
#   WORK     folder for the work files and the results
#   WHISPER  openai/whisper-small (default) or a folder with its weights
#   OUTPUT   folder for the two ONNX files, default model/lyrics-student-onnx
#   PYTHON   python to use, default python3
#
# Usage:
#   SOURCE=songs.sqlite3 HELD=held.txt WORK=work bash scripts/lyrics_student/run_training.sh

set -euo pipefail

: "${SOURCE:?set SOURCE to the SQLite file with the songs}"
: "${HELD:?set HELD to the text file with the held-out ids}"
: "${WORK:?set WORK to the working folder}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
WHISPER="${WHISPER:-openai/whisper-small}"
OUTPUT="${OUTPUT:-${HERE}/../../model/lyrics-student-onnx}"

student() {
    "${PYTHON}" "${HERE}/train_lyrics_student.py" "$@" --cache "${WORK}"
}

run() {
    local name="$1"
    shift
    if [[ -f "${WORK}/student_${name}.json" ]]; then
        echo "==> ${name} is already trained"
    else
        echo "==> training ${name}"
        student train --name "${name}" --batch 160 --dropout 0.1 "$@"
    fi
}

mkdir -p "${WORK}"

# ---------------------------------------------------------------------------
# 1) Prepare the songs: windows, lyrics vectors, what Whisper hears, titles.
# ---------------------------------------------------------------------------
if [[ ! -f "${WORK}/planned" ]]; then
    student plan --source "${SOURCE}" --held "${HELD}" --held-quiet 500
    touch "${WORK}/planned"
fi
student words
student listen --encoder "${WHISPER}" --pool 2 --windows 8
[[ -f "${WORK}/titles.npz" ]] || student titles --source "${SOURCE}"

SMALL=(--width 512 --layers 2 --stack 2)
BIG=(--width 768 --layers 12 --slots 64 --decoder "${WHISPER}")
WHOLE=(--whole 1 --neighbours 2 --checks 16)
MOVED=(--cuts 0.5 --noise 0.3)

# ---------------------------------------------------------------------------
# 2) The small student: first single windows, then whole songs.
# ---------------------------------------------------------------------------
run small_windows "${SMALL[@]}" --epochs 8 --lr 5e-4 --checks 20
run small_songs "${SMALL[@]}" "${WHOLE[@]}" --epochs 4 --lr 1e-4 --tune small_windows
run small_longer "${SMALL[@]}" "${WHOLE[@]}" --epochs 4 --lr 1e-4 --tune small_songs
run small "${SMALL[@]}" "${WHOLE[@]}" "${MOVED[@]}" --epochs 8 --lr 1e-4 --tune small_longer

# ---------------------------------------------------------------------------
# 3) The big student starts from the Whisper decoder, then learns beside the
#    frozen small one. The last run gives the released model.
# ---------------------------------------------------------------------------
run big_windows "${BIG[@]}" --epochs 8 --lr 3e-4 --checks 10
run pair_start "${BIG[@]}" "${WHOLE[@]}" --alone 1 --epochs 4 --lr 2e-4 --first small_songs --tune big_windows
run pair "${BIG[@]}" "${WHOLE[@]}" "${MOVED[@]}" --alone 1 --titles --epochs 8 --lr 2e-4 --first small --tune pair_start

# ---------------------------------------------------------------------------
# 4) Export: both students in one file, the faster Whisper encoder beside it.
# ---------------------------------------------------------------------------
"${PYTHON}" "${HERE}/export_lyrics_student_to_onnx.py" \
    --checkpoint "${WORK}/student_pair.pt" --whisper "${WHISPER}" --output "${OUTPUT}"
