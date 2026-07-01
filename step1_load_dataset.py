"""
Step 1: Load Primock57 directly from local GitHub clone
==========================================================
Reads doctor + patient TextGrid transcripts (with real per-utterance
timestamps) and pairs them with consultation audio. Produces
utterance-aligned ~30s chunks — never splitting an utterance across
a chunk boundary — instead of the character-proportional guessing
used with the old HF mirror.
"""

import os
import glob
import random
from dataclasses import dataclass
from typing import List
from datasets import Dataset, DatasetDict
from step0_textgridparser import parse_textgrid, Utterance

DATASET_ROOT = r"D:\files (5)\files (5)\dataset\primock57"
TRANSCRIPTS_DIR = os.path.join(DATASET_ROOT, "transcripts")
AUDIO_DIR = os.path.join(DATASET_ROOT, "audio")

CHUNK_TARGET_SEC = 28.0   # pack utterances up to this long, leaves headroom under 30s
TRAIN_FRAC = 0.80
VAL_FRAC = 0.10
# remainder goes to test


@dataclass
class Chunk:
    consultation_id: str
    audio_path: str
    start: float
    end: float
    text: str


def find_consultation_ids() -> List[str]:
    """Discover consultation IDs from *_doctor.TextGrid filenames."""
    doctor_files = glob.glob(os.path.join(
        TRANSCRIPTS_DIR, "*_doctor.TextGrid"))
    ids = [os.path.basename(f).replace("_doctor.TextGrid", "")
           for f in doctor_files]
    return sorted(ids)


def merge_utterances(consultation_id: str) -> List[Utterance]:
    """Load and merge doctor + patient utterances into chronological order."""
    doctor_path = os.path.join(
        TRANSCRIPTS_DIR, f"{consultation_id}_doctor.TextGrid")
    patient_path = os.path.join(
        TRANSCRIPTS_DIR, f"{consultation_id}_patient.TextGrid")

    utts = []
    if os.path.exists(doctor_path):
        utts.extend(parse_textgrid(doctor_path))
    if os.path.exists(patient_path):
        utts.extend(parse_textgrid(patient_path))

    utts.sort(key=lambda u: u.start)
    return utts


def find_audio_path(consultation_id: str) -> str:
    """Locate the .wav file for a consultation."""
    candidate = os.path.join(AUDIO_DIR, f"{consultation_id}.wav")
    if os.path.exists(candidate):
        return candidate
    # fallback: search for anything containing the consultation id
    matches = glob.glob(os.path.join(AUDIO_DIR, f"*{consultation_id}*.wav"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No audio file found for {consultation_id}")


def pack_into_chunks(consultation_id: str, audio_path: str,
                     utts: List[Utterance], target_sec: float) -> List[Chunk]:
    """
    Greedily pack consecutive utterances into chunks up to target_sec long.
    Never splits a single utterance across chunks. If one utterance alone
    exceeds target_sec, it becomes its own (longer) chunk.
    """
    chunks = []
    current_utts: List[Utterance] = []
    chunk_start = None

    def flush():
        if not current_utts:
            return
        text = " ".join(u.text for u in current_utts)
        chunks.append(Chunk(
            consultation_id=consultation_id,
            audio_path=audio_path,
            start=current_utts[0].start,
            end=current_utts[-1].end,
            text=text,
        ))

    for u in utts:
        if chunk_start is None:
            chunk_start = u.start
            current_utts = [u]
            continue

        prospective_end = u.end
        if (prospective_end - chunk_start) > target_sec and current_utts:
            flush()
            current_utts = [u]
            chunk_start = u.start
        else:
            current_utts.append(u)

    flush()
    return chunks


def load_primock_med() -> dict:
    print("=" * 60)
    print("STEP 1: Loading Primock57 from local GitHub clone")
    print("=" * 60)

    consultation_ids = find_consultation_ids()
    print(f"  Found {len(consultation_ids)} consultations")

    all_chunks: List[Chunk] = []
    for cid in consultation_ids:
        utts = merge_utterances(cid)
        if not utts:
            print(f"  WARNING: no utterances found for {cid}, skipping")
            continue
        audio_path = find_audio_path(cid)
        chunks = pack_into_chunks(cid, audio_path, utts, CHUNK_TARGET_SEC)
        all_chunks.extend(chunks)

    print(f"  Built {len(all_chunks)} utterance-aligned chunks total")

    # Split by consultation (not by chunk) so no consultation leaks across splits
    random.seed(42)
    shuffled_ids = consultation_ids.copy()
    random.shuffle(shuffled_ids)

    n = len(shuffled_ids)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)

    train_ids = set(shuffled_ids[:n_train])
    val_ids = set(shuffled_ids[n_train:n_train + n_val])
    test_ids = set(shuffled_ids[n_train + n_val:])

    splits = {"train": [], "validation": [], "test": []}
    for c in all_chunks:
        if c.consultation_id in train_ids:
            splits["train"].append(c)
        elif c.consultation_id in val_ids:
            splits["validation"].append(c)
        else:
            splits["test"].append(c)

    for split, chunks in splits.items():
        print(f"  {split:12s}: {len(chunks)} chunks "
              f"from {len(set(c.consultation_id for c in chunks))} consultations")

    def chunks_to_dataset(chunks: List[Chunk]) -> Dataset:
        return Dataset.from_dict({
            "file_name": [f"{c.consultation_id}_{i}" for i, c in enumerate(chunks)],
            "audio_path": [c.audio_path for c in chunks],
            "start": [c.start for c in chunks],
            "end": [c.end for c in chunks],
            "sentence": [c.text for c in chunks],
        })


    dataset_dict = DatasetDict({
        split: chunks_to_dataset(chunks)
        for split, chunks in splits.items()
    })
    return dataset_dict





if __name__ == "__main__":
    dataset = load_primock_med()
