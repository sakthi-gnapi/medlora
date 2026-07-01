import io
import numpy as np
import soundfile as sf
from datasets import DatasetDict, Dataset


TARGET_SR = 16_000
CHUNK_SEC = 30.0
CHUNK_SAMPLES = int(CHUNK_SEC * TARGET_SR)


TARGET_SR = 16_000


def decode_audio(example: dict) -> dict:
    path = example["audio_path"]
    start_sec = example["start"]
    end_sec = example["end"]

    info = sf.info(path)
    sr = info.samplerate

    start_frame = int(start_sec * sr)
    end_frame = int(end_sec * sr)
    num_frames = max(end_frame - start_frame, 1)

    arr, sr_read = sf.read(
        path,
        start=start_frame,
        frames=num_frames,
        dtype="float32",
        always_2d=False,
    )

    # collapse to mono if the source is stereo
    if arr.ndim > 1:
        arr = arr.mean(axis=1)

    # resample if source isn't already 16kHz (Primock57 audio should be, but just in case)
    if sr_read != TARGET_SR:
        import librosa
        arr = librosa.resample(arr, orig_sr=sr_read, target_sr=TARGET_SR)
        sr_read = TARGET_SR

    return {"audio_array": arr.tolist(), "sampling_rate": sr_read}


def chunk_long_split(dataset_split: Dataset) -> Dataset:
    """
    Splits each long (unchunked) consultation into ~30s audio chunks,
    with proportional text slicing by character offset.
    Uses a generator + from_generator to avoid materializing the
    entire chunked dataset in memory before fingerprinting.
    """
    def gen():
        for ex in dataset_split:
            audio = np.asarray(ex["audio_array"], dtype=np.float32)
            total_samples = len(audio)
            total_sec = total_samples / TARGET_SR
            text = ex["sentence"]
            n_chunks = max(1, int(np.ceil(total_sec / CHUNK_SEC)))

            for i in range(n_chunks):
                start = i * CHUNK_SAMPLES
                end = min(start + CHUNK_SAMPLES, total_samples)
                chunk_audio = audio[start:end]
                if len(chunk_audio) < TARGET_SR:
                    continue

                char_start = int(len(text) * (start / total_samples))
                char_end = int(len(text) * (end / total_samples))
                chunk_text = text[char_start:char_end].strip()

                yield {
                    "file_name": f"{ex['file_name']}_chunk_{i}",
                    "audio_array": chunk_audio.tolist(),
                    "sampling_rate": TARGET_SR,
                    "sentence": chunk_text,
                }

    return Dataset.from_generator(gen)


def decode_dataset(dataset: DatasetDict) -> tuple:
    print("\n" + "=" * 60)
    print("STEP 2: Decoding audio with soundfile (16 kHz)")
    print("=" * 60)

    for split in ("train", "validation", "test"):
        print(f"  Decoding {split} ...")
        dataset[split] = dataset[split].map(decode_audio, writer_batch_size=8)

    # train is already pre-chunked into 30s pieces — leave it alone.
    # validation/test are full consultations — chunk them to match.
    for split in ("validation", "test"):
        before = len(dataset[split])
        dataset[split] = chunk_long_split(dataset[split])
        after = len(dataset[split])
        print(f"  Chunked {split}: {before} consultations -> {after} chunks")
        
    VAL_LIMIT = 100
    if len(dataset["validation"]) > VAL_LIMIT:
        dataset["validation"] = dataset["validation"].shuffle(
            seed=42).select(range(VAL_LIMIT))
        print(f"  Capped validation to {len(dataset['validation'])} chunks")
    sample = dataset["train"][0]
    arr = np.array(sample["audio_array"], dtype=np.float32)
    audio_len_sec = len(arr)/16000
    print(audio_len_sec)

    print(f"\n  audio shape   : {arr.shape}")
    print(f"  sampling rate : {sample['sampling_rate']} Hz  OK")
    print(f"  ground truth  : {sample['sentence'][:200]}")

    print(f"\nSplit sizes:")
    for split in dataset:
        print(f"  {split:12s}: {len(dataset[split])} examples")

    return dataset, sample, arr
