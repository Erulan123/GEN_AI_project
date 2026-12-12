"""runs a YourMT3+ model on a test set and saves the midi files, the time and the memory it used"""

import argparse
import contextlib
import dataclasses
import importlib
import io
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
PROJECT, YOURMT3 = common.PROJECT, common.YOURMT3

sys.path.insert(0, str(YOURMT3 / "amt" / "src"))
sys.path.insert(0, str(YOURMT3))

MODELS = {
    "main": {
        "name": "YPTF.MoE+Multi (noPS)",
        "args": [common.MAIN_CHECKPOINT,
                 "-p", "2024", "-tk", "mc13_full_plus_256", "-dec", "multi-t5", "-nl", "26",
                 "-enc", "perceiver-tf", "-sqr", "1", "-ff", "moe", "-wf", "4", "-nmoe", "8",
                 "-kmoe", "2", "-act", "silu", "-epe", "rope", "-rp", "1", "-ac", "spec",
                 "-hop", "300", "-atc", "1", "-pr", "16"],
    },
    "small": {
        "name": "YPTF+Single (noPS)",
        "args": ["ptf_all_cross_rebal5_mirst_xk2_edr005_attend_c_full_plus_b100@model.ckpt",
                 "-p", "2024", "-enc", "perceiver-tf", "-ac", "spec", "-hop", "300",
                 "-atc", "1", "-pr", "16"],
    },
}


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
PRECISIONS = list(DTYPES) + ["int8"]


def list_recordings(test_set: str, limit: int | None = None) -> list[tuple[str, Path]]:
    recordings = [(row["id"], PROJECT / row["audio"]) for row in common.read_split(test_set)]
    if not recordings:
        sys.exit(f"No recordings found for test set '{test_set}'.")
    return recordings[:limit] if limit else recordings


@torch.no_grad()
def generate_without_cache(decoder, decoder_type, embed_tokens, lm_head, encoder_hidden_states, shift_right_fn,
                           prefix_ids=None, max_length=1024, stop_at_eos=True, eos_id=1, pad_id=0,
                           decoder_start_token_id=0, debug=False):
    bsz = encoder_hidden_states.shape[0]
    device = encoder_hidden_states.device
    shape = (bsz, 1) if decoder_type == "t5" else (bsz, decoder.num_channels, 1)

    if prefix_ids is not None and prefix_ids.numel() > 0:
        input_ids = shift_right_fn(prefix_ids)
        prefix_length = prefix_ids.shape[-1]
    else:
        input_ids = torch.full(shape, decoder_start_token_id, dtype=torch.long, device=device)
        prefix_length = 0

    def logits_of(ids):
        hidden = decoder(inputs_embeds=embed_tokens(ids), encoder_hidden_states=encoder_hidden_states,
                         use_cache=False, return_dict=True)["last_hidden_state"]
        return lm_head(hidden)

    pred_ids = logits_of(input_ids).argmax(-1)
    next_ids = pred_ids[..., -1:]
    unfinished = torch.ones(shape, dtype=torch.long, device=device)
    for _ in range(max_length - prefix_length - 1):
        input_ids = torch.cat((input_ids, next_ids), dim=-1)
        new_ids = logits_of(input_ids)[..., -1:, :].argmax(-1)
        next_ids = new_ids.clone()
        if eos_id is not None:
            new_ids = new_ids * unfinished + pad_id * (1 - unfinished)
        pred_ids = torch.cat((pred_ids, new_ids), dim=-1)
        if eos_id is not None:
            unfinished = unfinished * new_ids.ne(eos_id).long()
            if stop_at_eos and unfinished.max() == 0:
                break
    return pred_ids


@contextlib.contextmanager
def inside(folder: Path):
    here = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(here)


class MaskedHead(torch.nn.Module):
    def __init__(self, head: torch.nn.Module, allowed_ids: list[int], vocab_size: int):
        super().__init__()
        self.head = head
        allowed = torch.zeros(vocab_size, dtype=torch.bool)
        allowed[allowed_ids] = True
        self.register_buffer("blocked", ~allowed)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.head(hidden)
        return logits.masked_fill(self.blocked.to(logits.device), float("-inf"))


def singing_token_ids(codec) -> list[int]:
    from utils.note_event_dataclasses import Event

    def ids(event_type, values):
        return [codec.encode_event(Event(event_type, value)) for value in values]

    low, high = common.SINGING_RANGE
    shift_min, shift_max = codec.event_type_range("shift")
    allowed = (ids("EOS", [0]) + list(range(shift_min, shift_max + 1)) + ids("pitch", range(low, high + 1))
               + ids("velocity", [0, 1]) + ids("tie", [0]) + ids("program", [common.SINGING_PROGRAM]))
    assert ids("program", [common.SINGING_PROGRAM]) == [440] and ids("pitch", [60]) == [269], "vocabulary changed"
    return sorted(allowed)


def one_channel(generate, channel: int, head: torch.nn.Module | None = None):
    def generate_one_channel(decoder, decoder_type, embed_tokens, lm_head, encoder_hidden_states, **options):
        all_channels = decoder.num_channels
        decoder.num_channels = 1
        try:
            return generate(decoder=decoder, decoder_type=decoder_type, embed_tokens=embed_tokens,
                            lm_head=head or lm_head,
                            encoder_hidden_states=encoder_hidden_states[:, channel:channel + 1], **options)
        finally:
            decoder.num_channels = all_channels
    return generate_one_channel


def set_decoding(model: torch.nn.Module, kv_cache: bool = True, singing_only: bool = False,
                 constrain: bool = False) -> None:
    import model.ymt3 as ymt3
    from model.t5mod_helper import task_cond_dec_generate

    generate = task_cond_dec_generate if kv_cache else generate_without_cache
    if singing_only:
        if model.decoder_type != "multi-t5":
            sys.exit("--singing-only needs a multi-channel model (--model main).")
        head = None
        if constrain:
            allowed = singing_token_ids(model.task_manager.tokenizer.codec)
            head = MaskedHead(model.lm_head, allowed, model.task_manager.num_tokens)
        generate = one_channel(generate, common.SINGING_CHANNEL, head)
    elif constrain:
        sys.exit("--constrain works with --singing-only only.")
    ymt3.task_cond_dec_generate = generate


def kv_cache_mb(model: torch.nn.Module, rows: int, length: int, bytes_per_number: int) -> float:
    config = model.decoder.config
    encoder_length = model.model_cfg["feat_length"]
    numbers = config.num_layers * 2 * config.num_heads * config.d_kv * (length + encoder_length) * rows
    return round(numbers * bytes_per_number / 2**20, 1)


def load_model(model: str, checkpoint: str | None = None, precision: str = "fp32",
               device: str = "cuda") -> torch.nn.Module:
    from model_helper import load_model_checkpoint

    with inside(YOURMT3):
        model_args = [checkpoint or MODELS[model]["args"][0]] + MODELS[model]["args"][1:]
        loaded = load_model_checkpoint(args=model_args, device="cpu")
    loaded = loaded.to(device).eval()

    if precision == "int8":
        # dynamic INT8 quantization of the nn.Linear layers (Jue, H2)
        engines = torch.backends.quantized.supported_engines
        arm = platform.machine().lower() in ("arm64", "aarch64")
        torch.backends.quantized.engine = "qnnpack" if arm and "qnnpack" in engines else "fbgemm" if "fbgemm" in engines else engines[-1]
        n_linear = sum(isinstance(m, torch.nn.Linear) for m in loaded.modules())
        loaded = torch.ao.quantization.quantize_dynamic(loaded, {torch.nn.Linear}, dtype=torch.qint8)
        print(f"INT8: {n_linear} Linear layers quantized (engine: {torch.backends.quantized.engine})")
    elif precision != "fp32":
        dtype = DTYPES[precision]
        loaded.to(dtype)
        loaded.spectrogram.float()
        loaded.spectrogram.register_forward_hook(lambda module, inputs, output: output.to(dtype))
    return loaded


def quiet_pieces(pieces: torch.Tensor, below_db: float) -> torch.Tensor:
    rms = pieces.float().pow(2).mean(dim=(1, 2)).sqrt()
    return rms < rms.max() * 10 ** (-below_db / 20)


def shift_notes(notes: list, seconds: float) -> list:
    """moves every note `seconds` earlier; drops the notes that end in the padding, cuts the ones that start in it"""
    shifted = []
    for note in notes:
        onset, offset = note.onset - seconds, note.offset - seconds
        if offset <= 0:
            continue
        shifted.append(dataclasses.replace(note, onset=max(0.0, onset), offset=offset))
    return shifted


def transcribe_file(model: torch.nn.Module, audio_path: Path, batch_size: int, device: str = "cuda",
                    skip_silence_db: float | None = None, shift: float = 0.0) -> tuple[list, float, list[int], int]:
    """shift: seconds of silence put before the audio, so the piece borders move by that much; the notes are moved
    back by the same amount, so they line up with the original audio"""
    from utils.audio import slice_padded_array
    from utils.event2note import merge_zipped_note_events_and_ties_to_notes
    from utils.note2event import mix_notes

    sample_rate = model.audio_cfg["sample_rate"]
    segment = model.audio_cfg["input_frames"]

    audio, sr = torchaudio.load(str(audio_path))
    audio = torch.mean(audio, dim=0).unsqueeze(0)
    audio = torchaudio.functional.resample(audio, sr, sample_rate)
    audio_seconds = audio.shape[-1] / sample_rate
    padding = round(shift * sample_rate)
    if padding:
        audio = torch.nn.functional.pad(audio, (padding, 0))
    pieces = slice_padded_array(audio, segment, segment)
    pieces = torch.from_numpy(pieces.astype("float32")).to(device).unsqueeze(1)
    start_times = [segment * i / sample_rate for i in range(pieces.shape[0])]

    skipped = 0
    if skip_silence_db is not None:
        keep = ~quiet_pieces(pieces, skip_silence_db)
        skipped = int((~keep).sum())
        pieces = pieces[keep]
        start_times = [time for time, kept in zip(start_times, keep.tolist(), strict=True) if kept]

    with torch.no_grad():
        tokens, _ = model.inference_file(bsz=batch_size, audio_segments=pieces)

    notes_per_channel = []
    for channel in range(tokens[0].shape[1]):
        tokens_channel = [array[:, channel, :] for array in tokens]
        events, _, _ = model.task_manager.detokenize_list_batches(tokens_channel, start_times, return_events=True)
        notes_channel, _ = merge_zipped_note_events_and_ties_to_notes(events)
        notes_per_channel.append(notes_channel)
    notes = mix_notes(notes_per_channel)
    if padding:
        notes = shift_notes(notes, padding / sample_rate)

    steps = [array.shape[-1] for array in tokens]
    return notes, audio_seconds, steps, skipped


def save_midi(model: torch.nn.Module, notes: list, midi_dir: Path, recording_id: str) -> None:
    from utils.utils import write_model_output_as_midi

    write_model_output_as_midi(notes, str(midi_dir.parent), recording_id, model.midi_output_inverse_vocab)
    (midi_dir.parent / "model_output" / f"{recording_id}.mid").replace(midi_dir / f"{recording_id}.mid")


def model_size_mb(model: torch.nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return round(buffer.getbuffer().nbytes / 2**20, 1)


def peak_cpu_memory_mb() -> int:
    try:
        import resource
    except ImportError:
        import psutil
        return round(psutil.Process().memory_info().peak_wset / 2**20)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 2**20 if sys.platform == "darwin" else peak / 2**10)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe a test set with YourMT3+.")
    parser.add_argument("--test-set", required=True, help="e.g. n20emv2_test, csd_test2, csd_test3, tonas_test")
    parser.add_argument("--model", default="main", choices=list(MODELS))
    parser.add_argument("--checkpoint", help="another checkpoint of the model, e.g. csd_overfit@last.ckpt")
    parser.add_argument("--run-name", help="folder under outputs/ (default: baseline, baseline_small, or the checkpoint's name)")
    parser.add_argument("--batch-size", type=int, default=8, help="2 s pieces per batch (default: 8, as in the demo)")
    parser.add_argument("--precision", default="fp32", choices=PRECISIONS, help="fp32 (default), bf16, fp16, or int8 (CPU only)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cuda (default) or cpu")
    parser.add_argument("--no-kv-cache", action="store_true", help="decode without the KV cache (slower, same notes)")
    parser.add_argument("--singing-only", action="store_true", help="decode only the singing channel (11 of 13)")
    parser.add_argument("--constrain", action="store_true", help="with --singing-only: allow only solo-singing tokens")
    parser.add_argument("--skip-silence", type=float, metavar="DB",
                        help="skip 2 s pieces more than DB decibels quieter than the loudest (off by default)")
    parser.add_argument("--shift", type=float, default=0.0, metavar="SECONDS",
                        help="put SECONDS of silence before the audio so the 2.048 s piece borders move, then move "
                             "the notes back (e.g. 1.024, half a piece; off by default)")
    parser.add_argument("--limit", type=int, help="only the first N recordings, for a quick test")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.run_name:
        run_name = args.run_name
    elif args.checkpoint:
        run_name = args.checkpoint.split("@")[0]
    else:
        run_name = "baseline" if args.model == "main" else f"baseline_{args.model}"
    out_dir = PROJECT / "outputs" / run_name / args.test_set
    midi_dir = out_dir / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)

    if args.precision == "int8" and args.device != "cpu":
        sys.exit("INT8 (PyTorch dynamic quantization) runs on the CPU only: add --device cpu")
    cuda = args.device == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    recordings = list_recordings(args.test_set, args.limit)
    print(f"{args.test_set}: {len(recordings)} recordings, model {args.model} -> {out_dir.relative_to(PROJECT).as_posix()}")
    model = load_model(args.model, args.checkpoint, args.precision, args.device)
    set_decoding(model, kv_cache=not args.no_kv_cache, singing_only=args.singing_only, constrain=args.constrain)

    print("Warm-up (not timed)...")
    transcribe_file(model, recordings[0][1], args.batch_size, args.device, args.skip_silence, args.shift)

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    rows, longest_batch = [], 0
    for i, (recording_id, audio_path) in enumerate(recordings, start=1):
        sync()
        start = time.perf_counter()
        notes, audio_seconds, steps, skipped = transcribe_file(model, audio_path, args.batch_size, args.device,
                                                               args.skip_silence, args.shift)
        sync()
        seconds = time.perf_counter() - start

        save_midi(model, notes, midi_dir, recording_id)
        programs = Counter(note.program for note in notes if not note.is_drum)
        row = {
            "id": recording_id,
            "audio_seconds": round(audio_seconds, 2),
            "transcribe_seconds": round(seconds, 3),
            "notes": len(notes),
            "decoder_steps_per_batch": round(sum(steps) / len(steps), 1),
            "instruments": " ".join(f"{program}:{count}" for program, count in sorted(programs.items())),
        }
        if args.skip_silence is not None:
            row["skipped_pieces"] = skipped
        rows.append(row)
        longest_batch = max(longest_batch, *steps)
        print(f"  [{i}/{len(recordings)}] {recording_id}: {audio_seconds:.1f} s audio, {seconds:.2f} s, {len(notes)} notes")

    (out_dir / "model_output").rmdir()

    common.write_csv(out_dir / "timing.csv", rows)

    channels = 1 if args.singing_only else model.task_manager.num_decoding_channels
    bytes_per_number = 2 if args.precision in ("bf16", "fp16") else 4
    total_audio = sum(row["audio_seconds"] for row in rows)
    total_time = sum(row["transcribe_seconds"] for row in rows)
    info = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "test_set": args.test_set,
        "recordings": len(rows),
        "model": MODELS[args.model]["name"],
        "checkpoint": args.checkpoint or MODELS[args.model]["args"][0],
        "weights": "int8 (dynamic, Linear layers)" if args.precision == "int8" else str(DTYPES[args.precision]).removeprefix("torch."),
        "model_size_MB": model_size_mb(model),
        "device": args.device,
        "batch_size": args.batch_size,
        "kv_cache": not args.no_kv_cache,
        "decoding": {"singing_only": args.singing_only, "constrain": args.constrain,
                     "skip_silence_db": args.skip_silence, "shift_s": args.shift},
        "max_rows_decoded_at_once": args.batch_size * channels,
        "kv_cache_MB_longest_batch": kv_cache_mb(model, args.batch_size * channels, longest_batch, bytes_per_number)
                                     if not args.no_kv_cache else None,
        "skipped_pieces": sum(row.get("skipped_pieces", 0) for row in rows),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "cpu": platform.processor() or platform.machine(),
        "cpu_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "total_audio_minutes": round(total_audio / 60, 2),
        "total_transcribe_seconds": round(total_time, 1),
        "seconds_per_minute_of_audio": round(total_time / (total_audio / 60), 2),
        "minutes_of_audio_per_second": round((total_audio / 60) / total_time, 3),
        "peak_gpu_memory_MB": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None,
        "peak_cpu_memory_MB": None if cuda else peak_cpu_memory_mb(),
        "mean_decoder_steps_per_batch": round(sum(row["decoder_steps_per_batch"] for row in rows) / len(rows), 1),
        "timing_note": "per file: audio loading + model + tokens to notes; MIDI writing not included; one warm-up file before timing",
    }
    with open(out_dir / "run_info.json", "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2)

    print(f"\nDone: {info['total_audio_minutes']} min of audio in {info['total_transcribe_seconds']} s "
          f"({info['seconds_per_minute_of_audio']} s per minute of audio), "
          f"peak {'GPU' if cuda else 'CPU process'} memory "
          f"{info['peak_gpu_memory_MB'] if cuda else info['peak_cpu_memory_MB']} MB, model size {info['model_size_MB']} MB")


if __name__ == "__main__":
    main()
