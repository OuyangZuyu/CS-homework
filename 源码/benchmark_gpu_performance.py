"""Measure Team 7 CUDA FP16 ASR on identical pre-segmented audio."""

import argparse
from contextlib import redirect_stdout
import ctypes
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
from queue import Queue
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave


MODELS = ("medium.en", "large-v3")
ROUNDS = 3
GPU_INDEX = 0
SAMPLE_SECONDS = 0.1
MIB = 1024**2


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_smi(*arguments):
    return subprocess.run(
        ["nvidia-smi", *arguments], capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=15, check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def configure_dlls():
    directories = os.environ.get("GPU_DLL_BINS", "").split(os.pathsep)
    directories = [Path(directory) for directory in directories if directory]
    if not directories or sys.platform != "win32":
        return []
    os.environ["PATH"] = os.pathsep.join([*map(str, directories), os.environ["PATH"]])
    handles = [os.add_dll_directory(str(directory)) for directory in directories]
    for dll in ("cublas64_12.dll", "cudnn64_9.dll", "nvrtc64_120_0.dll"):
        matches = [directory / dll for directory in directories if (directory / dll).is_file()]
        if matches:
            handles.append(ctypes.WinDLL(str(matches[0])))
    return handles


def load_pipeline(project):
    sys.path.insert(0, str(project / "源码"))
    import stage1_asr
    return stage1_asr


def prepare(project, arrays_path, out):
    import numpy as np

    asr = load_pipeline(project)
    source = project / "项目资料" / "field_test"
    manifest = source / "references.json"
    cases = json.loads(manifest.read_text(encoding="utf-8-sig"))
    arrays, clips, segments = [], [], []
    original_samples = 0
    for case in cases:
        path = source / case["audio"]
        with wave.open(str(path), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (asr.SR, 1, 2):
                raise ValueError(f"Unexpected audio format: {path.name}")
            samples = audio.getnframes()
        original_samples += samples
        clips.append({
            "wav": path.relative_to(project).as_posix(), "samples": samples,
            "reference": case["text"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
        queued = Queue()
        with redirect_stdout(StringIO()):
            asr.feed_file(path, asr.Segmenter(), queued, lead_sil_s=1.2, speed=float("inf"))
        while not queued.empty():
            array = np.ascontiguousarray(queued.get_nowait(), dtype="<f4")
            index = len(arrays)
            arrays.append(array)
            segments.append({
                "index": index, "wav": path.relative_to(project).as_posix(), "samples": len(array),
                "sha256_float32_le": hashlib.sha256(array.tobytes()).hexdigest(),
            })
    if len(clips) != 4 or not segments:
        raise ValueError("Expected four reference clips and at least one prepared segment")
    representative = sorted(segments, key=lambda item: item["samples"])[len(segments) // 2]
    np.savez(arrays_path, *arrays)
    info = {
        "manifest": manifest.relative_to(project).as_posix(),
        "sample_rate_hz": asr.SR, "lead_silence_per_wav_seconds": 1.2,
        "wav_seconds": original_samples / asr.SR,
        "segment_seconds": sum(segment["samples"] for segment in segments) / asr.SR,
        "warmup_segment_index": representative["index"], "clips": clips, "segments": segments,
        "stage1_sha256": hashlib.sha256((project / "源码/stage1_asr.py").read_bytes()).hexdigest(),
    }
    save_json(out / "audio.json", info)
    return info


class NvmlSampler:
    class Memory(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]

    class Process(ctypes.Structure):
        _fields_ = [
            ("pid", ctypes.c_uint), ("used_gpu_memory", ctypes.c_ulonglong),
            ("gpu_instance_id", ctypes.c_uint), ("compute_instance_id", ctypes.c_uint),
        ]

    def __enter__(self):
        self.dll = ctypes.WinDLL("nvml.dll")
        if self.dll.nvmlInit_v2():
            raise RuntimeError("NVML initiation failed")
        self.device = ctypes.c_void_p()
        if self.dll.nvmlDeviceGetHandleByIndex_v2(GPU_INDEX, ctypes.byref(self.device)):
            self.dll.nvmlShutdown()
            raise RuntimeError("NVML device lookup failed")
        self.compute_processes = getattr(self.dll, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        self.pid = os.getpid()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.start = time.perf_counter()
        self.phase = "before_load"
        self.samples = []
        self.sample()
        self.thread = threading.Thread(target=self.poll)
        self.thread.start()
        return self

    def sample(self):
        with self.lock:
            memory = self.Memory()
            memory_status = self.dll.nvmlDeviceGetMemoryInfo(self.device, ctypes.byref(memory))
            process_bytes, process_status = None, None
            if self.compute_processes is not None:
                count = ctypes.c_uint(64)
                processes = (self.Process * count.value)()
                process_status = self.compute_processes(self.device, ctypes.byref(count), processes)
                if process_status == 0:
                    process_bytes = next((
                        item.used_gpu_memory for item in processes[:count.value]
                        if item.pid == self.pid and item.used_gpu_memory != 2**64 - 1
                    ), None)
            self.samples.append({
                "elapsed_seconds": time.perf_counter() - self.start, "phase": self.phase,
                "whole_gpu_bytes": memory.used if memory_status == 0 else None,
                "asr_process_bytes": process_bytes, "nvml_memory_status": memory_status,
                "nvml_compute_process_status": process_status,
            })

    def poll(self):
        while not self.stop.wait(SAMPLE_SECONDS):
            self.sample()

    def __exit__(self, *_exc):
        self.stop.set()
        self.thread.join()
        self.dll.nvmlShutdown()


def worker(args):
    import numpy as np

    dll_handles = configure_dlls()
    asr = load_pipeline(args.project)
    import ctranslate2
    import faster_whisper

    audio = json.loads((args.output / "audio.json").read_text(encoding="utf-8"))
    with np.load(args.prepared) as archive:
        segments = [archive[f"arr_{item['index']}"] for item in audio["segments"]]
    for array, entry in zip(segments, audio["segments"], strict=True):
        if hashlib.sha256(array.tobytes()).hexdigest() != entry["sha256_float32_le"]:
            raise ValueError(f"Segment {entry['index']} failed its input hash")
    model_path = args.models / args.worker
    if not (model_path / "model.bin").is_file():
        raise FileNotFoundError(f"Local weights missing for {args.worker}")
    results, errors = [], []
    with NvmlSampler() as sampler:
        sampler.phase = "load"
        model = faster_whisper.WhisperModel(
            str(model_path), device="cuda", device_index=GPU_INDEX, compute_type="float16",
            local_files_only=True,
        )
        device, precision = model.model.device, model.model.compute_type
        if (device, precision) != ("cuda", "float16"):
            raise RuntimeError(f"Unexpected execution mode {device}/{precision}")
        sampler.sample()
        sampler.phase = "warmup"
        asr.speech_to_text(segments[audio["warmup_segment_index"]], model)
        sampler.sample()
        process_info = run_smi("--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits")
        for round_no in range(1, ROUNDS + 1):
            print(f"{args.worker} round {round_no}/{ROUNDS} on {device}/{precision}", flush=True)
            sampler.phase = f"round_{round_no}"
            calls = []
            for i, segment in enumerate(segments):
                start = time.perf_counter_ns()
                try:
                    transcript = asr.speech_to_text(segment, model)
                except Exception as exc:
                    end = time.perf_counter_ns()
                    errors.append({"round": round_no, "segment_index": i, "type": type(exc).__name__})
                    calls.append({"segment_index": i, "samples": len(segment), "elapsed_ns": end - start,
                                  "success": False})
                else:
                    end = time.perf_counter_ns()
                    calls.append({"segment_index": i, "samples": len(segment), "elapsed_ns": end - start,
                                  "success": True, "text": transcript})
            sampler.sample()
            successful = [call for call in calls if call["success"]]
            samples_sent = sum(call["samples"] for call in successful)
            duration = samples_sent / audio["sample_rate_hz"]
            elapsed = sum(call["elapsed_ns"] for call in successful) / 1e9
            results.append({
                "round": round_no, "complete": len(successful) == len(segments),
                "segment_seconds": duration, "inference_seconds": elapsed,
                "rtf": elapsed / duration if duration else None, "calls": calls,
            })

    phase_rows = {row["phase"] for row in sampler.samples if row["asr_process_bytes"] is not None}
    phases_required = {"load", "warmup", *(f"round_{n}" for n in range(1, ROUNDS + 1))}
    memory_kind = "asr_process" if phases_required <= phase_rows else "whole_gpu"
    baseline = sampler.samples[0]["whole_gpu_bytes"]
    whole_memory = [row["whole_gpu_bytes"] for row in sampler.samples if row["whole_gpu_bytes"] is not None]
    process_memory = [row["asr_process_bytes"] for row in sampler.samples if row["asr_process_bytes"] is not None]
    peak = max(process_memory) if memory_kind == "asr_process" else max(whole_memory, default=None)
    record = {
        "model": args.worker, "pid": sampler.pid, "gpu_index": GPU_INDEX, "device": device,
        "precision": precision, "python": sys.version.split()[0],
        "faster_whisper": faster_whisper.__version__, "ctranslate2": ctranslate2.__version__,
        "rounds": results, "errors": errors,
        "median_rtf": statistics.median(row["rtf"] for row in results) if not errors else None,
        "memory": {
            "tool": "NVIDIA NVML", "nominal_sample_interval_seconds": SAMPLE_SECONDS,
            "reported_peak_kind": memory_kind, "peak_mib": peak / MIB if peak is not None else None,
            "whole_gpu_baseline_mib": baseline / MIB if baseline is not None else None,
            "whole_gpu_peak_mib": max(whole_memory) / MIB if whole_memory else None,
            "nvidia_smi_process_probe": {"exit_code": process_info.returncode,
                                         "stdout": process_info.stdout.strip(), "stderr": process_info.stderr.strip()},
            "samples": sampler.samples,
        },
    }
    save_json(args.output / f"{args.worker}.json", record)
    print(f"{args.worker}: median RTF {record['median_rtf']}, {memory_kind} peak {record['memory']['peak_mib']} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, help="Optional path to the same local CTranslate2 weights")
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--prepared", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.project = args.project.resolve()
    args.output = args.output.resolve()
    args.models = (args.models or args.project / "项目资料" / "models").resolve()
    if args.worker:
        worker(args)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    smi = run_smi("--query-gpu=index,name,driver_version,memory.total,driver_model.current", "--format=csv")
    if smi.returncode:
        raise RuntimeError(f"nvidia-smi failed: {smi.stderr}")
    snapshot = run_smi()
    (args.output / "nvidia-smi.txt").write_text(smi.stdout + "\n" + snapshot.stdout, encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="asr-segments-", dir=args.output) as temporary:
        prepared = Path(temporary) / "segments.npz"
        info = prepare(args.project, prepared, args.output)
        print(f"Prepared {len(info['segments'])} segments, {info['segment_seconds']:.3f} s", flush=True)
        for name in MODELS:
            subprocess.run([
                sys.executable, "-B", "-u", "-X", "utf8", __file__, "--project", str(args.project),
                "--output", str(args.output), "--models", str(args.models),
                "--worker", name, "--prepared", str(prepared),
            ], check=True)
    models = []
    for name in MODELS:
        record = json.loads((args.output / f"{name}.json").read_text(encoding="utf-8"))
        models.append({
            "model": name, "pid": record["pid"], "device": record["device"],
            "precision": record["precision"], "faster_whisper": record["faster_whisper"],
            "ctranslate2": record["ctranslate2"], "median_rtf": record["median_rtf"],
            "peak_kind": record["memory"]["reported_peak_kind"], "peak_mib": record["memory"]["peak_mib"],
            "whole_gpu_baseline_mib": record["memory"]["whole_gpu_baseline_mib"],
            "raw_record": f"{name}.json", "exceptions": len(record["errors"]),
        })
    save_json(args.output / "summary.json", {
        "gpu_query": smi.stdout.strip(), "scope": "Four original WAVs, fixed ASR segments",
        "original_wav_seconds": info["wav_seconds"], "prepared_segment_seconds": info["segment_seconds"],
        "segment_count": len(info["segments"]), "timed_rounds_per_model": ROUNDS, "models": models,
    })


if __name__ == "__main__":
    main()
