"""Benchmark the Magic Hour MiniMax H3 I2V API for the Pika Flex fixture.

MagicHour's MiniMax H3 I2V product exposes a 1:1 aspect-ratio choice.  The
current public SDK/OpenAPI snapshot does not document the field on I2V, so the
harness sends the explicit ``aspect_ratio: "1:1"`` field and also uses a square
crop of the exact Pika start frame.  The returned artifact is verified as
square; a server rejection is a hard failure rather than a silent fallback.

The timing split is intentionally explicit:

* upload and API submission are recorded separately;
* queue time is measured from submission completion until the first observed
  ``rendering`` status;
* provider rendering time is measured from the first observed ``rendering``
  status until the first observed ``complete`` status;
* download time is recorded separately and is not included in rendering time.

The provider exposes a rendering state, not raw GPU-kernel timestamps.  The
``rendering`` interval is therefore the narrowest API-visible inference
interval; the 0.5-second polling cadence is recorded as its measurement bound.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
API_BASE = "https://api.magichour.ai"
MODEL = "minimax-h3"
RESOLUTION = "720p"
ASPECT_RATIO = "1:1"
DURATION_SECONDS = 5.0
POLL_SECONDS = 0.5
MAX_WAIT_SECONDS = 3600.0
SOURCE_DEFAULT = Path("/Users/yuvraj/Downloads/rdj_far.webp")
RESULTS_DEFAULT = Path(__file__).with_name("results") / "magichour_pika_flex_720p_square_5s.json"
PROMPT = "make a woman kick him"


def _load_api_key() -> str:
    values: dict[str, str] = {}
    env_file = ROOT / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                values[name.strip()] = value.strip().strip('"').strip("'")
    key = (
        os.environ.get("MAGICHOUR_API_KEY")
        or os.environ.get("MAGIC_HOUR_API_KEY")
        or values.get("MAGICHOUR_API_KEY")
        or values.get("MAGIC_HOUR_API_KEY")
        or ""
    ).strip()
    if not key:
        raise RuntimeError("MAGICHOUR_API_KEY is missing from the environment and .env")
    return key


def _json_request(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    *,
    retries: int = 1,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = response.read().decode("utf-8", "replace")
                parsed = json.loads(raw) if raw else {}
                if not isinstance(parsed, dict):
                    raise RuntimeError(f"Magic Hour returned a non-object JSON response: {parsed!r}")
                return parsed
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            transient = exc.code in {408, 425, 429, 500, 502, 503, 504}
            if not transient or attempt + 1 >= retries:
                raise RuntimeError(
                    f"Magic Hour request failed ({exc.code}) {method} {url}: {raw[:4000]}"
                ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt + 1 >= retries:
                raise RuntimeError(f"Magic Hour request failed {method} {url}: {exc}") from exc
        time.sleep(min(2.0 * (attempt + 1), 8.0))
    raise RuntimeError(f"Magic Hour request failed after retries: {method} {url}")


def _normalize_square(source: Path, target: Path) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "magick",
            str(source),
            "-auto-orient",
            "-strip",
            "-resize",
            "1080x1080^",
            "-gravity",
            "center",
            "-extent",
            "1080x1080",
            "PNG32:" + str(target),
        ],
        check=True,
    )
    identify = subprocess.run(
        ["identify", "-format", "%w %h", str(target)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().split()
    if len(identify) != 2 or identify[0] != identify[1]:
        raise RuntimeError(f"square normalization failed for {target}: identify={identify}")
    return {
        "source": str(source),
        "normalized": str(target),
        "width": int(identify[0]),
        "height": int(identify[1]),
        "method": "center-crop to square; I2V output ratio follows start-frame ratio",
    }


def _upload_image(api_key: str, image_path: Path) -> tuple[str, float]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    started = time.perf_counter()
    response = _json_request(
        "POST",
        f"{API_BASE}/v1/files/upload-urls",
        headers,
        {"items": [{"type": "image", "extension": "png"}]},
    )
    item = (response.get("items") or [None])[0]
    if not isinstance(item, dict) or not item.get("upload_url") or not item.get("file_path"):
        raise RuntimeError(f"Magic Hour upload response was incomplete: {response}")
    upload = urllib.request.Request(
        str(item["upload_url"]),
        data=image_path.read_bytes(),
        method="PUT",
        headers={"Content-Type": "image/png"},
    )
    with urllib.request.urlopen(upload, timeout=300) as result:
        result.read()
    return str(item["file_path"]), time.perf_counter() - started


def _submit(api_key: str, file_path: str) -> tuple[str, dict[str, Any], float]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Idempotency-Key": str(uuid.uuid4()),
    }
    payload = {
        "name": "Pika Flex fixture / MiniMax H3 I2V / 720p square / 5s",
        "model": MODEL,
        "resolution": RESOLUTION,
        "aspect_ratio": ASPECT_RATIO,
        "audio": True,
        "end_seconds": DURATION_SECONDS,
        "style": {"prompt": PROMPT},
        "assets": {"image_file_path": file_path},
    }
    started = time.perf_counter()
    response = _json_request("POST", f"{API_BASE}/v1/image-to-video", headers, payload)
    elapsed = time.perf_counter() - started
    project_id = response.get("id")
    if not isinstance(project_id, str) or not project_id:
        raise RuntimeError(f"Magic Hour submit response omitted project id: {response}")
    return project_id, {"payload": payload, "response": response}, elapsed


def _poll(api_key: str, project_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    started = time.perf_counter()
    first_rendering: float | None = None
    completed: float | None = None
    observations: list[dict[str, Any]] = []
    last_status: str | None = None
    final: dict[str, Any] | None = None
    deadline = started + MAX_WAIT_SECONDS

    while time.perf_counter() < deadline:
        observed_at = time.perf_counter()
        response = _json_request(
            "GET",
            f"{API_BASE}/v1/video-projects/{project_id}",
            headers,
            retries=5,
        )
        details = response.get("data") if isinstance(response.get("data"), dict) else response
        status = str(details.get("status", "")).lower()
        observations.append({
            "status": status,
            "elapsed_seconds": observed_at - started,
            "server_created_at": details.get("created_at"),
        })
        if status != last_status:
            print(json.dumps({"event": "status", "status": status, "elapsed_seconds": observed_at - started}), flush=True)
            last_status = status
        if status == "rendering" and first_rendering is None:
            first_rendering = observed_at
        if status == "complete":
            completed = observed_at
            final = details
            break
        if status in {"error", "canceled", "cancelled"}:
            raise RuntimeError(f"Magic Hour project {project_id} ended with {status}: {details}")
        time.sleep(POLL_SECONDS)

    if final is None or first_rendering is None or completed is None:
        raise TimeoutError(
            f"Magic Hour project {project_id} did not expose a complete rendering interval; "
            f"first_rendering={first_rendering is not None}, final={final is not None}"
        )

    timing = {
        "submit_to_first_rendering_seconds": first_rendering - started,
        "rendering_interval_seconds": completed - first_rendering,
        "submit_to_complete_seconds": completed - started,
        "poll_interval_seconds": POLL_SECONDS,
        "rendering_interval_definition": "first observed rendering status to first observed complete status",
        "queue_excluded_from_rendering_interval": True,
        "polling_uncertainty_seconds": POLL_SECONDS,
        "status_observations": observations,
    }
    return final, timing


def _download(details: dict[str, Any], target: Path) -> float:
    downloads = details.get("downloads")
    if isinstance(downloads, dict):
        downloads = [downloads]
    if not isinstance(downloads, list):
        raise RuntimeError(f"Completed project has no downloads list: {details}")
    url = next(
        (str(item["url"]) for item in downloads if isinstance(item, dict) and str(item.get("url", "")).startswith("http")),
        None,
    )
    if not url:
        raise RuntimeError(f"Completed project has no downloadable URL: {details}")
    started = time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=600) as stream:
        target.write_bytes(stream.read())
    return time.perf_counter() - started


def _probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_streams", "-show_format",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(result.stdout)
    video = next((stream for stream in data.get("streams", []) if stream.get("codec_type") == "video"), {})
    if not video:
        raise RuntimeError(f"Magic Hour output has no video stream: {path}")
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": video.get("r_frame_rate"),
        "duration_seconds": float(video["duration"]),
        "frames": int(video["nb_frames"]) if video.get("nb_frames") else None,
        "bytes": path.stat().st_size,
        "format_duration_seconds": float(data.get("format", {}).get("duration", 0.0)),
    }


def _run_once(
    api_key: str,
    source: Path,
    input_path: Path,
    run_root: Path,
    normalization: dict[str, Any],
    run_number: int,
) -> dict[str, Any]:
    output_path = run_root / "output.mp4"
    file_path, upload_seconds = _upload_image(api_key, input_path)
    project_id, submitted, submit_seconds = _submit(api_key, file_path)
    print(f"Run {run_number}: project_id={project_id}", flush=True)
    details, timing = _poll(api_key, project_id)
    download_seconds = _download(details, output_path)
    video = _probe_video(output_path)
    if video["width"] != video["height"]:
        raise RuntimeError(f"Magic Hour output is not square: {video}")
    final_public = {
        key: value for key, value in details.items() if key not in {"download", "downloads"}
    }
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_number": run_number,
        "provider": "magic_hour",
        "api_endpoint": "/v1/image-to-video",
        "project_id": project_id,
        "contract": {
            "model": MODEL,
            "resolution_bucket": RESOLUTION,
            "requested_aspect_ratio": ASPECT_RATIO,
            "duration_seconds": DURATION_SECONDS,
            "audio": True,
            "prompt": PROMPT,
            "source_frame": str(source),
        },
        "aspect_ratio_method": normalization,
        "timing": {
            "upload_seconds": upload_seconds,
            "submit_seconds": submit_seconds,
            **timing,
            "download_seconds": download_seconds,
        },
        "provider_final": final_public,
        "video": video,
        "output": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "submission": submitted["payload"],
    }
    (run_root / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Run {run_number}: rendering={timing['rendering_interval_seconds']:.3f}s "
        f"queue={timing['submit_to_first_rendering_seconds']:.3f}s "
        f"download={download_seconds:.3f}s output={video['width']}x{video['height']}",
        flush=True,
    )
    return result


def _timing_summary(results: list[dict[str, Any]], field: str) -> dict[str, float]:
    values = [float(result["timing"][field]) for result in results]
    return {
        "median": float(statistics.median(values)),
        "mean": float(statistics.fmean(values)),
        "min": min(values),
        "max": max(values),
    }


def main(
    *,
    runs: int = 1,
    result_path: Path = RESULTS_DEFAULT,
) -> None:
    if runs < 1:
        raise ValueError(f"runs must be positive, got {runs}")
    source = SOURCE_DEFAULT
    if not source.is_file():
        raise FileNotFoundError(source)
    api_key = _load_api_key()
    batch_root = (
        Path(__file__).with_name("results")
        / f"magichour_pika_flex_720p_square_5s_batch_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    batch_root.mkdir(parents=True, exist_ok=False)
    input_path = batch_root / "input_square.png"
    print(f"Batch directory: {batch_root}", flush=True)
    print(f"Provider: Magic Hour / {MODEL} / {RESOLUTION} / {ASPECT_RATIO} / {DURATION_SECONDS:.0f}s", flush=True)
    normalization = _normalize_square(source, input_path)
    results = []
    for run_number in range(1, runs + 1):
        run_root = batch_root / f"run_{run_number:02d}"
        run_root.mkdir()
        results.append(_run_once(api_key, source, input_path, run_root, normalization, run_number))

    aggregate = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "magic_hour",
        "api_endpoint": "/v1/image-to-video",
        "runs_requested": runs,
        "contract": results[0]["contract"],
        "aspect_ratio_method": normalization,
        "timing_definition": {
            "inference_field": "timing.rendering_interval_seconds",
            "definition": "first observed rendering status to first observed complete status",
            "queue_excluded": True,
            "download_excluded": True,
            "poll_interval_seconds": POLL_SECONDS,
            "polling_uncertainty_seconds": POLL_SECONDS,
        },
        "summary": {
            "rendering_interval_seconds": _timing_summary(results, "rendering_interval_seconds"),
            "submit_to_first_rendering_seconds": _timing_summary(results, "submit_to_first_rendering_seconds"),
            "submit_to_complete_seconds": _timing_summary(results, "submit_to_complete_seconds"),
        },
        "runs": results,
        "batch_directory": str(batch_root),
    }
    result_path = result_path.expanduser().resolve()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(aggregate["summary"], indent=2, ensure_ascii=False), flush=True)
    print(f"Saved aggregate result to {result_path}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--result-path", type=Path, default=RESULTS_DEFAULT)
    arguments = parser.parse_args()
    main(runs=arguments.runs, result_path=arguments.result_path)
