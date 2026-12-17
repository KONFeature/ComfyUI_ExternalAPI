"""Gemini Omni Flash video generation over the Gemini API's REST Interactions
endpoint (generativelanguage.googleapis.com/v1beta/interactions), called
directly with httpx rather than through litellm.

Request/response shapes and limits follow Google's Omni docs
(https://aistudio.google.com/docs/omni), the Interactions API reference, and
the Files API docs. Where ComfyUI's own built-in GeminiVideoOmniV2 node
(comfy_api_nodes/nodes_gemini.py, v0.49.2) enforces different limits, Google's
docs win; the differences are called out next to each constant below.
"""

import asyncio
import base64
import logging
import os
import re
from io import BytesIO
from urllib.parse import urlparse

import httpx

from comfy_api.latest import Types

from .models.base import Model

logger = logging.getLogger(__name__)

GEMINI_API_HOST = "generativelanguage.googleapis.com"
GEMINI_API_BASE_URL = f"https://{GEMINI_API_HOST}"
INTERACTIONS_URL = f"{GEMINI_API_BASE_URL}/v1beta/interactions"
FILES_UPLOAD_URL = f"{GEMINI_API_BASE_URL}/upload/v1beta/files"

OMNI_MODELS = ["gemini-omni-1.2-flash", "gemini-omni-1.1-flash", "gemini-omni-flash-preview"]
OMNI_TASKS = ["auto", "text_to_video", "image_to_video", "reference_to_video", "edit", "extend"]
OMNI_RESOLUTIONS = ["360p", "720p", "1080p", "4k"]
OMNI_ASPECT_RATIOS = ["16:9", "9:16"]

OMNI_MIN_SECONDS = 3
# What the model generates when response_format.duration is omitted.
OMNI_DEFAULT_SECONDS = 10
OMNI_DURATION_MODEL_DEFAULT = "model_default"
OMNI_DURATIONS = [OMNI_DURATION_MODEL_DEFAULT] + [f"{seconds}s" for seconds in range(OMNI_MIN_SECONDS, 16)]

# Google recommends URI delivery for outputs over 4MB (">720p").
OMNI_URI_DELIVERY_RESOLUTIONS = ("1080p", "4k")
# Google: up to 6 reference images (the built-in Comfy node allows 14).
OMNI_MAX_IMAGES = 6
OMNI_MAX_VIDEOS = 3
OMNI_FIRST_LAST_FRAME_MAX_SECONDS = 10
OMNI_EXTEND_MAX_SECONDS = 10
OMNI_EXTENDED_TOTAL_MAX_SECONDS = 30
# Google: edit input videos up to 15s (the built-in node also allows 25s
# inputs for extend; Google instead caps the extended total at 30s).
OMNI_EDIT_INPUT_MAX_SECONDS = 15
# Google: reference videos up to 3s each; up to 3 of them for 3-10s outputs,
# only 1 for 11-15s outputs (the built-in node doesn't enforce either).
OMNI_REFERENCE_VIDEO_MAX_SECONDS = 3
OMNI_REFERENCE_VIDEOS_MAX_LONG_OUTPUT = 1
# Encoded clips rarely land on an exact whole second.
_DURATION_TOLERANCE_SECONDS = 0.1

FILE_STATE_POLL_SECONDS = 5.0
_HTTP_TIMEOUT = httpx.Timeout(300.0, connect=30.0)


class GeminiOmniAPIError(RuntimeError):
    """The Gemini API rejected a request or the interaction failed; `detail`
    is Google's own explanation, for _friendly_error_message() to wrap."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


def omni_max_seconds(model_id: str) -> int:
    """Omni 1.2 generates 3-15s; older Omni models 3-10s."""
    return 15 if "1.2" in model_id else 10


def resolve_api_key(api_key: str = "") -> str:
    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError(
            "No Gemini API key found. Set GEMINI_API_KEY (or GOOGLE_API_KEY) on the ComfyUI "
            "server, or fill in the node's api_key input."
        )
    return key


def duration_seconds_from_choice(duration: str) -> int | None:
    """'model_default' -> None (omit duration, the model picks 10s); '8s' -> 8."""
    if not duration or duration == OMNI_DURATION_MODEL_DEFAULT:
        return None
    return int(duration.rstrip("s"))


def validate_omni_inputs(
    *,
    prompt: str,
    model_id: str,
    task: str,
    duration_seconds: int | None,
    image_count: int,
    video_durations: list[float],
    previous_interaction_id: str,
) -> None:
    """Reject the input combinations Google documents as invalid, before any
    request is made (and before anything is uploaded or billed)."""
    if not (prompt or "").strip():
        raise ValueError("The prompt is empty. Describe the video to generate, or the change to make.")

    max_seconds = omni_max_seconds(model_id)
    if duration_seconds is not None and not OMNI_MIN_SECONDS <= duration_seconds <= max_seconds:
        raise ValueError(
            f"{model_id} generates {OMNI_MIN_SECONDS}-{max_seconds}s videos; got {duration_seconds}s."
        )
    output_seconds = duration_seconds or OMNI_DEFAULT_SECONDS
    video_count = len(video_durations)

    if image_count > OMNI_MAX_IMAGES:
        raise ValueError(f"Gemini Omni accepts at most {OMNI_MAX_IMAGES} images; got {image_count}.")
    if video_count > OMNI_MAX_VIDEOS:
        raise ValueError(f"Gemini Omni accepts at most {OMNI_MAX_VIDEOS} videos; got {video_count}.")

    if previous_interaction_id and task != "auto":
        raise ValueError(
            "Set task to 'auto' when continuing from a previous_interaction_id: Google's explicit task "
            "mode blocks multi-turn edits. Describe the change in the prompt instead (e.g. 'Extend this "
            "video', 'Make the sky stormy. Keep everything else the same')."
        )

    if task == "text_to_video" and (image_count or video_count):
        raise ValueError("The 'text_to_video' task generates from the prompt alone; disconnect the images/videos.")

    if task == "image_to_video":
        if video_count:
            raise ValueError("The 'image_to_video' task takes images only; disconnect the video(s) or use 'reference_to_video'.")
        if not 1 <= image_count <= 2:
            raise ValueError(
                "The 'image_to_video' task takes 1 image (the starting frame) or 2 images (starting and "
                f"ending frame); got {image_count}."
            )
        if image_count == 2 and output_seconds > OMNI_FIRST_LAST_FRAME_MAX_SECONDS:
            raise ValueError(
                f"First-and-last-frame videos can be at most {OMNI_FIRST_LAST_FRAME_MAX_SECONDS}s; "
                f"got {output_seconds}s."
            )

    if task in ("edit", "extend") and video_count != 1:
        raise ValueError(f"The '{task}' task needs exactly one input video (connect it to video_1); got {video_count}.")

    if task == "edit" and video_durations[0] > OMNI_EDIT_INPUT_MAX_SECONDS + _DURATION_TOLERANCE_SECONDS:
        raise ValueError(
            f"Videos to edit can be at most {OMNI_EDIT_INPUT_MAX_SECONDS}s long; "
            f"the input is {video_durations[0]:.1f}s."
        )

    if task == "extend":
        if output_seconds > OMNI_EXTEND_MAX_SECONDS:
            raise ValueError(
                f"An extension adds at most {OMNI_EXTEND_MAX_SECONDS}s per turn; got {output_seconds}s."
            )
        total_seconds = video_durations[0] + output_seconds
        if total_seconds > OMNI_EXTENDED_TOTAL_MAX_SECONDS + _DURATION_TOLERANCE_SECONDS:
            raise ValueError(
                f"An extended video can be at most {OMNI_EXTENDED_TOTAL_MAX_SECONDS}s in total; the "
                f"{video_durations[0]:.1f}s input plus a {output_seconds}s extension would be {total_seconds:.1f}s. "
                "Pick a shorter duration or trim the input."
            )

    if task == "reference_to_video" and not (image_count or video_count):
        raise ValueError("The 'reference_to_video' task needs at least one reference image or video.")

    # Several videos can only be references (edit/extend take exactly one).
    if task == "reference_to_video" or (task == "auto" and video_count > 1):
        max_reference_videos = OMNI_MAX_VIDEOS if output_seconds <= 10 else OMNI_REFERENCE_VIDEOS_MAX_LONG_OUTPUT
        if video_count > max_reference_videos:
            raise ValueError(
                f"A {output_seconds}s video accepts at most {max_reference_videos} reference video(s) "
                f"({OMNI_MAX_VIDEOS} for 3-10s outputs, {OMNI_REFERENCE_VIDEOS_MAX_LONG_OUTPUT} for 11-15s)."
            )
        for seconds in video_durations:
            if seconds > OMNI_REFERENCE_VIDEO_MAX_SECONDS + _DURATION_TOLERANCE_SECONDS:
                raise ValueError(
                    f"Reference videos can be at most {OMNI_REFERENCE_VIDEO_MAX_SECONDS}s long; "
                    f"one input is {seconds:.1f}s."
                )


def build_interaction_body(
    *,
    model_id: str,
    prompt: str,
    task: str,
    resolution: str,
    aspect_ratio: str,
    duration_seconds: int | None,
    image_parts: list[dict],
    video_parts: list[dict],
    previous_interaction_id: str,
) -> dict:
    """The POST /v1beta/interactions body, minus `background` (added by the caller).
    Media goes before the prompt text, videos first, matching Google's examples."""
    response_format = {"type": "video", "resolution": resolution}
    # edit/extend keep the input video's aspect ratio.
    if task not in ("edit", "extend"):
        response_format["aspect_ratio"] = aspect_ratio
    if duration_seconds is not None:
        response_format["duration"] = f"{duration_seconds}s"
    if resolution in OMNI_URI_DELIVERY_RESOLUTIONS:
        response_format["delivery"] = "uri"

    body = {
        "model": model_id,
        "input": [*video_parts, *image_parts, {"type": "text", "text": prompt}],
        "response_format": response_format,
        # Needed for background mode, URI delivery, and for a later
        # previous_interaction_id to reference this result.
        "store": True,
    }
    if task != "auto":
        body["generation_config"] = {"video_config": {"task": task}}
    if previous_interaction_id:
        body["previous_interaction_id"] = previous_interaction_id
    return body


def image_count(images) -> int:
    if images is None:
        return 0
    shape = getattr(images, "shape", None)
    if shape is None:
        return 1
    return shape[0] if len(shape) == 4 else 1


def image_parts_from_tensor(images) -> list[dict]:
    """Each frame of an IMAGE batch becomes one inline PNG content item, in order."""
    if images is None:
        return []
    return [
        {"type": "image", "data": base64.b64encode(buffer.getvalue()).decode(), "mime_type": "image/png"}
        for buffer in Model.image_tensor_to_bytesio_list(images)
    ]


def video_to_mp4_bytes(video) -> bytes:
    buffer = BytesIO()
    video.save_to(buffer, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    return buffer.getvalue()


def _error_detail(response: httpx.Response) -> str:
    """Google's {"error": {"code", "message", "status"}} body as one readable line."""
    try:
        error = response.json().get("error")
    except ValueError:
        error = None
    if isinstance(error, dict) and error.get("message"):
        code = error.get("status") or error.get("code")
        suffix = f"HTTP {response.status_code}" + (f", {code}" if code and code != response.status_code else "")
        return f"{error['message']} ({suffix})"
    text = response.text.strip()
    return f"HTTP {response.status_code}" + (f": {text[:500]}" if text else "")


def gemini_file_name(uri: str) -> str | None:
    """'files/<id>' for a Gemini Files API reference (relative 'files/abc' or a
    full https://generativelanguage.googleapis.com/.../files/abc:download?alt=media
    URL); None for any other URL."""
    parsed = urlparse(uri)
    if parsed.netloc and parsed.netloc != GEMINI_API_HOST:
        return None
    match = re.search(r"(?:^|/)files/([A-Za-z0-9_-]+)", parsed.path)
    return f"files/{match.group(1)}" if match else None


def interaction_text(interaction: dict) -> str:
    texts = []
    for step in interaction.get("steps") or []:
        if step.get("type") != "model_output":
            continue
        for item in step.get("content") or []:
            if item.get("type") == "text" and item.get("text"):
                texts.append(item["text"])
    return "\n".join(texts)


def interaction_video(interaction: dict) -> dict | None:
    """The first video content item in the model_output steps (REST shape),
    else the SDK-style top-level output_video some Google samples read."""
    for step in interaction.get("steps") or []:
        if step.get("type") != "model_output":
            continue
        for item in step.get("content") or []:
            if item.get("type") == "video" and (item.get("data") or item.get("uri")):
                return item
    output_video = interaction.get("output_video")
    if isinstance(output_video, dict) and (output_video.get("data") or output_video.get("uri")):
        return output_video
    return None


def interaction_error_detail(interaction: dict) -> str:
    messages = []
    for error in interaction.get("errors") or []:
        if isinstance(error, dict):
            parts = [p for p in (error.get("message"), error.get("code")) if isinstance(p, str) and p]
            if parts:
                messages.append(" ".join(parts))
    text = interaction_text(interaction).strip()
    if text:
        messages.append(f"Model response: {text}")
    return "; ".join(messages) or f"The interaction ended with status '{interaction.get('status')}'."


def new_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=_HTTP_TIMEOUT, follow_redirects=True)


class GeminiOmniClient:
    """Thin async wrapper over the Interactions and Files REST endpoints."""

    def __init__(self, http: httpx.AsyncClient, api_key: str):
        self._http = http
        self._auth = {"x-goog-api-key": api_key}

    async def _request(self, method: str, url: str, **kwargs) -> httpx.Response:
        headers = {**self._auth, **kwargs.pop("headers", {})}
        response = await self._http.request(method, url, headers=headers, **kwargs)
        if response.status_code >= 400:
            raise GeminiOmniAPIError(_error_detail(response))
        return response

    async def create_interaction(self, body: dict, timeout: float | None = None) -> dict:
        kwargs = {"timeout": httpx.Timeout(timeout, connect=30.0)} if timeout else {}
        return (await self._request("POST", INTERACTIONS_URL, json=body, **kwargs)).json()

    async def get_interaction(self, interaction_id: str) -> dict:
        return (await self._request("GET", f"{INTERACTIONS_URL}/{interaction_id}")).json()

    async def cancel_interaction(self, interaction_id: str) -> None:
        await self._request("POST", f"{INTERACTIONS_URL}/{interaction_id}/cancel")

    async def upload_video(self, video_bytes: bytes, display_name: str, timeout: float) -> dict:
        """Files API resumable upload, then wait for ACTIVE. Returns the
        Interactions content item referencing the uploaded file."""
        mime_type = "video/mp4"
        start = await self._request(
            "POST",
            FILES_UPLOAD_URL,
            headers={
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(len(video_bytes)),
                "X-Goog-Upload-Header-Content-Type": mime_type,
            },
            json={"file": {"display_name": display_name}},
        )
        upload_url = start.headers.get("x-goog-upload-url")
        if not upload_url:
            raise GeminiOmniAPIError("The Files API did not return an upload URL for the input video.")
        finished = await self._request(
            "POST",
            upload_url,
            headers={"X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"},
            content=video_bytes,
        )
        file = finished.json().get("file") or {}
        if not file.get("name"):
            raise GeminiOmniAPIError("The Files API upload finished without returning a file name.")
        if file.get("state") != "ACTIVE" or not file.get("uri"):
            file = await self.wait_for_file_active(file["name"], timeout)
        return {"type": "video", "uri": file["uri"], "mime_type": file.get("mimeType") or mime_type}

    async def wait_for_file_active(self, file_name: str, timeout: float) -> dict:
        elapsed = 0.0
        while True:
            file = (await self._request("GET", f"{GEMINI_API_BASE_URL}/v1beta/{file_name}")).json()
            state = file.get("state")
            if state == "ACTIVE":
                return file
            if state == "FAILED":
                error = file.get("error") or {}
                raise GeminiOmniAPIError(
                    f"Gemini file {file_name} failed processing"
                    + (f": {error.get('message')}" if error.get("message") else ".")
                )
            if elapsed >= timeout:
                raise TimeoutError(f"Gemini file {file_name} was still {state} after {timeout:.0f}s.")
            await asyncio.sleep(FILE_STATE_POLL_SECONDS)
            elapsed += FILE_STATE_POLL_SECONDS

    async def download_video(self, uri: str, timeout: float) -> bytes:
        file_name = gemini_file_name(uri)
        if file_name is None:
            # Not a Gemini Files API URI (e.g. a signed storage URL): plain GET,
            # without sending the API key to a third-party host.
            response = await self._http.get(uri)
            if response.status_code >= 400:
                raise GeminiOmniAPIError(_error_detail(response))
            return response.content
        await self.wait_for_file_active(file_name, timeout)
        response = await self._request(
            "GET", f"{GEMINI_API_BASE_URL}/v1beta/{file_name}:download", params={"alt": "media"}
        )
        return response.content


async def generate_omni_video(
    client: GeminiOmniClient,
    body: dict,
    *,
    poll_interval: float,
    timeout: float,
    on_progress,
) -> tuple[bytes, str]:
    """Create the interaction in background mode, poll it to completion, and
    return (video bytes, interaction id). `on_progress(elapsed_seconds)` is
    awaited as time passes (the API reports no real progress fraction)."""
    await on_progress(0.0)
    try:
        interaction = await client.create_interaction({**body, "background": True})
    except GeminiOmniAPIError as exc:
        if "background" not in exc.detail.lower():
            raise
        # Google documents background mode for Gemini models in general, not
        # Omni specifically; if it's refused, fall back to one blocking call.
        logger.warning("Gemini Omni refused background mode (%s); retrying as a blocking request.", exc.detail)
        interaction = await _create_blocking(client, body, poll_interval, timeout, on_progress)

    interaction_id = interaction.get("id") or ""
    elapsed = 0.0
    try:
        while interaction.get("status") == "in_progress":
            if elapsed >= timeout:
                raise TimeoutError(f"Gemini Omni video generation timed out after {timeout:.0f}s.")
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval
            await on_progress(min(elapsed, timeout))
            interaction = await client.get_interaction(interaction_id)
    except (Exception, asyncio.CancelledError):
        if interaction_id and interaction.get("status") == "in_progress":
            try:
                await client.cancel_interaction(interaction_id)
            except Exception:
                logger.warning("Could not cancel Gemini interaction %s.", interaction_id)
        raise

    status = interaction.get("status")
    if status not in (None, "completed"):
        raise GeminiOmniAPIError(interaction_error_detail(interaction))

    video = interaction_video(interaction)
    if video is None:
        text = interaction_text(interaction).strip()
        raise GeminiOmniAPIError(
            "Gemini Omni returned no video."
            + (f" Model response: {text}" if text else " Try rephrasing the prompt or changing the inputs.")
        )
    if video.get("data"):
        video_bytes = base64.b64decode(video["data"])
    else:
        video_bytes = await client.download_video(video["uri"], timeout)
    await on_progress(timeout)
    return video_bytes, interaction_id


async def _create_blocking(client, body, poll_interval, timeout, on_progress) -> dict:
    request = asyncio.ensure_future(client.create_interaction({**body, "background": False}, timeout=timeout))
    elapsed = 0.0
    while not request.done():
        await asyncio.wait([request], timeout=poll_interval)
        elapsed = min(elapsed + poll_interval, timeout)
        await on_progress(elapsed)
    return request.result()
