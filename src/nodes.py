import asyncio
import json
import re
from io import BytesIO

import httpx
from comfy_api.latest import ComfyAPI, InputImpl, io
from litellm import BadRequestError, aimage_edit, aimage_generation, avideo_content, avideo_generation, avideo_status
from litellm.interactions import acreate as acreate_interaction

from . import gemini_omni
from .models.azure import AzureModel
from .models.base import Model
from .models.gemini import GeminiModel
from .models.openai import OpenAIModel
from .models.runwayml import RunwayMLModel

api = ComfyAPI()

_TERMINAL_STATUSES = ("completed", "failed")

_SAFETY_KEYWORDS = ("safety", "blocked", "policy", "harmful", "flagged", "violat")


def _extract_provider_error(exc_or_text) -> str:
    """Pull the human-readable message out of a provider error payload.

    Providers often bury the actual explanation inside a JSON blob nested in
    the exception text (or, for Gemini specifically, split across separate
    "message" and "code" fields where "code" is actually a second sentence of
    prose). Falls back to the raw string if there's nothing to parse out.
    """
    text = str(exc_or_text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            payload = json.loads(match.group(0))
        except (ValueError, TypeError):
            payload = None
        if isinstance(payload, dict):
            err = payload.get("error", payload)
            if isinstance(err, dict):
                parts = [p for p in (err.get("message"), err.get("code")) if isinstance(p, str)]
                if parts:
                    return " ".join(parts)
    return text


def _friendly_error_message(detail: str, provider_name: str, kind: str) -> str:
    """Rewrite a raw provider error into something a non-engineer can act on."""
    label = provider_name.title() if provider_name else "The provider"
    if any(keyword in detail.lower() for keyword in _SAFETY_KEYWORDS):
        return (
            f"{label} refused to generate this {kind} because it tripped their content "
            f"safety filter — this is {label}'s policy, not a ComfyUI or workflow error. "
            f"Their explanation: \"{detail}\" "
            "Rephrase the prompt to tone down graphic, sexual, violent, or crude wording "
            "(this can trigger even for comedic scenes, especially ones involving children, "
            "injury, or profanity) and run it again."
        )
    return f"{label} rejected the {kind} request: {detail}"


def _raise_friendly_api_error(exc: Exception, provider_name: str, kind: str) -> None:
    raise RuntimeError(_friendly_error_message(_extract_provider_error(exc), provider_name, kind)) from exc

_PROVIDERS = [GeminiModel, OpenAIModel, AzureModel, RunwayMLModel]
_PROVIDERS_BY_NAME = {p.PROVIDER: p for p in _PROVIDERS}

# Image-to-video is Gemini-only for now; other providers can be added here
# once they implement image_to_video_settings_inputs()/image_to_video_kwargs().
_IMAGE_TO_VIDEO_PROVIDERS = [GeminiModel]
_IMAGE_TO_VIDEO_PROVIDERS_BY_NAME = {p.PROVIDER: p for p in _IMAGE_TO_VIDEO_PROVIDERS}

# Image generation (separate node, below): Gemini only for now (Imagen +
# Nano Banana). Other providers can be added once they implement
# list_image_models()/image_settings_inputs()/image_kwargs().
_IMAGE_PROVIDERS = [GeminiModel]
_IMAGE_PROVIDERS_BY_NAME = {p.PROVIDER: p for p in _IMAGE_PROVIDERS}


class APIVideoGenerate(io.ComfyNode):
    """Text-to-video and image-to-video generation via litellm, using the caller's own provider API key (BYOK)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="APIVideoGenerate",
            display_name="API Video Generate (BYOK)",
            category="external_api/video",
            description=(
                "Generates a video from a text prompt (or a text prompt plus a "
                "reference image) via litellm, using your own provider API key. "
                "Pick a source, provider, and model to reveal their parameters."
            ),
            inputs=[
                io.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip="Text description of the video to generate.",
                ),
                io.DynamicCombo.Input(
                    "source",
                    options=[
                        io.DynamicCombo.Option(
                            "text",
                            [
                                io.DynamicCombo.Input(
                                    "provider",
                                    options=[
                                        p.model_combo_option(mode="text") for p in _PROVIDERS
                                    ],
                                    tooltip="Video generation provider.",
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option(
                            "image",
                            [
                                io.DynamicCombo.Input(
                                    "provider",
                                    options=[
                                        p.model_combo_option(mode="image")
                                        for p in _IMAGE_TO_VIDEO_PROVIDERS
                                    ],
                                    tooltip="Image-to-video provider.",
                                ),
                            ],
                        ),
                    ],
                    tooltip="Generation source: a text prompt alone, or a text prompt plus a reference image.",
                ),
                io.String.Input(
                    "api_key",
                    default="",
                    optional=True,
                    tooltip=(
                        "Overrides the provider's standard env var (e.g. GEMINI_API_KEY, "
                        "OPENAI_API_KEY) when set. Warning: unlike an env var, this value "
                        "is saved into the workflow JSON and into output file metadata. "
                        "Prefer leaving this blank and setting the env var on the ComfyUI "
                        "server instead."
                    ),
                ),
                io.Float.Input(
                    "poll_interval",
                    default=10.0,
                    min=1.0,
                    optional=True,
                    tooltip="Seconds between status checks while the video is generating.",
                ),
                io.Float.Input(
                    "timeout",
                    default=600.0,
                    min=10.0,
                    optional=True,
                    tooltip="Maximum seconds to wait for generation before giving up.",
                ),
            ],
            outputs=[
                io.Video.Output(),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    async def execute(cls, prompt, source, api_key="", poll_interval=10.0, timeout=600.0):
        node_id = cls.hidden.unique_id
        auth_kwargs = {"api_key": api_key} if api_key else {}

        source_mode = source["source"]
        provider_dict = source["provider"]
        provider_name = provider_dict["provider"]
        model_dict = provider_dict["model"]
        model_id = model_dict["model"]
        settings = {k: v for k, v in model_dict.items() if k != "model"}
        settings["prompt"] = prompt

        if source_mode == "text":
            provider_cls = _PROVIDERS_BY_NAME[provider_name]
            extra_kwargs = provider_cls.video_kwargs(model_id, settings)
        else:
            provider_cls = _IMAGE_TO_VIDEO_PROVIDERS_BY_NAME[provider_name]
            extra_kwargs = provider_cls.image_to_video_kwargs(model_id, settings)
        model = f"{provider_name}/{model_id}"

        if provider_cls.uses_interactions_api(model_id):
            # The Interactions API is a single request/response call with no
            # status-polling endpoint, so there's no real progress fraction to
            # report. Tick the bar up by elapsed/timeout while we wait on it,
            # the same heuristic the polling path below uses between polls,
            # instead of sitting at 0% and then jumping straight to done.
            interaction_input = extra_kwargs.pop("input", prompt)
            request = asyncio.ensure_future(
                acreate_interaction(
                    model=model, input=interaction_input, timeout=timeout, **auth_kwargs, **extra_kwargs
                )
            )
            elapsed = 0.0
            await api.execution.set_progress(0.0, timeout, node_id=node_id)
            while not request.done():
                await asyncio.wait([request], timeout=poll_interval)
                elapsed = min(elapsed + poll_interval, timeout)
                await api.execution.set_progress(elapsed, timeout, node_id=node_id)
            try:
                response = await request
            except BadRequestError as exc:
                _raise_friendly_api_error(exc, provider_name, "video")
            await api.execution.set_progress(timeout, timeout, node_id=node_id)
            video_bytes = provider_cls.extract_video_bytes(response)
            return io.NodeOutput(InputImpl.VideoFromFile(BytesIO(video_bytes)))

        try:
            op = await avideo_generation(
                model=model, prompt=prompt, timeout=timeout, **auth_kwargs, **extra_kwargs
            )
        except BadRequestError as exc:
            _raise_friendly_api_error(exc, provider_name, "video")

        elapsed = 0.0
        await api.execution.set_progress(0.0, timeout, node_id=node_id)
        while op.status not in _TERMINAL_STATUSES:
            if elapsed >= timeout:
                raise TimeoutError(f"Video generation timed out after {timeout}s")
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval
            await api.execution.set_progress(min(elapsed, timeout), timeout, node_id=node_id)
            try:
                op = await avideo_status(video_id=op.id, timeout=timeout, **auth_kwargs)
            except BadRequestError as exc:
                _raise_friendly_api_error(exc, provider_name, "video")

        if op.status == "failed":
            raise RuntimeError(_friendly_error_message(_extract_provider_error(op.error), provider_name, "video"))

        video_bytes = await avideo_content(video_id=op.id, **auth_kwargs)
        await api.execution.set_progress(timeout, timeout, node_id=node_id)

        return io.NodeOutput(InputImpl.VideoFromFile(BytesIO(video_bytes)))


class APIImageGenerate(io.ComfyNode):
    """Text-to-image and image-to-image generation via litellm, using the caller's own provider API key (BYOK)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="APIImageGenerate",
            display_name="API Image Generate (BYOK)",
            category="external_api/image",
            description=(
                "Generates an image from a text prompt (or a text prompt plus one or more "
                "reference images) via litellm, using your own provider API key. "
                "Pick a source, provider, and model to reveal their parameters."
            ),
            inputs=[
                io.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip="Text description of the image to generate.",
                ),
                io.DynamicCombo.Input(
                    "source",
                    options=[
                        io.DynamicCombo.Option(
                            "text",
                            [
                                io.DynamicCombo.Input(
                                    "provider",
                                    options=[
                                        p.image_model_combo_option(mode="text") for p in _IMAGE_PROVIDERS
                                    ],
                                    tooltip="Image generation provider.",
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option(
                            "image",
                            [
                                io.DynamicCombo.Input(
                                    "provider",
                                    options=[
                                        p.image_model_combo_option(mode="image") for p in _IMAGE_PROVIDERS
                                    ],
                                    tooltip="Image-to-image provider.",
                                ),
                            ],
                        ),
                    ],
                    tooltip="Generation source: a text prompt alone, or a text prompt plus reference image(s).",
                ),
                io.String.Input(
                    "api_key",
                    default="",
                    optional=True,
                    tooltip=(
                        "Overrides the provider's standard env var (e.g. GEMINI_API_KEY) when set. "
                        "Warning: unlike an env var, this value is saved into the workflow JSON and "
                        "into output file metadata. Prefer leaving this blank and setting the env "
                        "var on the ComfyUI server instead."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    async def execute(cls, prompt, source, api_key=""):
        auth_kwargs = {"api_key": api_key} if api_key else {}

        source_mode = source["source"]
        provider_dict = source["provider"]
        provider_name = provider_dict["provider"]
        model_dict = provider_dict["model"]
        model_id = model_dict["model"]
        settings = {k: v for k, v in model_dict.items() if k != "model"}
        settings["prompt"] = prompt

        provider_cls = _IMAGE_PROVIDERS_BY_NAME[provider_name]
        model = f"{provider_name}/{model_id}"

        try:
            if source_mode == "text":
                extra_kwargs = provider_cls.image_kwargs(model_id, settings)
                response = await aimage_generation(model=model, prompt=prompt, **auth_kwargs, **extra_kwargs)
            else:
                extra_kwargs = provider_cls.image_to_image_kwargs(model_id, settings)
                image = extra_kwargs.pop("image")
                response = await aimage_edit(
                    model=model, prompt=prompt, image=image, **auth_kwargs, **extra_kwargs
                )
        except BadRequestError as exc:
            _raise_friendly_api_error(exc, provider_name, "image")

        image_bytes_list = Model.image_bytes_list_from_response(response)
        tensor = Model.image_bytes_list_to_tensor(image_bytes_list)
        return io.NodeOutput(tensor)


class GeminiOmniVideo(io.ComfyNode):
    """Gemini Omni Flash text/image/reference-to-video, video edit and extend,
    called directly on the Gemini API's REST Interactions endpoint with the
    caller's own key (BYOK). Outputs the interaction id so a second node can
    edit or extend this result via previous_interaction_id."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GeminiOmniVideoBYOK",
            display_name="Gemini Omni Video (BYOK)",
            category="external_api/video",
            description=(
                "Generates, edits, or extends a video with Google's Gemini Omni Flash, using your own "
                "Gemini API key (GEMINI_API_KEY). Chain a second node through interaction_id -> "
                "previous_interaction_id to edit or extend the result conversationally."
            ),
            inputs=[
                io.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip=(
                        "The video to generate, or the change to make. For edits, short prompts work best "
                        "(e.g. 'Make the phone invisible. Keep everything else the same'); for extensions, "
                        "say so ('Extend this video: ...')."
                    ),
                ),
                io.Combo.Input(
                    "model",
                    options=gemini_omni.OMNI_MODELS,
                    default=gemini_omni.OMNI_MODELS[0],
                    tooltip=(
                        "gemini-omni-1.2-flash is the current model (3-15s). Google routes "
                        "gemini-omni-1.1-flash to 1.2 and has shut gemini-omni-flash-preview down; "
                        "both are limited to 3-10s here."
                    ),
                ),
                io.Combo.Input(
                    "task",
                    options=gemini_omni.OMNI_TASKS,
                    default="auto",
                    tooltip=(
                        "'auto' lets the model infer the mode from the prompt and media (Google's "
                        "recommendation). The explicit tasks are a fallback with stricter rules: "
                        "text_to_video takes no media; image_to_video takes 1 image (start frame) or 2 "
                        "(start and end frame); reference_to_video uses the media as subject references; "
                        "edit and extend take exactly one video in video_1. Must be 'auto' when "
                        "previous_interaction_id is set."
                    ),
                ),
                io.Combo.Input(
                    "resolution",
                    options=gemini_omni.OMNI_RESOLUTIONS,
                    default="720p",
                    tooltip="Output resolution. 1080p and 4k are upscaled and take longer.",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=gemini_omni.OMNI_ASPECT_RATIOS,
                    default="16:9",
                    tooltip="Output aspect ratio. Not sent for edit/extend, which keep the input video's.",
                ),
                io.Combo.Input(
                    "duration",
                    options=gemini_omni.OMNI_DURATIONS,
                    default=gemini_omni.OMNI_DURATION_MODEL_DEFAULT,
                    tooltip=(
                        "Video length (for extend: the length added). model_default lets the model "
                        "pick (10s). 3-15s on 1.2, 3-10s on older models; first-and-last-frame videos "
                        "and extensions are limited to 10s."
                    ),
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip="Not sent to Google (Omni has no seed); change it to re-run with the same inputs.",
                ),
                io.Image.Input(
                    "images",
                    optional=True,
                    tooltip=(
                        f"Up to {gemini_omni.OMNI_MAX_IMAGES} images, as one IMAGE batch (e.g. via a Batch "
                        "Images node), sent in order. For image_to_video the first is the starting "
                        "frame and an optional second the ending frame."
                    ),
                ),
                io.Video.Input(
                    "video_1",
                    optional=True,
                    tooltip=(
                        "The video to edit (up to 15s) or extend, or a reference video (up to 3s). "
                        "Uploaded through the Gemini Files API."
                    ),
                ),
                io.Video.Input("video_2", optional=True, tooltip="Additional reference video (up to 3s)."),
                io.Video.Input("video_3", optional=True, tooltip="Additional reference video (up to 3s)."),
                io.String.Input(
                    "previous_interaction_id",
                    default="",
                    optional=True,
                    tooltip=(
                        "Connect the interaction_id output of an earlier Gemini Omni Video node to edit or "
                        "extend that result without re-uploading it. Leave empty for a new video."
                    ),
                ),
                io.String.Input(
                    "api_key",
                    default="",
                    optional=True,
                    tooltip=(
                        "Overrides GEMINI_API_KEY (or GOOGLE_API_KEY) when set. Warning: unlike an env var, "
                        "this value is saved into the workflow JSON and into output file metadata. Prefer "
                        "leaving this blank and setting the env var on the ComfyUI server instead."
                    ),
                ),
                io.Float.Input(
                    "poll_interval",
                    default=10.0,
                    min=1.0,
                    optional=True,
                    tooltip="Seconds between status checks while the video is generating.",
                ),
                io.Float.Input(
                    "timeout",
                    default=900.0,
                    min=30.0,
                    optional=True,
                    tooltip="Maximum seconds to wait for generation before giving up (and cancelling it).",
                ),
            ],
            outputs=[
                io.Video.Output(),
                io.String.Output(
                    "interaction_id",
                    display_name="interaction_id",
                    tooltip="Feed into another node's previous_interaction_id to edit or extend this video.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    async def execute(
        cls,
        prompt,
        model,
        task,
        resolution,
        aspect_ratio,
        duration,
        seed=0,
        images=None,
        video_1=None,
        video_2=None,
        video_3=None,
        previous_interaction_id="",
        api_key="",
        poll_interval=10.0,
        timeout=900.0,
    ):
        node_id = cls.hidden.unique_id
        previous_interaction_id = (previous_interaction_id or "").strip()
        videos = [video for video in (video_1, video_2, video_3) if video is not None]
        duration_seconds = gemini_omni.duration_seconds_from_choice(duration)

        gemini_omni.validate_omni_inputs(
            prompt=prompt,
            model_id=model,
            task=task,
            duration_seconds=duration_seconds,
            image_count=gemini_omni.image_count(images),
            video_durations=[video.get_duration() for video in videos],
            previous_interaction_id=previous_interaction_id,
        )
        key = gemini_omni.resolve_api_key(api_key)
        image_parts = gemini_omni.image_parts_from_tensor(images)

        async def report_progress(elapsed):
            await api.execution.set_progress(elapsed, timeout, node_id=node_id)

        try:
            async with gemini_omni.new_http_client() as http:
                client = gemini_omni.GeminiOmniClient(http, key)
                video_parts = [
                    await client.upload_video(
                        gemini_omni.video_to_mp4_bytes(video), f"comfyui-omni-input-{index}.mp4", timeout
                    )
                    for index, video in enumerate(videos, start=1)
                ]
                body = gemini_omni.build_interaction_body(
                    model_id=model,
                    prompt=prompt,
                    task=task,
                    resolution=resolution,
                    aspect_ratio=aspect_ratio,
                    duration_seconds=duration_seconds,
                    image_parts=image_parts,
                    video_parts=video_parts,
                    previous_interaction_id=previous_interaction_id,
                )
                video_bytes, interaction_id = await gemini_omni.generate_omni_video(
                    client, body, poll_interval=poll_interval, timeout=timeout, on_progress=report_progress
                )
        except gemini_omni.GeminiOmniAPIError as exc:
            raise RuntimeError(_friendly_error_message(exc.detail, "gemini", "video")) from exc
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"Timed out waiting on the Gemini API ({type(exc).__name__}).") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Could not reach the Gemini API: {exc}") from exc

        return io.NodeOutput(InputImpl.VideoFromFile(BytesIO(video_bytes)), interaction_id)


NODES = [APIVideoGenerate, APIImageGenerate, GeminiOmniVideo]
