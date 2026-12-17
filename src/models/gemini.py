import base64

from comfy_api.latest import io

from .base import Model
from ..gemini_omni import OMNI_DEFAULT_SECONDS, OMNI_MIN_SECONDS, omni_max_seconds
from ..settings.base import Resolutions, Sizes
from ..settings.video import VideoSettings, reference_image_input

# Veo (text/image-to-video, polled via avideo_generation) and Omni Flash
# (text-to-video only so far, via litellm's request/response Interactions
# API) are both under the single "gemini" provider dropdown entry, and
# dispatched on per model_id below — they share Google's account/API key but
# are otherwise unrelated APIs with different parameters and response shapes.
VEO_STATIC_MODELS = [
    "veo-3.1-fast-generate-preview",
    "veo-3.1-generate-preview",
    "veo-3.1-generate-001",
    "veo-3.1-lite-generate-preview",
    "veo-2.0-generate-001",
]

# The REST method Veo generation calls (litellm's avideo_generation ->
# POST {model}:predictLongRunning). Google's model list reports, per model,
# which methods it actually supports right now — model names alone aren't
# reliable, since Google retires/moves specific ids off this method without
# renaming them (e.g. veo-3.1-fast-generate-001 404s here as of 2026-09 while
# still resolving as a real model name).
VEO_GENERATION_ACTION = "predictLongRunning"

OMNI_STATIC_MODELS = [
    "gemini-omni-1.2-flash",
    "gemini-omni-1.1-flash",
    "gemini-omni-flash-preview",
]

# Imagen: text-to-image only, via litellm's aimage_generation (":predict").
IMAGEN_STATIC_MODELS = [
    "imagen-4.0-generate-001",
    "imagen-4.0-fast-generate-001",
    "imagen-3.0-generate-002",
]

# "Nano Banana" family: Gemini's own multimodal image models. Support both
# text-to-image (aimage_generation, ":generateContent") and image-to-image
# (aimage_edit, also ":generateContent" — Imagen has no edit endpoint at all).
# Google's naming: gemini-2.5-flash-image = Nano Banana, gemini-3-pro-image
# = Nano Banana Pro, gemini-3.1-flash-image = Nano Banana 2. Both Pro and 2
# reached GA in early 2026 and dropped their "-preview" suffix.
NANO_BANANA_STATIC_MODELS = [
    "gemini-2.5-flash-image",
    "gemini-3-pro-image",
    "gemini-3.1-flash-image",
]

IMAGE_SIZE_OPTIONS = ["1024x1024", "1792x1024", "1024x1792"]


def _is_nano_banana(model_id: str) -> bool:
    # Matches litellm's own is_gemini_image_model() dispatch rule exactly —
    # any image model id containing "gemini" (vs. "imagen") goes through the
    # generateContent-based, edit-capable code path.
    return "gemini" in model_id.lower()

VEO_RESOLUTION_MAP = {Resolutions._720: "720p", Resolutions._1080: "1080p", Resolutions._4K: "4k"}
OMNI_RESOLUTION_LABELS = {
    Resolutions._360: "360p",
    Resolutions._720: "720p",
    Resolutions._1080: "1080p",
    Resolutions._4K: "4k",
}

VEO_SIZE = [Sizes._16_9, Sizes._9_16]
VEO_MIN_SECONDS = 4
VEO_MAX_SECONDS = 8


def _omni_video_settings(model_id: str) -> VideoSettings:
    return VideoSettings(
        SIZE=[Sizes._16_9, Sizes._9_16],
        RESOLUTIONS=[Resolutions._360, Resolutions._720, Resolutions._1080, Resolutions._4K],
        MIN_SECONDS=OMNI_MIN_SECONDS,
        MAX_SECONDS=omni_max_seconds(model_id),
    )


def _omni_settings_inputs(model_id: str):
    settings = _omni_video_settings(model_id)
    return [
        settings.size_input(),
        settings.resolution_input(),
        settings.seconds_input(default=OMNI_DEFAULT_SECONDS),
    ]


def _is_omni(model_id: str) -> bool:
    return "omni" in model_id.lower()


def _veo_resolutions(model_id: str) -> list[Resolutions]:
    """Resolution tiers actually supported per Veo model (verified against
    Google's Veo docs — not uniform across versions):
    - Veo 2.0: 720p only.
    - Veo 3.1 Lite: 720p/1080p, no 4k.
    - Veo 3.1 (and 3.1 Fast): 720p/1080p/4k.
    1080p and 4k are additionally locked to 8s-only clips on Google's side;
    that duration/resolution coupling isn't enforced by this dropdown."""
    lower = model_id.lower()
    if "veo-2" in lower:
        return [Resolutions._720]
    if "3.1" in lower and "lite" not in lower:
        return [Resolutions._720, Resolutions._1080, Resolutions._4K]
    return [Resolutions._720, Resolutions._1080]


def _veo_video_settings(model_id: str) -> VideoSettings:
    return VideoSettings(
        SIZE=VEO_SIZE,
        RESOLUTIONS=_veo_resolutions(model_id),
        MIN_SECONDS=VEO_MIN_SECONDS,
        MAX_SECONDS=VEO_MAX_SECONDS,
    )


class GeminiModel(Model):
    """Google Gemini video generation via litellm's 'gemini/<model_id>' provider:
    Veo (text/image-to-video) and Omni Flash (text-to-video only, so far)."""

    PROVIDER = "gemini"

    _models_cache = None

    @classmethod
    def uses_interactions_api(cls, model_id: str | None = None) -> bool:
        return _is_omni(model_id or "")

    @classmethod
    def list_models(cls) -> list[str]:
        if cls._models_cache is not None:
            return cls._models_cache

        try:
            from google import genai

            models = []
            for model in genai.Client().models.list():
                name = getattr(model, "name", "") or ""
                if name.startswith("models/"):
                    name = name[len("models/"):]
                if "veo" in name.lower():
                    # Only offer it if Google's own listing says it still
                    # supports video generation. A model can resolve as a
                    # real name yet 404 on the actual generate call once
                    # Google retires it from this method (unknown/missing
                    # supported_actions is treated as "don't know" rather
                    # than excluded, so a leaner API response can't hide
                    # every model).
                    actions = getattr(model, "supported_actions", None)
                    if actions and VEO_GENERATION_ACTION not in actions:
                        continue
                    models.append(name)
                elif "omni" in name.lower():
                    models.append(name)
            cls._models_cache = models or (list(VEO_STATIC_MODELS) + list(OMNI_STATIC_MODELS))
        except Exception:
            cls._models_cache = list(VEO_STATIC_MODELS) + list(OMNI_STATIC_MODELS)

        return cls._models_cache

    @staticmethod
    def _negative_prompt_input():
        return io.String.Input(
            "negative_prompt",
            default="",
            multiline=True,
            optional=True,
            tooltip="Things to avoid in the generated video.",
        )

    @classmethod
    def video_settings_inputs(cls, model_id: str | None = None):
        if _is_omni(model_id or ""):
            return _omni_settings_inputs(model_id)
        veo_settings = _veo_video_settings(model_id or "")
        return [
            veo_settings.size_input(),
            veo_settings.resolution_input(),
            veo_settings.seconds_input(),
            io.Combo.Input(
                "person_generation",
                options=["allow_all", "allow_adult"],
                default="allow_all",
                tooltip="Whether people may be generated in the video.",
            ),
            cls._negative_prompt_input(),
        ]

    @classmethod
    def image_to_video_settings_inputs(cls, model_id: str | None = None):
        if _is_omni(model_id or ""):
            return [*_omni_settings_inputs(model_id), reference_image_input()]
        veo_settings = _veo_video_settings(model_id or "")
        return [
            veo_settings.size_input(),
            veo_settings.resolution_input(),
            veo_settings.seconds_input(),
            reference_image_input(),
            io.Combo.Input(
                "person_generation",
                options=["allow_adult"],
                default="allow_adult",
                tooltip="Whether people may be generated in the video. Image-to-video only permits allow_adult.",
            ),
            cls._negative_prompt_input(),
        ]

    @classmethod
    def video_kwargs(cls, model_id: str, settings: dict) -> dict:
        if _is_omni(model_id):
            response_format = {
                "type": "video",
                "aspect_ratio": settings["size"],
                "resolution": OMNI_RESOLUTION_LABELS[settings["resolution"]],
            }
            if settings.get("seconds"):
                response_format["duration"] = f"{settings['seconds']}s"
            return {"response_format": response_format}
        kwargs = {
            "aspectRatio": settings["size"],
            "resolution": VEO_RESOLUTION_MAP[settings["resolution"]],
            "durationSeconds": settings["seconds"],
            "personGeneration": settings["person_generation"],
        }
        if settings.get("negative_prompt"):
            kwargs["negativePrompt"] = settings["negative_prompt"]
        return kwargs

    @classmethod
    def image_to_video_kwargs(cls, model_id: str, settings: dict) -> dict:
        reference_image = settings.get("reference_image")
        if reference_image is None:
            raise ValueError("Image-to-video requires a reference_image input.")
        kwargs = cls.video_kwargs(model_id, settings)
        if _is_omni(model_id):
            # The Interactions API has no separate "reference image" field like
            # avideo_generation's input_reference — each image is just another
            # item in the same ordered `input` content list as the prompt
            # text, so a batch of N images (built upstream with a Batch
            # Images node) becomes N image content items, in order.
            image_contents = [
                {
                    "type": "image",
                    "data": base64.b64encode(buffer.getvalue()).decode(),
                    "mime_type": "image/png",
                }
                for buffer in cls.image_tensor_to_bytesio_list(reference_image)
            ]
            kwargs["input"] = [{"type": "text", "text": settings.get("prompt", "")}, *image_contents]
        else:
            batch_size = getattr(reference_image, "shape", [1])[0]
            if batch_size > 1:
                raise ValueError(
                    f"Veo only accepts a single reference image via litellm (got a batch of "
                    f"{batch_size}) — litellm's Veo integration has no multi-image field yet. "
                    "Gemini Omni Flash models accept a batch of reference images if you need that."
                )
            kwargs["input_reference"] = cls.image_tensor_to_bytesio(reference_image)
        return kwargs

    @classmethod
    def extract_video_bytes(cls, response) -> bytes:
        for step in getattr(response, "steps", None) or []:
            if step.get("type") != "model_output":
                continue
            for item in step.get("content") or []:
                if item.get("type") != "video":
                    continue
                data = item.get("data")
                if data:
                    return base64.b64decode(data)
                raise RuntimeError(
                    "Gemini Omni returned the video by reference (uri) instead of inline "
                    "base64 data, which this litellm-based node can't download. Use the "
                    "'Gemini Omni Video (BYOK)' node instead, which handles uri delivery."
                )
        raise RuntimeError("Gemini Omni response contained no video output.")

    @classmethod
    def list_image_models(cls) -> list[str]:
        # Static only, unlike list_models(): there's no safe live-capability
        # signal to filter on here the way Veo's supported_actions works —
        # "gemini" appears in the name of ordinary chat models too, so a
        # live models.list() name-substring filter would wrongly include them.
        return list(IMAGEN_STATIC_MODELS) + list(NANO_BANANA_STATIC_MODELS)

    @classmethod
    def image_to_image_model_ids(cls) -> list[str]:
        # Image-to-image (aimage_edit) only works for the Nano Banana family —
        # Imagen has no edit endpoint in litellm at all.
        return [model_id for model_id in cls.list_image_models() if _is_nano_banana(model_id)]

    @classmethod
    def image_settings_inputs(cls, model_id: str | None = None):
        return [
            io.Combo.Input(
                "size",
                options=IMAGE_SIZE_OPTIONS,
                default=IMAGE_SIZE_OPTIONS[0],
                tooltip="Image dimensions (width x height).",
            ),
            io.Int.Input(
                "num_images",
                default=1,
                min=1,
                max=4,
                tooltip="Number of images to generate at once.",
            ),
        ]

    @classmethod
    def image_to_image_settings_inputs(cls, model_id: str | None = None):
        return [
            *cls.image_settings_inputs(model_id),
            reference_image_input(),
        ]

    @classmethod
    def image_kwargs(cls, model_id: str, settings: dict) -> dict:
        return {"size": settings["size"], "n": settings["num_images"]}

    @classmethod
    def image_to_image_kwargs(cls, model_id: str, settings: dict) -> dict:
        reference_image = settings.get("reference_image")
        if reference_image is None:
            raise ValueError("Image-to-image requires a reference_image input.")
        kwargs = cls.image_kwargs(model_id, settings)
        # litellm's aimage_edit takes a single image or a list — a batch of N
        # (built upstream with a Batch Images node) becomes a list of N.
        kwargs["image"] = cls.image_tensor_to_bytesio_list(reference_image)
        return kwargs
