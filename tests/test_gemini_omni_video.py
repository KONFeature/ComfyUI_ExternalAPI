"""GeminiOmniVideo node (src/nodes.py) + its REST client (src/gemini_omni.py),
against a fake Gemini API served through httpx.MockTransport."""

import asyncio
import base64
import json
import types
from io import BytesIO
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from src import gemini_omni, nodes

API = "https://generativelanguage.googleapis.com"
UPLOAD_SESSION_URL = f"{API}/upload/v1beta/files?upload_id=session-1"
VIDEO_B64 = base64.b64encode(b"generated-mp4").decode()


def completed_interaction(interaction_id="v1_abc", video=None, text=None):
    content = []
    if text:
        content.append({"type": "text", "text": text})
    if video is not False:
        content.append(video or {"type": "video", "mime_type": "video/mp4", "data": VIDEO_B64})
    return {
        "id": interaction_id,
        "status": "completed",
        "steps": [
            {"type": "user_input", "content": [{"type": "text", "text": "prompt"}]},
            {"type": "model_output", "content": content},
        ],
    }


class FakeGeminiAPI:
    """Routes requests by method + path; each queue's last entry repeats."""

    def __init__(self, create=None, polls=None, file_states=None):
        self.requests = []
        self.create = list(create or [{"id": "v1_abc", "status": "in_progress"}])
        self.polls = list(polls or [completed_interaction()])
        self.file_states = list(file_states or ["ACTIVE"])
        self.uploaded = []

    @staticmethod
    def _next(queue):
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        method, path = request.method, request.url.path
        if method == "POST" and path == "/v1beta/interactions":
            reply = self._next(self.create)
            if isinstance(reply, httpx.Response):
                return reply
            return httpx.Response(200, json=reply)
        if method == "GET" and path.startswith("/v1beta/interactions/"):
            return httpx.Response(200, json=self._next(self.polls))
        if method == "POST" and path.endswith("/cancel"):
            return httpx.Response(200, json={"status": "cancelled"})
        if method == "POST" and path == "/upload/v1beta/files":
            if request.url.params.get("upload_id"):
                self.uploaded.append(request.content)
                file_id = f"upload{len(self.uploaded)}"
                return httpx.Response(
                    200,
                    json={
                        "file": {
                            "name": f"files/{file_id}",
                            "uri": f"{API}/v1beta/files/{file_id}",
                            "mimeType": "video/mp4",
                            "state": "PROCESSING",
                        }
                    },
                )
            return httpx.Response(200, headers={"x-goog-upload-url": UPLOAD_SESSION_URL}, json={})
        if method == "GET" and path.endswith(":download"):
            return httpx.Response(200, content=b"downloaded-mp4")
        if method == "GET" and path.startswith("/v1beta/files/"):
            name = path[len("/v1beta/"):]
            return httpx.Response(
                200,
                json={"name": name, "uri": f"{API}/v1beta/{name}", "state": self._next(self.file_states)},
            )
        return httpx.Response(404, json={"error": {"code": "not_found", "message": f"no route {method} {path}"}})

    def bodies(self, method, path):
        return [
            json.loads(r.content)
            for r in self.requests
            if r.method == method and r.url.path == path and r.content
        ]

    def create_bodies(self):
        return self.bodies("POST", "/v1beta/interactions")

    def paths(self):
        return [(r.method, r.url.path) for r in self.requests]


class FakeVideo:
    def __init__(self, seconds, name="clip"):
        self.seconds = seconds
        self.name = name
        self.saved_with = None

    def get_duration(self):
        return self.seconds

    def save_to(self, buffer, format=None, codec=None):
        self.saved_with = (format, codec)
        buffer.write(f"mp4:{self.name}".encode())


def fake_images(count):
    return types.SimpleNamespace(shape=(count, 64, 64, 3))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    nodes.GeminiOmniVideo.hidden = types.SimpleNamespace(unique_id="omni-node")
    yield
    nodes.GeminiOmniVideo.hidden = None


def run_node(fake_api, progress=None, **kwargs):
    params = {
        "prompt": "a marble rolling down a track",
        "model": "gemini-omni-1.2-flash",
        "task": "auto",
        "resolution": "720p",
        "aspect_ratio": "16:9",
        "duration": "model_default",
        "poll_interval": 5.0,
        "timeout": 60.0,
    }
    params.update(kwargs)

    async def run():
        with patch.object(
            gemini_omni,
            "new_http_client",
            lambda: httpx.AsyncClient(transport=httpx.MockTransport(fake_api.handle)),
        ), patch("asyncio.sleep", AsyncMock(return_value=None)), patch.object(
            nodes.api.execution, "set_progress", progress or AsyncMock()
        ), patch.object(
            gemini_omni.Model,
            "image_tensor_to_bytesio_list",
            side_effect=lambda images: [BytesIO(f"png-{i}".encode()) for i in range(images.shape[0])],
        ):
            return await nodes.GeminiOmniVideo.execute(**params)

    return asyncio.run(run())


# --- schema -----------------------------------------------------------------


def test_schema_builds_with_inputs_and_two_outputs():
    schema = nodes.GeminiOmniVideo.define_schema()
    assert schema.node_id == "GeminiOmniVideoBYOK"
    assert schema.display_name == "Gemini Omni Video (BYOK)"
    assert schema.category == "external_api/video"
    inputs = {i.name: i for i in schema.inputs}
    assert list(inputs) == [
        "prompt", "model", "task", "resolution", "aspect_ratio", "duration", "seed", "images",
        "video_1", "video_2", "video_3", "previous_interaction_id", "api_key", "poll_interval", "timeout",
    ]
    assert inputs["model"].kwargs["default"] == "gemini-omni-1.2-flash"
    assert inputs["model"].kwargs["options"] == [
        "gemini-omni-1.2-flash", "gemini-omni-1.1-flash", "gemini-omni-flash-preview",
    ]
    assert inputs["task"].kwargs["options"] == [
        "auto", "text_to_video", "image_to_video", "reference_to_video", "edit", "extend",
    ]
    assert inputs["resolution"].kwargs["options"] == ["360p", "720p", "1080p", "4k"]
    assert inputs["duration"].kwargs["options"][0] == "model_default"
    assert inputs["duration"].kwargs["options"][1:] == [f"{s}s" for s in range(3, 16)]
    assert "workflow JSON" in inputs["api_key"].kwargs["tooltip"]
    assert inputs["seed"].kwargs["control_after_generate"] is True
    assert len(schema.outputs) == 2
    assert schema.outputs[1].name == "interaction_id"
    assert nodes.GeminiOmniVideo in nodes.NODES


# --- request bodies per task ---------------------------------------------------


def test_text_to_video_background_request_and_polling_returns_inline_video():
    fake = FakeGeminiAPI(
        polls=[{"id": "v1_abc", "status": "in_progress"}, completed_interaction()],
    )
    progress = AsyncMock()
    result = run_node(fake, progress=progress, task="text_to_video", duration="8s", aspect_ratio="9:16")

    video, interaction_id = result.args
    assert video.file_obj.getvalue() == b"generated-mp4"
    assert interaction_id == "v1_abc"

    (body,) = fake.create_bodies()
    assert body == {
        "model": "gemini-omni-1.2-flash",
        "input": [{"type": "text", "text": "a marble rolling down a track"}],
        "response_format": {"type": "video", "resolution": "720p", "aspect_ratio": "9:16", "duration": "8s"},
        "store": True,
        "background": True,
        "generation_config": {"video_config": {"task": "text_to_video"}},
    }
    assert fake.paths() == [
        ("POST", "/v1beta/interactions"),
        ("GET", "/v1beta/interactions/v1_abc"),
        ("GET", "/v1beta/interactions/v1_abc"),
    ]
    assert all(r.headers["x-goog-api-key"] == "env-key" for r in fake.requests)
    progress_values = [call.args[0] for call in progress.await_args_list]
    assert progress_values[0] == 0.0
    assert progress_values[-1] == 60.0
    assert all(call.kwargs["node_id"] == "omni-node" for call in progress.await_args_list)


def test_auto_task_and_model_default_duration_omit_task_and_duration():
    fake = FakeGeminiAPI(create=[completed_interaction()])
    run_node(fake)
    (body,) = fake.create_bodies()
    assert "generation_config" not in body
    assert body["response_format"] == {"type": "video", "resolution": "720p", "aspect_ratio": "16:9"}
    assert fake.paths() == [("POST", "/v1beta/interactions")]  # completed at once: no polling


def test_image_to_video_sends_inline_pngs_before_text():
    fake = FakeGeminiAPI()
    run_node(fake, task="image_to_video", images=fake_images(2), duration="10s")
    (body,) = fake.create_bodies()
    assert body["input"] == [
        {"type": "image", "data": base64.b64encode(b"png-0").decode(), "mime_type": "image/png"},
        {"type": "image", "data": base64.b64encode(b"png-1").decode(), "mime_type": "image/png"},
        {"type": "text", "text": "a marble rolling down a track"},
    ]
    assert body["generation_config"] == {"video_config": {"task": "image_to_video"}}


def test_edit_uploads_video_through_files_api_and_omits_aspect_ratio():
    fake = FakeGeminiAPI(file_states=["PROCESSING", "ACTIVE"])
    source = FakeVideo(12.0, name="source")
    run_node(fake, task="edit", video_1=source, prompt="Make the sky stormy. Keep everything else the same.")

    start, finalize = [r for r in fake.requests if r.url.path == "/upload/v1beta/files"]
    assert start.headers["X-Goog-Upload-Protocol"] == "resumable"
    assert start.headers["X-Goog-Upload-Command"] == "start"
    assert start.headers["X-Goog-Upload-Header-Content-Length"] == str(len(b"mp4:source"))
    assert start.headers["X-Goog-Upload-Header-Content-Type"] == "video/mp4"
    assert start.headers["x-goog-api-key"] == "env-key"
    assert json.loads(start.content) == {"file": {"display_name": "comfyui-omni-input-1.mp4"}}
    assert str(finalize.url) == UPLOAD_SESSION_URL
    assert finalize.headers["X-Goog-Upload-Command"] == "upload, finalize"
    assert finalize.headers["X-Goog-Upload-Offset"] == "0"
    assert finalize.content == b"mp4:source"
    assert source.saved_with == ("mp4", "h264")
    # PROCESSING -> ACTIVE polled before the interaction is created
    assert fake.paths()[2:5] == [
        ("GET", "/v1beta/files/upload1"),
        ("GET", "/v1beta/files/upload1"),
        ("POST", "/v1beta/interactions"),
    ]

    (body,) = fake.create_bodies()
    assert body["input"][0] == {"type": "video", "uri": f"{API}/v1beta/files/upload1", "mime_type": "video/mp4"}
    assert body["input"][1]["type"] == "text"
    assert body["response_format"] == {"type": "video", "resolution": "720p"}
    assert body["generation_config"] == {"video_config": {"task": "edit"}}


def test_extend_sends_duration_and_video_first():
    fake = FakeGeminiAPI()
    run_node(fake, task="extend", video_1=FakeVideo(12.0), duration="8s", prompt="Extend this video.")
    (body,) = fake.create_bodies()
    assert body["input"][0]["type"] == "video"
    assert body["response_format"] == {"type": "video", "resolution": "720p", "duration": "8s"}
    assert body["generation_config"] == {"video_config": {"task": "extend"}}


def test_reference_to_video_orders_videos_then_images_then_text():
    fake = FakeGeminiAPI()
    run_node(
        fake,
        task="reference_to_video",
        images=fake_images(1),
        video_1=FakeVideo(3.0, "a"),
        video_2=FakeVideo(2.5, "b"),
    )
    (body,) = fake.create_bodies()
    assert [item["type"] for item in body["input"]] == ["video", "video", "image", "text"]
    assert [item.get("uri") for item in body["input"][:2]] == [
        f"{API}/v1beta/files/upload1",
        f"{API}/v1beta/files/upload2",
    ]


def test_previous_interaction_id_is_sent_for_conversational_edit():
    fake = FakeGeminiAPI(create=[completed_interaction("v1_second")])
    result = run_node(fake, previous_interaction_id="  v1_first ", prompt="Make the violin invisible.")
    (body,) = fake.create_bodies()
    assert body["previous_interaction_id"] == "v1_first"
    assert body["store"] is True
    assert result.args[1] == "v1_second"


# --- output delivery ------------------------------------------------------------


def test_uri_delivery_waits_for_active_file_then_downloads_with_key():
    uri_video = {
        "type": "video",
        "mime_type": "video/mp4",
        "uri": f"{API}/v1beta/files/out123:download?alt=media",
    }
    fake = FakeGeminiAPI(
        create=[completed_interaction(video=uri_video)],
        file_states=["PROCESSING", "ACTIVE"],
    )
    result = run_node(fake, resolution="4k")

    (body,) = fake.create_bodies()
    assert body["response_format"]["delivery"] == "uri"
    assert body["response_format"]["resolution"] == "4k"
    assert fake.paths() == [
        ("POST", "/v1beta/interactions"),
        ("GET", "/v1beta/files/out123"),
        ("GET", "/v1beta/files/out123"),
        ("GET", "/v1beta/files/out123:download"),
    ]
    download = fake.requests[-1]
    assert download.url.params["alt"] == "media"
    assert download.headers["x-goog-api-key"] == "env-key"
    assert result.args[0].file_obj.getvalue() == b"downloaded-mp4"


def test_relative_files_uri_is_downloaded_from_gemini():
    fake = FakeGeminiAPI(create=[completed_interaction(video={"type": "video", "uri": "files/rel456"})])
    result = run_node(fake, resolution="1080p")
    assert ("GET", "/v1beta/files/rel456:download") in fake.paths()
    assert result.args[0].file_obj.getvalue() == b"downloaded-mp4"


def test_gemini_file_name_parsing():
    assert gemini_omni.gemini_file_name("files/abc-1") == "files/abc-1"
    assert gemini_omni.gemini_file_name(f"{API}/v1beta/files/abc:download?alt=media") == "files/abc"
    assert gemini_omni.gemini_file_name("https://storage.googleapis.com/bucket/files/abc") is None


def test_background_refused_falls_back_to_blocking_request():
    refusal = httpx.Response(
        400, json={"error": {"code": "invalid_request", "message": "background is not supported for this model"}}
    )
    fake = FakeGeminiAPI(create=[refusal, completed_interaction()])
    result = run_node(fake)
    first, second = fake.create_bodies()
    assert first["background"] is True
    assert second["background"] is False
    assert result.args[0].file_obj.getvalue() == b"generated-mp4"


# --- errors -----------------------------------------------------------------------


def test_http_error_becomes_friendly_message():
    fake = FakeGeminiAPI(
        create=[httpx.Response(400, json={"error": {"code": "invalid_request", "message": "Duration too long."}})]
    )
    with pytest.raises(RuntimeError, match=r"Gemini rejected the video request: Duration too long\. \(HTTP 400, invalid_request\)"):
        run_node(fake)


def test_failed_interaction_surfaces_errors_with_safety_wording():
    fake = FakeGeminiAPI(
        polls=[{"id": "v1_abc", "status": "failed", "errors": [{"code": "safety", "message": "Prompt blocked by safety filters."}]}]
    )
    with pytest.raises(RuntimeError, match="content safety filter") as info:
        run_node(fake)
    assert "Prompt blocked by safety filters." in str(info.value)


def test_completed_without_video_reports_model_text():
    fake = FakeGeminiAPI(create=[completed_interaction(video=False, text="I can't make that video.")])
    with pytest.raises(RuntimeError, match="I can't make that video."):
        run_node(fake)


def test_timeout_cancels_the_interaction():
    fake = FakeGeminiAPI(polls=[{"id": "v1_abc", "status": "in_progress"}])
    with pytest.raises(TimeoutError):
        run_node(fake, poll_interval=5.0, timeout=30.0)
    assert fake.paths()[-1] == ("POST", "/v1beta/interactions/v1_abc/cancel")


def test_api_key_override_and_google_api_key_fallback(monkeypatch):
    fake = FakeGeminiAPI(create=[completed_interaction()])
    run_node(fake, api_key="node-key")
    assert fake.requests[0].headers["x-goog-api-key"] == "node-key"

    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    fake = FakeGeminiAPI(create=[completed_interaction()])
    run_node(fake)
    assert fake.requests[0].headers["x-goog-api-key"] == "google-key"


def test_missing_api_key_fails_before_any_request(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    fake = FakeGeminiAPI()
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        run_node(fake)
    assert fake.requests == []


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"prompt": "   "}, "prompt is empty"),
        ({"model": "gemini-omni-1.1-flash", "duration": "15s"}, "3-10s"),
        ({"task": "text_to_video", "images": fake_images(1)}, "text_to_video"),
        ({"task": "image_to_video"}, "1 image"),
        ({"task": "image_to_video", "images": fake_images(3)}, "1 image"),
        ({"task": "image_to_video", "images": fake_images(1), "video_1": FakeVideo(3)}, "images only"),
        ({"task": "image_to_video", "images": fake_images(2), "duration": "12s"}, "First-and-last-frame"),
        ({"images": fake_images(7)}, "at most 6 images"),
        ({"task": "edit"}, "exactly one input video"),
        ({"task": "extend", "video_1": FakeVideo(5), "video_2": FakeVideo(2)}, "exactly one input video"),
        ({"task": "edit", "video_1": FakeVideo(20)}, "at most 15s"),
        ({"task": "extend", "video_1": FakeVideo(5), "duration": "12s"}, "at most 10s per turn"),
        ({"task": "extend", "video_1": FakeVideo(25)}, "30s in total"),
        ({"task": "reference_to_video"}, "at least one reference"),
        ({"task": "reference_to_video", "video_1": FakeVideo(5)}, "Reference videos can be at most 3s"),
        (
            {"task": "reference_to_video", "duration": "12s", "video_1": FakeVideo(2), "video_2": FakeVideo(2)},
            "at most 1 reference video",
        ),
        ({"task": "edit", "previous_interaction_id": "v1_x"}, "Set task to 'auto'"),
    ],
)
def test_invalid_combinations_rejected_before_any_request(kwargs, message):
    fake = FakeGeminiAPI()
    with pytest.raises(ValueError, match=message):
        run_node(fake, **kwargs)
    assert fake.requests == []


def test_15_seconds_allowed_on_1_2():
    fake = FakeGeminiAPI(create=[completed_interaction()])
    run_node(fake, duration="15s")
    assert fake.create_bodies()[0]["response_format"]["duration"] == "15s"
