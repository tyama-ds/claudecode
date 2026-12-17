"""Image-reading model (VLM) client (stage C, WP7).

- LocalLLMClient.generate_with_images builds the Ollama and the
  OpenAI-compatible payloads and goes through _send_chat_request (usage,
  stage label, the concurrency permit and the cancel check apply);
- text-only payloads are unchanged;
- every other client refuses images (BaseLLMClient default);
- prepare_image downscales, flattens transparency and reads WebP;
- VisionClient turns failures into reply.error (a cancel still raises);
- make_vision_client is always a plain local client: never a
  DelegatedLLMClient, never a fallback to the text model.

No network: the client's transport is replaced by a recorder.
"""

import base64
import io
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from deep_research_tool.api.base import BaseLLMClient, LLMResponse, TokenUsageStats
from deep_research_tool.api.delegation import DelegatedLLMClient
from deep_research_tool.api.local_client import LocalLLMClient
from deep_research_tool.utils.cancellation import RunCancelled
from deep_research_tool.utils.timing import llm_stage
from deep_research_tool.vision.client import (VisionClient, VisionReply, build_vision_client,
                                              make_vision_client, prepare_image)

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

OLLAMA_DONE = {"model": "m", "message": {"role": "assistant", "content": '{"class":"chart"}'},
               "done": True, "done_reason": "stop", "prompt_eval_count": 30, "eval_count": 5}
OPENAI_DONE = {"model": "m", "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": '{"class":"chart"}'}}],
               "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35}}


def _png(size=(40, 30), mode="RGB", color=(200, 10, 10)):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), (0, 128, 0)).save(buf, format="JPEG")
    return buf.getvalue()


def _client(backend, base=None, **kw):
    base = base or ("http://127.0.0.1:9" if backend == "ollama" else "http://127.0.0.1:9/v1")
    c = LocalLLMClient(model="qwen2.5vl:7b", backend=backend, base_url=base, **kw)
    sent = []

    def post(url, payload):
        sent.append((url, json.loads(json.dumps(payload))))
        return json.loads(json.dumps(OLLAMA_DONE if not c._use_openai_routing() else OPENAI_DONE))
    c._post_with_retry = post
    return c, sent


# --------------------------------------------------------------------------
# payloads
# --------------------------------------------------------------------------

class TestImagePayloads:
    def test_ollama_puts_base64_images_in_the_user_message(self):
        c, sent = _client("ollama")
        img = _png()
        resp = c.generate_with_images("何の画像？", [img], system_prompt="短く", max_tokens=123)
        url, payload = sent[0]
        assert url.endswith("/api/chat")
        assert set(payload) == {"model", "messages", "stream", "options"}
        assert payload["options"] == {"temperature": 0.0, "num_predict": 123}
        assert payload["messages"][0] == {"role": "system", "content": "短く"}
        assert payload["messages"][1] == {"role": "user", "content": "何の画像？",
                                          "images": [base64.b64encode(img).decode("ascii")]}
        assert resp.content == '{"class":"chart"}'
        assert resp.usage["total_tokens"] == 35

    def test_openai_compatible_uses_content_parts_with_data_urls(self):
        c, sent = _client("openai_compatible")
        png, jpg = _png(), _jpeg()
        c.generate_with_images("読んで", [png, jpg], temperature=0.0, max_tokens=50)
        url, payload = sent[0]
        assert url.endswith("/v1/chat/completions")
        assert set(payload) == {"model", "messages", "temperature", "max_tokens", "stream",
                                "stream_options"}
        assert payload["temperature"] == 0.0 and payload["max_tokens"] == 50
        (msg,) = payload["messages"]
        assert msg["role"] == "user"
        assert msg["content"][0] == {"type": "text", "text": "読んで"}
        assert msg["content"][1] == {"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}}
        assert msg["content"][2]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    def test_ollama_behind_v1_follows_the_openai_route(self):
        c, sent = _client("ollama", base="http://127.0.0.1:9/v1")
        c.generate_with_images("x", [_png()])
        url, payload = sent[0]
        assert url.endswith("/v1/chat/completions")
        assert isinstance(payload["messages"][-1]["content"], list)
        assert "images" not in payload["messages"][-1]

    def test_no_images_is_refused(self):
        c, sent = _client("ollama")
        with pytest.raises(ValueError):
            c.generate_with_images("x", [])
        with pytest.raises(ValueError):
            c.generate_with_images("x", [b""])
        assert sent == []

    def test_think_setting_still_applies(self):
        c, sent = _client("ollama", think=False)
        c.generate_with_images("x", [_png()])
        assert sent[0][1]["think"] is False


class TestTextPayloadsUnchanged:
    @pytest.mark.parametrize("backend,keys", [
        ("ollama", {"model", "messages", "stream", "options"}),
        ("openai_compatible", {"model", "messages", "temperature", "max_tokens", "stream", "stream_options"}),
    ])
    def test_generate_payload(self, backend, keys):
        c, sent = _client(backend)
        c.generate("hi", system_prompt="sys")
        payload = sent[0][1]
        assert set(payload) == keys
        assert payload["messages"] == [{"role": "system", "content": "sys"},
                                       {"role": "user", "content": "hi"}]

    def test_ollama_options_unchanged(self):
        c, sent = _client("ollama")
        c.generate("hi")
        assert set(sent[0][1]["options"]) == {"temperature", "num_predict"}


class TestRequestPathApplies:
    def test_usage_and_stage_label_are_recorded(self):
        c, _ = _client("ollama")
        c.token_stats = TokenUsageStats()
        with llm_stage("vlm_test_stage"):
            c.generate_with_images("x", [_png()])
        assert c.token_stats.total_calls == 1
        assert c.token_stats.stage_calls() == {"vlm_test_stage": 1}

    def test_concurrency_permit_and_cancel_check_wrap_the_real_post(self):
        c = LocalLLMClient(model="qwen2.5vl:7b", backend="ollama", base_url="http://127.0.0.1:9")
        events = []

        class Limiter:
            @contextmanager
            def permit(self, timeout=None):
                events.append("permit")
                yield

        class Resp:
            status_code = 200
            headers = {"Content-Type": "application/json"}

            def raise_for_status(self):
                pass

            def json(self):
                return json.loads(json.dumps(OLLAMA_DONE))

            def close(self):
                pass

        class Session:
            def post(self, url, json=None, stream=None, timeout=None):
                events.append(("post", url, json["messages"][-1]["images"][0][:8]))
                return Resp()

        c._thread_local.session = Session()
        c.concurrency_limiter = Limiter()
        c.cancel_check = lambda: events.append("cancel_check")
        out = c.generate_with_images("x", [_png()])
        assert out.content == '{"class":"chart"}'
        assert "permit" in events and "cancel_check" in events
        assert events.index("permit") < next(i for i, e in enumerate(events) if isinstance(e, tuple))

    def test_a_cancel_propagates_as_run_cancelled(self):
        c, _ = _client("ollama")

        def boom(url, payload):
            raise RuntimeError("transport failed")
        c._post_with_retry = boom

        def cancel():
            raise RunCancelled("stopped")
        c.cancel_check = cancel
        with pytest.raises(RunCancelled):
            c.generate_with_images("x", [_png()])
        with pytest.raises(RunCancelled):
            VisionClient(c).ask("x", _png())


class TestOtherClientsRefuse:
    def test_base_default_raises_not_implemented(self):
        class Plain(BaseLLMClient):
            def _initialize_client(self):
                pass

            def chat(self, messages, system_prompt=None, **kw):
                return LLMResponse(content="", model="m")

            def generate(self, prompt, system_prompt=None, **kw):
                return LLMResponse(content="", model="m")

        with pytest.raises(NotImplementedError, match="この接続先は画像を扱えません"):
            Plain().generate_with_images("x", [_png()])
        reply = VisionClient(Plain()).ask("x", _png())
        assert reply.error == "この接続先は画像を扱えません" and reply.text == ""


# --------------------------------------------------------------------------
# prepare_image
# --------------------------------------------------------------------------

class TestPrepareImage:
    def test_large_image_is_downscaled_to_png(self):
        out = prepare_image(_png((3000, 1500)), max_side=1024)
        with Image.open(io.BytesIO(out)) as im:
            assert im.format == "PNG" and im.mode == "RGB"
            assert im.size == (1024, 512)

    def test_small_image_keeps_its_size(self):
        with Image.open(io.BytesIO(prepare_image(_png((300, 200))))) as im:
            assert im.size == (300, 200)

    def test_transparency_is_flattened_on_white(self):
        rgba = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        rgba.putpixel((0, 0), (255, 0, 0, 255))
        buf = io.BytesIO()
        rgba.save(buf, format="PNG")
        with Image.open(io.BytesIO(prepare_image(buf.getvalue()))) as im:
            assert im.getpixel((5, 5)) == (255, 255, 255)
            assert im.getpixel((0, 0)) == (255, 0, 0)

    def test_webp_is_read(self):
        from PIL import features
        if not features.check("webp"):
            pytest.skip("Pillow without WebP")
        buf = io.BytesIO()
        Image.new("RGB", (2000, 100), (1, 2, 3)).save(buf, format="WEBP")
        with Image.open(io.BytesIO(prepare_image(buf.getvalue(), max_side=500))) as im:
            assert im.format == "PNG" and im.size == (500, 25)

    def test_grey_and_palette_become_rgb(self):
        for mode in ("L", "P", "I;16"):
            buf = io.BytesIO()
            Image.new(mode, (8, 8)).save(buf, format="PNG")
            with Image.open(io.BytesIO(prepare_image(buf.getvalue()))) as im:
                assert im.mode == "RGB", mode

    @pytest.mark.parametrize("bad", [b"", b"not an image at all", None, "text"])
    def test_garbage_is_none(self, bad):
        assert prepare_image(bad) is None


# --------------------------------------------------------------------------
# VisionClient
# --------------------------------------------------------------------------

class _LLM:
    model = "qwen2.5vl:7b"
    base_url = "http://127.0.0.1:9"

    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def generate_with_images(self, prompt, images, system_prompt=None, temperature=0.0, max_tokens=600):
        self.calls.append({"prompt": prompt, "images": images, "system": system_prompt,
                           "temperature": temperature, "max_tokens": max_tokens})
        if self.exc:
            raise self.exc
        return LLMResponse(content=self.reply, model=self.model)


class TestVisionClient:
    def test_reply_and_prepared_image(self):
        llm = _LLM(reply='{"number":"1234"}')
        reply = VisionClient(llm, max_side=100).ask("p", _png((400, 200)), system="s", max_tokens=77)
        assert isinstance(reply, VisionReply)
        assert reply.text == '{"number":"1234"}' and reply.error is None and reply.seconds >= 0
        call = llm.calls[0]
        assert call["temperature"] == 0.0 and call["max_tokens"] == 77 and call["system"] == "s"
        with Image.open(io.BytesIO(call["images"][0])) as im:
            assert im.size == (100, 50)

    def test_errors_come_back_as_reply_error(self):
        reply = VisionClient(_LLM(exc=RuntimeError("Ollama API error: boom"))).ask("p", _png())
        assert reply.text == "" and "boom" in reply.error

    def test_client_without_image_support(self):
        reply = VisionClient(SimpleNamespace(model="m")).ask("p", _png())
        assert reply.error == "この接続先は画像を扱えません"

    def test_undecodable_image_is_not_sent(self):
        llm = _LLM(reply="{}")
        reply = VisionClient(llm).ask("p", b"\x89PNG broken")
        assert reply.error == "画像を読み込めません" and llm.calls == []

    def test_a_delegated_client_is_unwrapped_and_never_falls_back(self):
        local = _LLM(exc=RuntimeError("local down"))
        fallback = _LLM(reply='{"class":"logo"}')
        wrapped = DelegatedLLMClient(local, fallback=fallback, role_label="r", setting_label="s")
        vc = VisionClient(wrapped)
        assert vc.llm is local and not isinstance(vc.llm, DelegatedLLMClient)
        reply = vc.ask("p", _png())
        assert reply.error and "local down" in reply.error
        assert fallback.calls == []


# --------------------------------------------------------------------------
# make_vision_client
# --------------------------------------------------------------------------

def _api(**kw):
    from deep_research_tool.config import APIConfig
    api = APIConfig()
    for k, v in kw.items():
        setattr(api, k, v)
    return api


class TestMakeVisionClient:
    def test_none_without_a_model(self):
        assert make_vision_client(_api(vlm_model="")) is None
        assert make_vision_client(_api(vlm_model="   ")) is None

    def test_a_plain_local_client_with_the_vlm_settings(self):
        from deep_research_tool.config import LocalLLMBackend
        vc = make_vision_client(_api(vlm_model="qwen2.5vl:7b", vlm_base_url=None,
                                     local_base_url="http://127.0.0.1:11434/",
                                     local_backend=LocalLLMBackend.OLLAMA, vlm_timeout=42,
                                     local_api_key="k-123", local_model="llama3.1:8b"))
        assert isinstance(vc, VisionClient)
        assert isinstance(vc.llm, LocalLLMClient) and not isinstance(vc.llm, DelegatedLLMClient)
        assert vc.llm.model == "qwen2.5vl:7b"            # never the text model
        assert vc.llm.base_url == "http://127.0.0.1:11434"
        assert vc.llm.backend == "ollama"
        assert vc.llm.timeout == 42.0
        assert vc.llm.max_concurrency == 1
        assert vc.llm.api_key == "k-123"
        assert vc.warnings == []

    def test_vlm_base_url_and_backend_win(self):
        vc = make_vision_client(_api(vlm_model="llava:13b", vlm_base_url="http://10.0.0.5:8000/v1",
                                     vlm_backend="openai_compatible",
                                     local_base_url="http://127.0.0.1:11434"))
        assert vc.llm.base_url == "http://10.0.0.5:8000/v1"
        assert vc.llm.backend == "openai_compatible"

    def test_a_whole_config_supplies_the_proxy(self):
        cfg = SimpleNamespace(api=_api(vlm_model="llava:13b", local_base_url="http://127.0.0.1:1"),
                              proxy=SimpleNamespace(http_proxy="http://proxy:3128",
                                                    https_proxy=None, verify_ssl=False))
        vc = make_vision_client(cfg)
        assert vc.llm._http_proxy == "http://proxy:3128" and vc.llm._verify_ssl is False

    def test_known_model_alias_is_warned(self, capsys):
        vc = make_vision_client(_api(vlm_model="qwen", local_base_url="http://127.0.0.1:1"))
        assert vc.llm.model == "qwen2:7b"
        assert vc.warnings and "qwen2:7b" in vc.warnings[0]
        assert "qwen2:7b" in capsys.readouterr().out

    def test_build_failure_gives_none(self, capsys):
        assert make_vision_client(_api(vlm_model="llava", vlm_timeout=-5,
                                       local_base_url="http://127.0.0.1:1")) is None
        assert "画像モデルのクライアントを作れません" in capsys.readouterr().out

    def test_build_vision_client_keeps_the_warning_quiet(self, capsys):
        vc = build_vision_client("qwen", base_url="http://127.0.0.1:1")
        assert vc.warnings and capsys.readouterr().out == ""

    def test_build_vision_client_raises_on_empty_model(self):
        with pytest.raises(ValueError):
            build_vision_client("")

    def test_get_client_is_called_as_provider_local(self, monkeypatch):
        seen = {}
        import deep_research_tool.api as api_mod

        def fake_get_client(**kw):
            seen.update(kw)
            return SimpleNamespace(model=kw["model"], base_url=kw["base_url"])
        monkeypatch.setattr(api_mod, "get_client", fake_get_client)
        vc = make_vision_client(_api(vlm_model="minicpm-v", local_base_url="http://h:1"))
        assert seen["provider"] == "local" and seen["local_concurrency"] == 1
        assert seen["model"] == "minicpm-v" and seen["local_timeout"] == 180
        assert isinstance(vc, VisionClient)
