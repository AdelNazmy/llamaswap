"""GPU-affinity VRAM guards: ``meta.gpu_group`` tagging and conflict logic.

The guards must only unload resident servers that share a physical GPU
with the incoming model (``meta.gpu_group`` in backend/*.yaml — arbitrary
per-deployment labels; CUDA device 0 and Vulkan device 2 may be the same
card, so device indices are never compared). A music load on the 4070 Ti
must NOT evict a chat LLM pinned to the R9700. Untagged models keep the
old unload-everything behavior: an unknown GPU conflicts with everything,
so the guards fail towards safety.
"""

import asyncio
from types import SimpleNamespace

from app.main import _conflicting_unloads, _gpu_conflicts, _resident_config
from app.registry import ModelConfig, UnknownModelError


def make_cfg(name, role="llm", gpu_group=None):
    meta = {"family": "test"}
    if gpu_group is not None:
        meta["gpu_group"] = gpu_group
    return ModelConfig(
        name=name,
        role=role,
        command={"binary": "/bin/true", "args": []},
        host="127.0.0.1",
        port=8100,
        meta=meta,
    )


# --- gpu_group normalization -------------------------------------------------


def test_gpu_groups_str_tag():
    assert make_cfg("m", gpu_group="r9700").gpu_groups == frozenset({"r9700"})


def test_gpu_groups_list_tag():
    cfg = make_cfg("m", gpu_group=["4070ti", "r9700"])
    assert cfg.gpu_groups == frozenset({"4070ti", "r9700"})


def test_gpu_groups_absent():
    assert make_cfg("m").gpu_groups == frozenset()


def test_gpu_groups_empty_entries_dropped():
    assert make_cfg("m", gpu_group=["", "  ", "r9700"]).gpu_groups == \
        frozenset({"r9700"})
    assert make_cfg("m", gpu_group="").gpu_groups == frozenset()


# --- _gpu_conflicts truth table ----------------------------------------------


def test_conflict_disjoint_groups():
    a = make_cfg("a", gpu_group="r9700")
    b = make_cfg("b", gpu_group="4070ti")
    assert _gpu_conflicts(a, b) is False
    assert _gpu_conflicts(b, a) is False


def test_conflict_same_group():
    a = make_cfg("a", gpu_group="4070ti")
    b = make_cfg("b", gpu_group="4070ti")
    assert _gpu_conflicts(a, b) is True


def test_conflict_group_intersection():
    # flux-schnell spans both cards; it conflicts with either resident.
    flux = make_cfg("flux", gpu_group=["4070ti", "r9700"])
    assert _gpu_conflicts(flux, make_cfg("llm", gpu_group="r9700")) is True
    assert _gpu_conflicts(flux, make_cfg("tts", gpu_group="4070ti")) is True


def test_conflict_untagged_target():
    assert _gpu_conflicts(
        make_cfg("a"), make_cfg("b", gpu_group="r9700")) is True


def test_conflict_untagged_resident():
    assert _gpu_conflicts(
        make_cfg("a", gpu_group="r9700"), make_cfg("b")) is True


def test_conflict_unresolvable_resident():
    assert _gpu_conflicts(make_cfg("a"), None) is True


# --- fakes for the manager/state plumbing ------------------------------------


class FakeRoleManager:
    """RoleServerManager stand-in: is_running + current_config + unload()."""

    def __init__(self, cfg=None):
        self.cfg = cfg
        self.unloads = 0

    @property
    def is_running(self):
        return self.cfg is not None

    @property
    def current_config(self):
        return self.cfg

    async def unload(self):
        self.unloads += 1
        return True


class FakeChatManager:
    """ProcessManager stand-in: current_name + unload().

    ProcessManager.current_name is a @property (b5417e2), so the fake
    must expose it as a property too — a method here would make the
    guards see a truthy bound-method object instead of the resident
    name, exactly the drift that made these tests fail against the
    correct production code.
    """

    def __init__(self, name=None):
        self._name = name
        self.unloads = 0

    @property
    def current_name(self):
        return self._name

    async def unload(self):
        self.unloads += 1
        return True


class FakeEmbeddingManager:
    """EmbeddingManager stand-in: fixed config + stop_for_resources()."""

    def __init__(self, cfg=None):
        self.config = cfg
        self._running = cfg is not None
        self.stop_reasons = []

    @property
    def is_running(self):
        return self._running

    async def stop_for_resources(self, reason="an LLM"):
        self.stop_reasons.append(reason)


class FakeRegistry:
    def __init__(self, cfgs):
        self._cfgs = cfgs

    def get(self, name):
        if name not in self._cfgs:
            raise UnknownModelError(name, list(self._cfgs))
        return self._cfgs[name]


def make_request(chat=None, tts=None, asr=None, image=None, music=None,
                 embedding=None, cfgs=None):
    state = SimpleNamespace(
        registry=FakeRegistry(cfgs or {}),
        manager=chat if chat is not None else FakeChatManager(),
        audio_managers={
            "tts": tts if tts is not None else FakeRoleManager(),
            "asr": asr if asr is not None else FakeRoleManager(),
        },
        image_manager=image if image is not None else FakeRoleManager(),
        music_manager=music if music is not None else FakeRoleManager(),
        embedding_manager=embedding,
    )
    return SimpleNamespace(app=SimpleNamespace(state=state))


def run_unloads(coros):
    async def _run():
        await asyncio.gather(*coros)
    asyncio.run(_run())


# --- _conflicting_unloads / _resident_config scenarios -----------------------


def test_music_on_4070ti_keeps_r9700_chat_llm():
    """The reported bug: a music load on the 4070 Ti must not evict the
    chat LLM pinned to the R9700. Same-card residents still unload."""
    chat_cfg = make_cfg("chat", gpu_group="r9700")
    music_cfg = make_cfg("music", role="music", gpu_group="4070ti")
    tts_cfg = make_cfg("tts", role="tts", gpu_group="4070ti")
    asr_cfg = make_cfg("asr", role="asr", gpu_group="4070ti")
    img_cfg = make_cfg("img", role="image", gpu_group="4070ti")
    emb_cfg = make_cfg("emb", role="embedding", gpu_group="4070ti")
    chat = FakeChatManager("chat")
    tts, asr = FakeRoleManager(tts_cfg), FakeRoleManager(asr_cfg)
    image = FakeRoleManager(img_cfg)
    emb = FakeEmbeddingManager(emb_cfg)
    req = make_request(
        chat=chat, tts=tts, asr=asr, image=image, embedding=emb,
        cfgs={"chat": chat_cfg, "tts": tts_cfg, "asr": asr_cfg,
              "img": img_cfg, "emb": emb_cfg},
    )
    # _route_music's guard roles: llm, tts, asr, embedding (+ image toggle).
    run_unloads(_conflicting_unloads(req, music_cfg,
                                     ["llm", "tts", "asr", "embedding", "image"]))
    assert chat.unloads == 0  # <-- the fix: different GPU, stays resident
    assert tts.unloads == 1
    assert asr.unloads == 1
    assert image.unloads == 1
    assert len(emb.stop_reasons) == 1
    assert emb.stop_reasons[0] == "the music model"


def test_flux_spans_both_cards_and_evicts_r9700_chat_llm():
    flux_cfg = make_cfg("flux", role="image", gpu_group=["4070ti", "r9700"])
    chat_cfg = make_cfg("chat", gpu_group="r9700")
    chat = FakeChatManager("chat")
    req = make_request(chat=chat, cfgs={"chat": chat_cfg})
    run_unloads(_conflicting_unloads(req, flux_cfg, ["llm"]))
    assert chat.unloads == 1


def test_untagged_chat_llm_still_unloaded_by_tagged_music():
    # An untagged resident is an unknown GPU -> conflicts -> old behavior.
    chat_cfg = make_cfg("chat")  # no gpu_group
    music_cfg = make_cfg("music", role="music", gpu_group="4070ti")
    chat = FakeChatManager("chat")
    req = make_request(chat=chat, cfgs={"chat": chat_cfg})
    run_unloads(_conflicting_unloads(req, music_cfg, ["llm"]))
    assert chat.unloads == 1


def test_untagged_music_unloads_tagged_chat_llm():
    # Unknown GPU on the target side conflicts with everything.
    chat_cfg = make_cfg("chat", gpu_group="r9700")
    music_cfg = make_cfg("music", role="music")  # no gpu_group
    chat = FakeChatManager("chat")
    req = make_request(chat=chat, cfgs={"chat": chat_cfg})
    run_unloads(_conflicting_unloads(req, music_cfg, ["llm"]))
    assert chat.unloads == 1


def test_same_gpu_music_unloads_chat_llm():
    # Both pinned to the same card: the guard must still fire.
    chat_cfg = make_cfg("chat", gpu_group="4070ti")
    music_cfg = make_cfg("music", role="music", gpu_group="4070ti")
    chat = FakeChatManager("chat")
    req = make_request(chat=chat, cfgs={"chat": chat_cfg})
    run_unloads(_conflicting_unloads(req, music_cfg, ["llm"]))
    assert chat.unloads == 1


def test_nothing_resident_produces_no_unloads():
    music_cfg = make_cfg("music", role="music", gpu_group="4070ti")
    req = make_request()  # every manager empty / not running
    assert _conflicting_unloads(
        req, music_cfg, ["llm", "tts", "asr", "image", "music"]) == []
    emb = FakeEmbeddingManager(None)
    req = make_request(embedding=emb)
    assert _conflicting_unloads(req, music_cfg, ["embedding"]) == []


def test_unresolvable_chat_name_is_unloaded():
    # Registry reload race: a resident name the registry no longer knows
    # counts as unknown GPU -> conservative unload.
    chat = FakeChatManager("ghost")
    req = make_request(chat=chat, cfgs={})
    music_cfg = make_cfg("music", role="music", gpu_group="4070ti")
    run_unloads(_conflicting_unloads(req, music_cfg, ["llm"]))
    assert chat.unloads == 1


def test_resident_config_resolution():
    chat_cfg = make_cfg("chat", gpu_group="r9700")
    tts_cfg = make_cfg("tts", role="tts", gpu_group="4070ti")
    req = make_request(
        chat=FakeChatManager("chat"), tts=FakeRoleManager(tts_cfg),
        cfgs={"chat": chat_cfg, "tts": tts_cfg},
    )
    assert _resident_config(req, "llm") is chat_cfg
    assert _resident_config(req, "tts") is tts_cfg
    assert _resident_config(req, "asr") is None
    # Nothing resident on the chat manager -> None (not a registry miss).
    req = make_request(chat=FakeChatManager(None))
    assert _resident_config(req, "llm") is None


def test_role_managers_skip_not_running():
    # A not-running manager is skipped even when its last config would
    # conflict — unload on an empty manager is a pointless no-op.
    tts_cfg = make_cfg("tts", role="tts", gpu_group="4070ti")
    music_cfg = make_cfg("music", role="music", gpu_group="4070ti")
    tts = FakeRoleManager(None)  # not running
    req = make_request(tts=tts)
    assert _conflicting_unloads(req, music_cfg, ["tts"]) == []
    assert tts.unloads == 0


# --- render priority: an LLM may not evict a loaded video model ---------------


def test_video_render_priority_defaults():
    """Chat LLM requests (small and big) must not evict a loaded video
    model by default — a take costs minutes of render and cannot be
    resumed, while the chat LLM reloads in seconds once the lane idles.
    The video route's own pre-take eviction stays enabled: a take needs
    the GPU cleared (unload_on_video governs that direction only)."""
    from app.config import Settings

    s = Settings()
    assert s.unload_video_on_llm is False
    assert s.unload_on_video is True
