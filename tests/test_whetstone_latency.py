import pytest
from whetstone.eval.latency import compare


def side():
    settings=dict(gpu="l4",quantization_class="Q4_K_M",per_slot_context=16384,total_context=65536,slots=4,
                  kv_cache="q8",batch=512,ubatch=128,threads=2,workers=4,scheduler="s",prefetch=2,concurrency=4,
                  prompts="a",seeds=[42],policy="pinned",build="b5401",engine="llama.cpp",grammar=True,
                  initial_cache_state="cold",cache="off",model="base")
    return dict(settings=settings,status="completed",wall_s=3,tasks=[dict(id="a",replay_clean=True,correct=True,
                elapsed_s=2,ttft_s=0.1,tokens=50,decode_s=1)])


def test_only_model_and_adapter_may_change():
    a,b=side(),side()
    b["settings"].update(model="tuned",adapters=["a"])
    b["tasks"][0]["decode_s"]=0.5
    assert compare(a,b)["ratio"]==2
    b["settings"]["threads"]=3
    assert compare(a,b)["status"]=="incompatible"
    b["settings"]["adapters"].append("b")
    with pytest.raises(ValueError):
        compare(a,b)


def test_insufficient_slots_never_count():
    a=side()
    a["settings"]["concurrency"]=8
    assert compare(a,a)["status"]=="did_not_fit"
