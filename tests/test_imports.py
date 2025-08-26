def test_imports():
    import llm_interpretor
    from llm_interpretor.models.target import TargetLM
    m = TargetLM("sshleifer/tiny-gpt2")
    out = m.forward("Hello world")
    assert len(out.hidden_states) > 0
