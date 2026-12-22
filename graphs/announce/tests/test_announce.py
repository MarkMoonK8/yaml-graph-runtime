"""announce: draft, review (interrupt), reject with a note, redraft, approve, publish."""
from ygr import Runtime


def test_reject_redraft_approve(copy_project):
    proj = copy_project("announce")
    mock = str(proj / "graphs" / "announce" / "mock.yaml")
    run = Runtime(proj).invoke("announce", mock=mock)
    assert run.status == "interrupted" and run.next == ["review"]
    assert run.interrupts[0].value.startswith("Publish this?")
    first = run.state["draft"]["text"]

    run = Runtime(proj).approve("announce", run.thread_id, False, note="Shorter", mock=mock)   # new process
    assert run.status == "interrupted" and run.path == ["draft", "review", "draft"]
    assert "Shorter" in run.state["draft"]["input"]                                          # note reached the model
    second = run.state["draft"]["text"]
    assert second != first

    run = Runtime(proj).approve("announce", run.thread_id, True, mock=mock)
    assert run.status == "completed" and run.path[-1] == "publish" and run.state["publish"]["text"] == second


def test_history_and_replay(copy_project):
    proj = copy_project("announce")
    mock = str(proj / "graphs" / "announce" / "mock.yaml")
    rt = Runtime(proj)
    run = rt.invoke("announce", mock=mock, thread_id="t")
    waiting = run.checkpoint_id
    rt.approve("announce", "t", True, mock=mock)
    assert rt.get_history("announce", "t")[0]["status"] == "completed"
    fork = rt.invoke("announce", thread_id="t", checkpoint_id=waiting, mock=mock)
    assert fork.status == "interrupted" and fork.next == ["review"]
