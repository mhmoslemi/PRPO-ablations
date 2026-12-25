"""Exercise the SQLite dispatcher without spawning sandbox processes."""

from collections import Counter
from queue import Queue
from types import SimpleNamespace

from evaluation.shared_service import SharedQueue


def submit_jobs(broker, problem, count, namespace):
    payload = {"config": {"problem": problem, "eval_cpus": 1, "sandbox_timeout_s": 60},
               "parent": {}, "text": ""}
    for index in range(count):
        broker.submit(namespace, str(index), payload)


def test_ac1_slots_are_loaned_and_reclaimed(tmp_path, monkeypatch):
    pairs = [(cpu,) for cpu in range(80)]
    launches = Queue()

    def launch(row, pair):
        launches.put((row["namespace"], int(row["identity"])))
        return SimpleNamespace(poll=lambda: None)

    # Queue the other tasks first, then restart the broker before dispatch.
    broker = SharedQueue(tmp_path, pairs, start_dispatch=False, ac1_workers=53)
    try:
        submit_jobs(broker, "ac2", 80, "a")
        submit_jobs(broker, "erdos", 80, "b")
        submit_jobs(broker, "ac1", 80, "c")
    finally:
        broker.close()

    broker = SharedQueue(tmp_path, pairs, start_dispatch=False, launch=launch, ac1_workers=53)
    monkeypatch.setattr(broker, "_reap", lambda *args: True)
    try:
        broker.thread.start()
        jobs = [launches.get(timeout=5) for _ in pairs]
        assert Counter(name for name, _ in jobs) == {"c": 53, "a": 14, "b": 13}
        for name, count in (("c", 53), ("a", 14), ("b", 13)):
            assert [index for task, index in jobs if task == name] == list(range(count))

        broker.cancel("c")
        assert Counter(launches.get(timeout=5)[0] for _ in range(53)) == {"a": 26, "b": 27}
        assert broker.health()["running"] == 80

        submit_jobs(broker, "ac1", 80, "new")
        assert broker.health()["running"] == 80 and launches.empty()
        broker.cancel("a")
        assert [launches.get(timeout=5)[0] for _ in range(40)] == ["new"] * 40
        broker.cancel("b")
        assert [launches.get(timeout=5)[0] for _ in range(40)] == ["new"] * 40
    finally:
        broker.close()


def test_default_still_uses_global_fifo(tmp_path):
    broker = SharedQueue(tmp_path, [(0,), (1,)], start_dispatch=False)
    try:
        submit_jobs(broker, "erdos", 1, "first")
        submit_jobs(broker, "ac1", 1, "second")
        assert broker._next_job()["namespace"] == "first"
    finally:
        broker.close()
