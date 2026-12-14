from coding_agent.tasks import expected_task_count, list_tasks, load_task


def test_exactly_fifteen_tasks():
    tasks = list_tasks()
    assert len(tasks) == expected_task_count() == 15


def test_task_ids_are_task_xx():
    ids = [t.task_id for t in list_tasks()]
    assert ids == [f"task_{i:02d}" for i in range(1, 16)]


def test_load_task_has_src_and_tests():
    task = load_task("task_01")
    assert (task.path / "src").is_dir()
    assert (task.path / "tests").is_dir()
    assert task.description


def test_each_task_has_failing_tests_initially():
    """Sanity: buggy sources exist and tests directories are non-empty."""
    for task in list_tasks():
        src_files = list((task.path / "src").glob("*.py"))
        test_files = list((task.path / "tests").glob("test_*.py"))
        assert src_files, task.task_id
        assert test_files, task.task_id
