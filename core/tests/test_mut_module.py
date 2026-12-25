"""Tests for tools/mut_module.py, the mutation-testing runner: the mutants it makes and a whole run on a tiny repo."""
import argparse
import ast
import contextlib
import importlib.util
import io
import json
import os
import shutil
# runs the tool in a scratch repo
import subprocess  # nosec B404
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[2] / "tools" / "mut_module.py"
spec = importlib.util.spec_from_file_location("mut_module", TOOL)
mut = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mut)

CALC = '''def clamp(x, low, high):
    if x < low:
        return low
    if x > high:
        return high
    return x


def double(x):
    return x * 2
'''

STRONG = '''import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import calc


class T(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual(calc.clamp(5, 1, 3), 3)
        self.assertEqual(calc.clamp(0, 1, 3), 1)
        self.assertEqual(calc.clamp(1, 1, 3), 1)
        self.assertEqual(calc.clamp(3, 1, 3), 3)
        self.assertEqual(calc.clamp(2, 1, 3), 2)

    def test_double(self):
        self.assertEqual(calc.double(4), 8)
'''

WEAK = STRONG.replace("    def test_double(self):\n        self.assertEqual(calc.double(4), 8)\n", "")


# CALC after an edit: new code above double() (one new function has the very same `return x * 2`), so positions and lines move
EDITED = CALC.replace('def clamp(', 'LIMIT = 10\n\n\ndef other(x):\n    return x * 2\n\n\ndef clamp(')

PICK = '''def pick(a, b):
    if a:
        return 1
    if b:
        return 1
    return 0
'''

PICK_TESTS = '''import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import calc


class T(unittest.TestCase):
    def test_pick(self):
        self.assertEqual(calc.pick(True, False), 1)
        self.assertEqual(calc.pick(False, False), 0)
'''


def kinds(source):
    return sorted(m[2] for m in mut.enumerate_mutants(ast.parse(source)))


class MutantTests(unittest.TestCase):
    def test_each_kind_is_found(self):
        source = "def f(a, b):\n    if not a and b == 3 or a is None:\n        return a + 1\n    return True\n"
        self.assertEqual(kinds(source), ["bin", "bool", "bool", "boolc", "cmp", "cmp", "int+", "int+", "int-", "int-", "not", "ret", "ret"])

    def test_text_is_not_a_number_and_text_addition_is_left_alone(self):
        self.assertEqual(kinds("x = 'a' + 'b'\ny = f'{1}' + 'z'\nz = 'abc'\n"), ["int+", "int-"])

    def test_return_none_and_bare_return_are_not_mutated(self):
        self.assertEqual(kinds("def f():\n    return None\n\ndef g():\n    return\n"), [])

    def test_bool_is_not_counted_as_a_number(self):
        self.assertEqual(kinds("x = True\n"), ["boolc"])

    def test_apply_changes_the_code_and_undo_restores_it(self):
        source = "def f(a):\n    if not a:\n        return a + 2 * 3\n    return a < 1\n"
        tree = ast.parse(source)
        before = ast.unparse(tree)
        seen = set()
        for _, _, kind, desc, apply, undo in mut.enumerate_mutants(tree):
            apply()
            changed = ast.unparse(tree)
            self.assertNotEqual(changed, before, (kind, desc))
            compile(changed, "<mutant>", "exec")
            seen.add(changed)
            undo()
            self.assertEqual(ast.unparse(tree), before, (kind, desc))
        self.assertGreater(len(seen), 8)

    def test_dropping_not_turns_it_into_a_double_negation(self):
        tree = ast.parse("def f(a):\n    return not a\n")
        (m,) = [m for m in mut.enumerate_mutants(tree) if m[2] == "not"]
        m[4]()
        self.assertIn("return not not a", ast.unparse(tree))

    def test_ids_are_stable_between_parses(self):
        first = [m[0] for m in mut.enumerate_mutants(ast.parse(CALC))]
        again = [m[0] for m in mut.enumerate_mutants(ast.parse(CALC))]
        self.assertEqual(first, again)
        self.assertEqual(len(first), len(set(first)))

    def test_annotations_are_not_mutated_but_the_code_around_them_is(self):
        # Python 3.14 does not evaluate annotations, 3.13 does: `str | None` -> `str & None` would be killed on one and survive on the other
        source = ("def f(a: int | None, *rest: 1 | 2, key: Annotated[int, 7] = 3, **kw: int | str) -> int | None:\n    return a\n\n\n"
                  "async def g() -> int | None:\n    pass\n\n\n"
                  "y: int | None = 5\n")
        self.assertEqual(kinds(source), ["int+", "int+", "int-", "int-", "ret"])  # the default 3, the value 5, `return a`

    def test_skipping_annotations_keeps_the_ids_of_the_other_mutants(self):
        # --only matches by id, so an id must stay the node's position in ast.walk, annotation nodes included (ast.walk goes
        # level by level: the annotation comes before the deeper `a + 1`)
        tree = ast.parse("def f(a: int | None):\n    if a:\n        return a + 1\n")
        add = next(i for i, node in enumerate(ast.walk(tree)) if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add))
        self.assertIn(f"{add}:bin:0", [m[0] for m in mut.enumerate_mutants(tree)])

    def test_a_key_does_not_depend_on_where_the_node_sits_in_the_tree(self):
        # `a + b + c` is two additions starting at the same column; the padding moves their positions one by one, past the point
        # where one has a digit more than the other
        source = "def f(a, b, c):\n    return a + b + c\n"

        def keys(text):
            tree = ast.parse(text)
            mutants = mut.enumerate_mutants(tree)
            found = mut.mutant_keys(tree, mutants)
            return [found[m[0]] for m in mutants], [m[0] for m in mutants]

        first, ids = keys(source)
        self.assertEqual(len(set(first)), len(first))
        for padding in range(1, 100):
            moved, moved_ids = keys("pass\n" * padding + source)
            self.assertNotEqual(moved_ids, ids)
            self.assertEqual(sorted(moved), sorted(first), padding)
            adds = {mid: key for mid, key in zip(moved_ids, moved) if ":bin:" in mid}
            # ast.walk meets the outer addition first, as it did before
            self.assertEqual([adds[mid] for mid in sorted(adds, key=lambda m: int(m.split(":")[0]))],
                             [key for mid, key in zip(ids, first) if ":bin:" in mid], padding)

    def test_a_key_covers_a_statement_but_not_the_statements_inside_it(self):
        def keys(text):
            tree = ast.parse(text)
            mutants = mut.enumerate_mutants(tree)
            found = mut.mutant_keys(tree, mutants)
            return {(m[1], m[2], m[3]): found[m[0]] for m in mutants}

        source = "def f(a):\n    if a > 1:\n        print(a)\n    else:\n        print(0)\n"
        before = keys(source)
        after = keys(source.replace("print(a)", "a.stop()").replace("print(0)", "a.go()"))
        self.assertEqual(after[(2, "cmp", "Gt -> LtE")], before[(2, "cmp", "Gt -> LtE")])
        self.assertNotEqual(keys(source.replace("a > 1", "a.n > 1"))[(2, "cmp", "Gt -> LtE")], before[(2, "cmp", "Gt -> LtE")])


class CopyTests(unittest.TestCase):
    def test_the_scratch_copy_leaves_out_virtual_environments_caches_and_runtime_folders(self):
        repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, repo, True)
        for name in ("core/agent", "myenv/lib", ".git", "core/__pycache__", "sdmodels", "memory", "inputs"):
            (repo / name).mkdir(parents=True)
            (repo / name / "f.txt").write_text("x", encoding="utf-8")
        (repo / "myenv" / "pyvenv.cfg").write_text("home = /usr", encoding="utf-8")
        (repo / "core" / "agent" / "a.pyc").write_text("x", encoding="utf-8")
        copy = repo.parent / (repo.name + "-copy")
        self.addCleanup(shutil.rmtree, copy, True)
        with patch.object(mut, "ROOT", repo):
            mut.copy_repo(str(copy))
        found = sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file())
        self.assertEqual(found, ["core/agent/f.txt"])


class DriverTests(unittest.TestCase):
    def test_it_stops_at_the_first_failure_and_reports_what_ran(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        (folder / "tests").mkdir()
        (folder / "tests" / "test_two.py").write_text(
            "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.fail('a')\n\n"
            "    def test_b(self):\n        self.fail('b')\n", encoding="utf-8")
        old_cwd, old_path = os.getcwd(), list(sys.path)
        self.addCleanup(lambda: (os.chdir(old_cwd), sys.path[:] == old_path or sys.path.__setitem__(slice(None), old_path),
                                 sys.modules.pop("test_two", None)))
        os.chdir(folder)
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            code = mut.driver(["test_two"])
        self.assertEqual(code, 1)
        lines = shown.getvalue().splitlines()
        self.assertEqual(lines[:2], ["DRIVER 1 0", "FAILED test_two.T.test_a"])
        self.assertEqual(lines[-1], "AssertionError: a")


class RunTests(unittest.TestCase):
    """A whole run against a tiny repo that holds its own copy of the script (the script finds the repo from its own place)."""

    def setUp(self):
        self.repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.repo, True)
        (self.repo / "tools").mkdir()
        shutil.copy(TOOL, self.repo / "tools" / "mut_module.py")
        (self.repo / "core" / "agent").mkdir(parents=True)
        (self.repo / "core" / "tests").mkdir()
        (self.repo / "core" / "agent" / "calc.py").write_text(CALC, encoding="utf-8")

    def write_tests(self, text, name="test_calc.py"):
        (self.repo / "core" / "tests" / name).write_text(text, encoding="utf-8")

    def run_tool(self, *args):
        cmd = [sys.executable, str(self.repo / "tools" / "mut_module.py"), *args]
        return subprocess.run(  # nosec B603  # nosemgrep: dangerous-subprocess-use-audit
            cmd, cwd=self.repo, capture_output=True, text=True, timeout=300, check=False)

    def results(self, name="r.json"):
        return json.loads((self.repo / name).read_text(encoding="utf-8"))["mutants"]

    def test_a_strong_suite_kills_nearly_everything_and_a_weak_one_does_not(self):
        self.write_tests(STRONG)
        strong = self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json", "--jobs", "2")
        self.assertEqual(strong.returncode, 0, strong.stderr)
        survivors = [m for m in self.results() if m["status"] == "survived"]
        self.assertEqual([m["kind"] for m in survivors], [], survivors)
        self.write_tests(WEAK)
        weak = self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        self.assertEqual(weak.returncode, 0, weak.stderr)
        late = {m["line"] for m in self.results() if m["status"] == "survived"}
        self.assertEqual(late, {10}, "only the untested double() should survive")
        self.assertIn("line    10", weak.stdout)

    def test_the_target_file_is_left_as_it_was(self):
        self.write_tests(STRONG)
        self.run_tool("core/agent/calc.py", "test_calc.py")
        self.assertEqual((self.repo / "core" / "agent" / "calc.py").read_text(encoding="utf-8"), CALC)

    def test_only_reruns_the_survivors_of_an_earlier_file(self):
        self.write_tests(WEAK)
        self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        first = [m["id"] for m in self.results() if m["status"] != "killed"]
        self.assertTrue(first)
        self.write_tests(STRONG)
        again = self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "r.json", "--out", "r2.json")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn(f"rerun: {len(first)} of {len(first)} now caught", again.stdout)
        self.assertEqual({m["status"] for m in self.results("r2.json")}, {"killed"})

    def test_a_rerun_scores_the_whole_earlier_run_not_just_what_it_tried_again(self):
        self.write_tests(WEAK)
        self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        total = len(self.results())
        left = sum(m["status"] == "survived" for m in self.results())
        self.assertTrue(0 < left < total)
        # one survivor tried again, with the same weak tests: the others stay in the result as survivors
        one = self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "r.json", "--limit", "1", "--out", "r2.json")
        self.assertEqual(one.returncode, 0, one.stderr)
        self.assertIn("rerun: 0 of 1 now caught", one.stdout)
        self.assertIn(f"{total} mutants, {total - left} caught", one.stdout)
        self.assertIn(f"score {100 * (total - left) // total}%", one.stdout)
        self.assertEqual(one.stdout.count("(survived)"), left)
        self.assertEqual(len(self.results("r2.json")), total)
        # and that result can be the next --only
        self.write_tests(STRONG)
        rest = self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "r2.json", "--out", "r3.json")
        self.assertIn(f"rerun: {left} of {left} now caught", rest.stdout)
        self.assertIn(f"{total} mutants, {total} caught", rest.stdout)
        self.assertIn("score 100%", rest.stdout)

    def test_only_finds_the_survivors_again_after_the_source_is_edited(self):
        self.write_tests(WEAK)
        self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        total, before = len(self.results()), [m for m in self.results() if m["status"] == "survived"]
        (self.repo / "core" / "agent" / "calc.py").write_text(EDITED, encoding="utf-8")
        again = self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "r.json", "--out", "r2.json")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn(f"rerun: 0 of {len(before)} now caught", again.stdout)
        self.assertNotIn("not found", again.stdout)
        after = [m for m in self.results("r2.json") if m["status"] == "survived"]
        line = EDITED.splitlines().index("def double(x):") + 2
        self.assertEqual({m["line"] for m in after}, {line})
        self.assertEqual(sorted(m["desc"] for m in after), sorted(m["desc"] for m in before))
        self.assertEqual(len(self.results("r2.json")), total, "the new code was not asked for")
        # a survivor that is carried over without being tried again is on its new line too
        self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "r.json", "--limit", "1", "--out", "r3.json")
        self.assertEqual({m["line"] for m in self.results("r3.json") if m["status"] == "survived"}, {line})

    def test_only_leaves_out_and_names_the_mutants_whose_statement_changed(self):
        self.write_tests(WEAK)
        self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        total, left = len(self.results()), [m for m in self.results() if m["status"] == "survived"]
        changed = CALC.replace("return x * 2", "return x * 3")
        (self.repo / "core" / "agent" / "calc.py").write_text(changed, encoding="utf-8")
        gone = self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "r.json", "--out", "r2.json")
        self.assertNotEqual(gone.returncode, 0, "every survivor is gone, so there is nothing to run")
        self.assertIn(f"not found in the source any more: {len(left)} of {total}", gone.stderr)
        self.assertIn(f"{len(left)} of them survivors (old lines 10)", gone.stderr)

    def test_identical_statements_are_told_apart_by_their_order_in_the_source(self):
        calc = self.repo / "core" / "agent" / "calc.py"
        calc.write_text(PICK, encoding="utf-8")
        self.write_tests(PICK_TESTS)
        self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        second = sorted((m["kind"], m["desc"]) for m in self.results() if m["status"] == "survived" and m["line"] == 5)
        self.assertTrue(second)
        # the first `return 1` goes one level deeper, so ast.walk now meets it after the second one
        deeper = PICK.replace("    if a:\n        return 1\n", "    if a:\n        if a:\n            return 1\n")
        calc.write_text(deeper, encoding="utf-8")
        self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "r.json", "--out", "r2.json")
        left = [m for m in self.results("r2.json") if m["status"] == "survived" and m["desc"] in ("1 -> 2", "1 -> 0")]
        self.assertEqual({m["line"] for m in left}, {6}, left)
        # a third identical statement: which is which can no longer be told, so none of them is guessed
        calc.write_text(PICK.replace("    return 0", "    if a and b:\n        return 1\n    return 0"), encoding="utf-8")
        third = self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "r.json", "--out", "r3.json")
        self.assertIn("not found in the source any more", third.stdout + third.stderr)

    def test_a_file_without_keys_is_used_only_where_the_same_change_is_still_on_the_same_line(self):
        self.write_tests(WEAK)
        self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        data = json.loads((self.repo / "r.json").read_text(encoding="utf-8"))
        for m in data["mutants"]:
            del m["key"]
        (self.repo / "old.json").write_text(json.dumps(data), encoding="utf-8")
        left = sum(m["status"] == "survived" for m in data["mutants"])
        same = self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "old.json", "--out", "r2.json")
        self.assertIn(f"rerun: 0 of {left} now caught", same.stdout)
        (self.repo / "core" / "agent" / "calc.py").write_text(EDITED, encoding="utf-8")
        moved = self.run_tool("core/agent/calc.py", "test_calc.py", "--only", "old.json", "--out", "r3.json")
        self.assertNotEqual(moved.returncode, 0)
        self.assertIn(f"{left} of them survivors", moved.stderr)

    def test_a_test_that_runs_out_of_ports_is_not_a_kill(self):
        self.write_tests(STRONG.replace("        self.assertEqual(calc.double(4), 8)\n",
                                        "        if calc.double(4) != 8:\n"
                                        "            raise OSError('[WinError 10048] Only one usage of each socket address')\n"))
        tool = self.repo / "tools" / "mut_module.py"
        text = tool.read_text(encoding="utf-8")
        self.assertIn("PORT_WAIT = 120 ", text)
        tool.write_text(text.replace("PORT_WAIT = 120 ", "PORT_WAIT = 0 "), encoding="utf-8")
        done = self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json", "--lines", "10-10")
        self.assertEqual(done.returncode, 0, done.stderr)
        found = {m["desc"]: m["status"] for m in self.results()}
        self.assertEqual(found["Mult -> Add"], "no-ports")
        self.assertEqual(found["2 -> 3"], "no-ports")
        self.assertIn("0 caught", done.stdout)
        self.assertIn(f"{len(found)} not judged (no free port)", done.stdout)
        self.assertNotIn("score", done.stdout)

    def test_a_hang_inside_the_socketpair_of_windows_is_out_of_ports_and_any_other_is_a_timeout(self):
        stuck = ("import time\nimport unittest\n\n\ndef NAME():\n    time.sleep(120)\n\n\n"
                 "class T(unittest.TestCase):\n    def test_stuck(self):\n        NAME()\n")
        core = str(self.repo / "core")
        for name, status in (("_fallback_socketpair", "no-ports"), ("waits", "timeout")):
            self.write_tests(stuck.replace("NAME", name))
            with patch.object(mut, "__file__", str(TOOL)):
                self.assertEqual(mut.run_tests(core, ["test_calc"], 8)[0], status, name)

    def test_lines_and_limit_and_covered_narrow_the_mutants(self):
        self.write_tests(STRONG)
        self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "all.json")
        self.run_tool("core/agent/calc.py", "test_calc.py", "--lines", "9-10", "--out", "lines.json")
        self.assertEqual({m["line"] for m in self.results("lines.json")}, {10})
        self.run_tool("core/agent/calc.py", "test_calc.py", "--limit", "3", "--out", "limit.json")
        self.assertEqual(len(self.results("limit.json")), 3)
        (self.repo / "cov.json").write_text(json.dumps({"files": {"core\\agent\\calc.py": {"executed_lines": [2, 3]}}}), encoding="utf-8")
        self.run_tool("core/agent/calc.py", "test_calc.py", "--covered", "cov.json", "--out", "cov-out.json")
        self.assertEqual({m["line"] for m in self.results("cov-out.json")}, {2, 3})
        self.assertGreater(len(self.results("all.json")), len(self.results("cov-out.json")))

    def test_a_hanging_mutant_counts_as_caught_not_as_a_survivor(self):
        (self.repo / "core" / "agent" / "calc.py").write_text(
            "def wait(n):\n    while n > 0:\n        n = n - 1\n    return n\n", encoding="utf-8")
        self.write_tests("import sys\nimport unittest\nfrom pathlib import Path\n"
                   "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))\nimport calc\n\n\n"
                   "class T(unittest.TestCase):\n    def test_wait(self):\n        self.assertEqual(calc.wait(3), 0)\n")
        done = self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json", "--timeout", "5", "--lines", "3-3")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("timeout", {m["status"] for m in self.results()})
        self.assertNotIn("survived", {m["status"] for m in self.results()})

    def test_the_control_run_refuses_skipped_or_missing_tests(self):
        self.write_tests("import unittest\nraise unittest.SkipTest('no fastapi here')\n")
        skipped = self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        self.assertNotEqual(skipped.returncode, 0)
        self.assertIn("must pass", skipped.stderr)
        self.assertFalse((self.repo / "r.json").exists())
        self.write_tests("import unittest\n\n\nclass T(unittest.TestCase):\n    @unittest.skip('windows')\n    def test_x(self):\n        pass\n")
        one_skipped = self.run_tool("core/agent/calc.py", "test_calc.py")
        self.assertNotEqual(one_skipped.returncode, 0)
        allowed = self.run_tool("core/agent/calc.py", "test_calc.py", "--allow-skips")
        self.assertNotIn("must pass", allowed.stderr)

    def test_with_jobs_every_control_runs_at_once_and_a_test_that_fails_under_load_stops_the_run(self):
        # the test passes alone and fails when another copy is inside it at the same time (as a test that needs the CPU does)
        busy = self.repo / "busy.lock"
        self.write_tests("import os\nimport time\nimport unittest\n\n\nclass T(unittest.TestCase):\n    def test_alone(self):\n"
                         f"        fd = os.open({str(busy)!r}, os.O_CREAT | os.O_EXCL)\n        time.sleep(2)\n        os.close(fd)\n"
                         f"        os.unlink({str(busy)!r})\n")
        alone = self.run_tool("core/agent/calc.py", "test_calc.py", "--limit", "1", "--out", "one.json", "--jobs", "1")
        self.assertEqual(alone.returncode, 0, alone.stderr)
        self.assertFalse(busy.exists())
        loaded = self.run_tool("core/agent/calc.py", "test_calc.py", "--limit", "1", "--out", "two.json", "--jobs", "2")
        self.assertNotEqual(loaded.returncode, 0, loaded.stdout)
        self.assertIn("must pass", loaded.stderr)
        self.assertIn("fewer --jobs", loaded.stderr)
        controls = [line for line in loaded.stdout.splitlines() if line.startswith("control run")]
        self.assertEqual(sorted(line.split(":")[1].split(",")[0].strip() for line in controls), ["killed", "survived"], controls)
        self.assertFalse((self.repo / "two.json").exists(), "no mutant is run after a failed control")

    def test_a_control_that_fails_in_any_copy_stops_the_run_not_just_the_first(self):
        self.write_tests("import unittest\nfrom pathlib import Path\n\n\nclass T(unittest.TestCase):\n    def test_not_in_the_last_copy(self):\n"
                         "        self.assertNotIn('job2', Path(__file__).as_posix())\n")
        three = self.run_tool("core/agent/calc.py", "test_calc.py", "--limit", "1", "--out", "r.json", "--jobs", "3")
        self.assertNotEqual(three.returncode, 0, three.stdout)
        self.assertIn("must pass", three.stderr)
        self.assertEqual([line.split(":")[1].split(",")[0].strip() for line in three.stdout.splitlines() if line.startswith("control run")],
                         ["survived", "survived", "killed"], three.stdout)
        self.assertFalse((self.repo / "r.json").exists())
        self.assertNotIn("fewer --jobs", self.run_tool("core/agent/calc.py", "test_calc.py", "--jobs", "1").stderr)

    def test_a_test_file_without_tests_is_refused_as_a_control(self):
        self.write_tests("import unittest\n")
        empty = self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        self.assertNotEqual(empty.returncode, 0)
        self.assertIn("must pass", empty.stderr)

    def test_a_failing_control_run_stops_before_any_mutant(self):
        self.write_tests(STRONG.replace("calc.double(4), 8", "calc.double(4), 9"))
        failed = self.run_tool("core/agent/calc.py", "test_calc.py", "--out", "r.json")
        self.assertNotEqual(failed.returncode, 0)
        self.assertFalse((self.repo / "r.json").exists())

    def test_a_control_that_fails_names_the_test_and_shows_its_error(self):
        self.write_tests(STRONG.replace("calc.double(4), 8", "calc.double(4), 9"))
        shown = self.run_tool("core/agent/calc.py", "test_calc.py").stdout
        self.assertIn("    FAILED test_calc.T.test_double", shown)
        self.assertIn("    AssertionError: 8 != 9", shown)

    def test_a_control_that_hangs_is_stopped_after_the_timeout_and_shows_where_it_was(self):
        self.write_tests("import time\nimport unittest\n\n\nclass T(unittest.TestCase):\n"
                         "    def test_stuck(self):\n        time.sleep(120)\n")
        hung = self.run_tool("core/agent/calc.py", "test_calc.py", "--timeout", "10")
        self.assertIn("control run: timeout", hung.stdout)
        self.assertIn("in test_stuck", hung.stdout)
        self.assertIn("must pass", hung.stderr)

    def test_a_target_typed_through_another_name_for_the_repo_is_found(self):
        # on Windows the runner's temp folder has an 8.3 short name (RUNNER~1) that resolves to a different spelling
        alias = self.repo.parent / (self.repo.name + "-alias")
        try:
            alias.symlink_to(self.repo, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("no symlinks here")
        self.addCleanup(alias.unlink)
        self.write_tests(STRONG)
        done = self.run_tool(str(alias / "core" / "agent" / "calc.py"), "test_calc.py", "--out", "r.json", "--limit", "2")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(self.results()), 2)

    def test_names_that_are_not_in_the_repo_are_refused(self):
        self.write_tests(STRONG)
        self.assertIn("core/tests has no test_nope.py", self.run_tool("core/agent/calc.py", "test_nope.py").stderr)
        self.assertIn("not a Python file under core/", self.run_tool("core/agent/other.py", "test_calc.py").stderr)
        self.assertIn("not a Python file under core/", self.run_tool("../elsewhere/calc.py", "test_calc.py").stderr)

    def test_output_and_input_files_must_be_inside_the_current_folder(self):
        self.write_tests(STRONG)
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside, True)
        refused = self.run_tool("core/agent/calc.py", "test_calc.py", "--out", str(outside / "r.json"))
        self.assertIn("must be inside the current folder", refused.stderr)
        self.assertFalse((outside / "r.json").exists())
        (outside / "s.json").write_text('{"mutants": []}', encoding="utf-8")
        self.assertIn("must be inside the current folder",
                      self.run_tool("core/agent/calc.py", "test_calc.py", "--only", str(outside / "s.json")).stderr)

    def test_scratch_copies_are_removed(self):
        self.write_tests(STRONG)
        before = set(Path(tempfile.gettempdir()).glob("buia-mut-*"))
        self.run_tool("core/agent/calc.py", "test_calc.py", "--limit", "2")
        self.assertEqual(set(Path(tempfile.gettempdir()).glob("buia-mut-*")), before)


class TimeoutRetryTests(unittest.TestCase):
    """run_all with a fake test run: the first run of every mutant but one times out, as on a loaded machine."""

    def setUp(self):
        self.repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.repo, True)
        (self.repo / "core" / "agent").mkdir(parents=True)
        (self.repo / "core" / "tests").mkdir()
        (self.repo / "core" / "agent" / "calc.py").write_text(CALC, encoding="utf-8")
        self.calls, self.active, self.alone, self.lock = {}, 0, [], threading.Lock()

    def fake_run(self, core, names, timeout):
        text = (Path(core) / "agent" / "calc.py").read_text(encoding="utf-8")
        if text == CALC:
            return "survived", 3, 0, 1.0, ""
        with self.lock:
            self.calls[text] = self.calls.get(text, 0) + 1
            attempt = self.calls[text]
            self.active += 1
            others = self.active - 1
        time.sleep(0.05)  # long enough for parallel runs to overlap
        with self.lock:
            self.active -= 1
        if "x + 2" in text:  # a real hang: times out every time
            return "timeout", 0, 0, timeout, ""
        if attempt == 1:
            return "timeout", 0, 0, timeout, ""
        self.alone.append(others == 0)
        return "killed", 3, 0, 0.1, ""

    def run_it(self, jobs):
        sources = {"core/agent/calc.py": self.repo / "core" / "agent" / "calc.py"}
        mutants = mut.enumerate_mutants(ast.parse(CALC))
        args = argparse.Namespace(jobs=jobs, timeout=None, allow_skips=False)
        out = self.repo / "r.json"
        shown = io.StringIO()
        with patch.object(mut, "ROOT", self.repo), patch.object(mut, "run_tests", self.fake_run), \
                contextlib.redirect_stdout(shown):
            mut.run_all(args, ["test_calc"], "core/agent/calc.py", sources, mutants, str(out))
        self.progress = [line for line in shown.getvalue().splitlines() if line.startswith("[")]
        return json.loads(out.read_text(encoding="utf-8"))["mutants"], len(mutants)

    def test_a_timeout_under_parallel_jobs_is_tried_again_alone(self):
        found, total = self.run_it(jobs=3)
        self.assertEqual(len(found), total)
        hung = [m for m in found if m["status"] == "timeout"]
        self.assertEqual([m["desc"] for m in hung], ["Mult -> Add"], "only the mutant that always hangs stays a timeout")
        self.assertEqual({m["status"] for m in found if m not in hung}, {"killed"})
        self.assertEqual(sorted(set(self.calls.values())), [2], "every mutant ran twice, the hang too")
        self.assertTrue(self.alone and all(self.alone), "the second run of a mutant overlapped another run")
        self.assertEqual(len(self.progress), 1, "a first timeout is not announced, only the final result")
        self.assertTrue(self.progress[0].endswith("Mult -> Add: timeout"), self.progress)

    def test_the_timeout_of_a_mutant_is_three_times_the_slowest_control_plus_ten(self):
        seconds, timeouts = {"job0": 1.0, "job1": 4.0, "job2": 2.0}, []

        def fake(core, names, timeout):
            if (Path(core) / "agent" / "calc.py").read_text(encoding="utf-8") == CALC:
                return "survived", 3, 0, seconds[Path(core).parent.name], ""
            timeouts.append(timeout)
            return "killed", 3, 0, 0.1, ""

        sources = {"core/agent/calc.py": self.repo / "core" / "agent" / "calc.py"}
        mutants = mut.enumerate_mutants(ast.parse(CALC))
        for given in (None, 7.0):
            timeouts.clear()
            args = argparse.Namespace(jobs=3, timeout=given, allow_skips=False)
            with patch.object(mut, "ROOT", self.repo), patch.object(mut, "run_tests", fake), contextlib.redirect_stdout(io.StringIO()):
                mut.run_all(args, ["test_calc"], "core/agent/calc.py", sources, mutants, None)
            self.assertEqual(set(timeouts), {22.0 if given is None else 7.0})

    def test_one_job_runs_alone_already_and_a_timeout_is_final(self):
        found, total = self.run_it(jobs=1)
        self.assertEqual(len(found), total)
        self.assertEqual({m["status"] for m in found}, {"timeout"})
        self.assertEqual(set(self.calls.values()), {1})


class NoPortTests(unittest.TestCase):
    """run_all with a fake test run in which `Mult -> Add` runs out of ports the first `failures` times it is tried."""

    def setUp(self):
        self.repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.repo, True)
        (self.repo / "core" / "agent").mkdir(parents=True)
        (self.repo / "core" / "tests").mkdir()
        (self.repo / "core" / "agent" / "calc.py").write_text(CALC, encoding="utf-8")

    def run_it(self, jobs, failures):
        tried, waits = [], []

        def fake(core, names, timeout):
            text = (Path(core) / "agent" / "calc.py").read_text(encoding="utf-8")
            if "x + 2" in text:
                tried.append(Path(core).parent.name)
                if len(tried) <= failures:
                    return "no-ports", 3, 0, 1.0, ""
            return ("survived" if text == CALC else "killed"), 3, 0, 0.1, ""

        sources = {"core/agent/calc.py": self.repo / "core" / "agent" / "calc.py"}
        args = argparse.Namespace(jobs=jobs, timeout=None, allow_skips=False)
        out = self.repo / "r.json"
        with patch.object(mut, "ROOT", self.repo), patch.object(mut, "run_tests", fake), patch.object(mut.time, "sleep", waits.append), \
                contextlib.redirect_stdout(io.StringIO()):
            mut.run_all(args, ["test_calc"], "core/agent/calc.py", sources, mut.enumerate_mutants(ast.parse(CALC)), str(out))
        found = json.loads(out.read_text(encoding="utf-8"))["mutants"]
        return next(m["status"] for m in found if m["desc"] == "Mult -> Add"), tried, waits

    def test_it_is_tried_again_alone_after_the_ports_are_free_with_any_number_of_jobs(self):
        for jobs in (1, 3):
            status, tried, waits = self.run_it(jobs, failures=1)
            self.assertEqual((status, len(tried), waits), ("killed", 2, [mut.PORT_WAIT]), jobs)
            self.assertEqual(tried[1], "job0", "the second run is the serial one")

    def test_the_score_is_over_the_mutants_that_were_judged(self):
        results = {n: {"id": n, "line": 1, "kind": "cmp", "desc": "Eq -> NotEq", "status": status}
                   for n, status in enumerate(("killed", "survived", "no-ports"))}
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            mut.report("core/agent/calc.py", results, {}, [])
        self.assertIn("1 survived, 1 not judged (no free port), score 50%", shown.getvalue())

    def test_out_of_ports_twice_stays_not_judged(self):
        status, tried, _ = self.run_it(jobs=1, failures=2)
        self.assertEqual((status, len(tried)), ("no-ports", 2))

    def test_no_wait_when_no_run_was_out_of_ports(self):
        status, tried, waits = self.run_it(jobs=1, failures=0)
        self.assertEqual((status, len(tried), waits), ("killed", 1, []))

    def test_a_result_saved_in_the_middle_of_a_rerun_keeps_the_survivors_not_tried_yet(self):
        mutants = mut.enumerate_mutants(ast.parse(CALC))
        earlier = {m[0]: {"id": m[0], "line": m[1], "kind": m[2], "desc": m[3], "status": "survived"} for m in mutants}
        out, seen = self.repo / "r.json", []

        def fake(core, names, timeout):
            if out.exists():
                seen.append([m["status"] for m in json.loads(out.read_text(encoding="utf-8"))["mutants"]])
            return ("survived" if (Path(core) / "agent" / "calc.py").read_text(encoding="utf-8") == CALC else "killed"), 3, 0, 0.1, ""

        sources = {"core/agent/calc.py": self.repo / "core" / "agent" / "calc.py"}
        args = argparse.Namespace(jobs=1, timeout=None, allow_skips=False)
        with patch.object(mut, "ROOT", self.repo), patch.object(mut, "run_tests", fake), patch.object(mut, "SAVE_EVERY", 1), \
                contextlib.redirect_stdout(io.StringIO()):
            mut.run_all(args, ["test_calc"], "core/agent/calc.py", sources, mutants, str(out), earlier=earlier)
        self.assertEqual(sorted(seen[0]), ["killed"] + ["survived"] * (len(mutants) - 1))


if __name__ == "__main__":
    unittest.main()
