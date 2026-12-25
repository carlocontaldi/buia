r"""Mutation testing for one module of buia: change one thing at a time in a scratch copy of the repo and check that the tests notice.
Run it from anywhere inside the repo, in an environment that has the agent's requirements (fastapi, httpx):
    python tools/mut_module.py core/agent/auth.py test_auth.py,test_video_api.py --jobs 4 --out auth.json
A mutant is KILLED when a test fails or errors, TIMEOUT when the tests hang (counted as killed; a mutant that times out while
--jobs run in parallel is tried once more alone, because a loaded machine can be slow), SURVIVED when every test
still passes: that is a line the tests do not pin down (or an equivalent change, such as a timeout value).
NO-PORTS is not a verdict: the tests found no free port (WinError 10048, or a hang in the socketpair Windows builds on two
loopback connections). Such a mutant is tried once more alone after the ports are free again; if it fails the same way it is left
out of the score. Only an error that names the port is recognised.
The unmutated copies run first, all at once (with --jobs N that is N copies, as many as will run the mutants) and every one
must pass with at least one test run and none skipped (--allow-skips for the tests that skip on your OS): a missing package
would make every mutant "survive", and a test that only fails under that load would make every mutant "killed". A control run that
fails names the test and shows its error; one that hangs shows every thread's stack.
Options:
  --lines A-B       only mutate lines A to B          --limit N       stop after N mutants
  --covered FILE    coverage.py JSON (`coverage json`) or a JSON list of line numbers: skip lines no test runs
  --only FILE       rerun what an earlier --out file did not record as killed (ignores --lines and --covered); the score and
                    --out cover the whole earlier run. A mutant is found again while its statement and the names of the
                    functions and classes around it are unchanged; the others are counted as not found
  --jobs N          mutants run in parallel, one scratch copy each
  --timeout S       per mutant (default 3x the control run + 10) and, when given, per control run (default 900)
  --out FILE        JSON result, rewritten every 25 mutants (relative to the current folder)
Kinds: cmp (== != < <= > >= is in), bool (and/or), not (drop `not`), bin (+ - * / // % ** << >> & |), int+ / int- (a number
plus or minus one), boolc (True/False), ret (return value -> None). Annotations are left alone (Python 3.14 does not evaluate
them, 3.13 does, so the score would depend on the interpreter); this includes annotations a framework reads, such as the
fields of a pydantic model. The target and the test files must exist in the repo."""
import argparse
import ast
import copy
import faulthandler
import hashlib
import json
import os
import queue
import shutil
# runs this same script and the repo's tests in a scratch copy
import subprocess  # nosec B404
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_FOLDERS = {".git", "__pycache__", "node_modules", "sdcpp", "sdmodels", "chats", "generated", "memory", "inputs"}
SAVE_EVERY = 25
CONTROL_TIMEOUT = 900  # seconds an unmutated copy may take before it counts as hung
STACK_LINES = 150
PORT_WAIT = 120  # seconds Windows keeps the port of a closed connection (TIME_WAIT) before it can be used again

CMP = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE, ast.GtE: ast.Lt,
       ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In}
BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.Div: ast.Mult, ast.FloorDiv: ast.Mult,
       ast.Mod: ast.Mult, ast.Pow: ast.Mult, ast.LShift: ast.RShift, ast.RShift: ast.LShift,
       ast.BitAnd: ast.BitOr, ast.BitOr: ast.BitAnd}


def is_text(node):
    return isinstance(node, ast.JoinedStr) or (isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)))


def changes(node):
    """The changes to try on one node: (kind, description, apply, undo); apply/undo edit the node in place."""
    out = []
    if isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            if type(op) in CMP:
                old, new = node.ops[i], CMP[type(op)]()
                out.append(("cmp", f"{type(old).__name__} -> {type(new).__name__}",
                            lambda n=node, i=i, v=new: n.ops.__setitem__(i, v),
                            lambda n=node, i=i, v=old: n.ops.__setitem__(i, v)))
    elif isinstance(node, ast.BoolOp):
        old, new = node.op, (ast.Or() if isinstance(node.op, ast.And) else ast.And())
        out.append(("bool", f"{type(old).__name__} -> {type(new).__name__}",
                    lambda n=node, v=new: setattr(n, "op", v), lambda n=node, v=old: setattr(n, "op", v)))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        out.append(("not", "drop not (not x -> not not x)",
                    lambda n=node: setattr(n, "operand", ast.UnaryOp(op=ast.Not(), operand=n.operand)),
                    lambda n=node, v=node.operand: setattr(n, "operand", v)))
    elif isinstance(node, ast.BinOp) and type(node.op) in BIN and not is_text(node.left) and not is_text(node.right):
        old, new = node.op, BIN[type(node.op)]()
        out.append(("bin", f"{type(old).__name__} -> {type(new).__name__}",
                    lambda n=node, v=new: setattr(n, "op", v), lambda n=node, v=old: setattr(n, "op", v)))
    elif isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        for kind, delta in (("int+", 1), ("int-", -1)):
            out.append((kind, f"{node.value} -> {node.value + delta}",
                        lambda n=node, v=node.value + delta: setattr(n, "value", v),
                        lambda n=node, v=node.value: setattr(n, "value", v)))
    elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
        out.append(("boolc", f"{node.value} -> {not node.value}",
                    lambda n=node, v=not node.value: setattr(n, "value", v),
                    lambda n=node, v=node.value: setattr(n, "value", v)))
    elif isinstance(node, ast.Return) and node.value is not None and not (
            isinstance(node.value, ast.Constant) and node.value.value is None):
        old = node.value
        out.append(("ret", "return value -> None",
                    lambda n=node: setattr(n, "value", ast.Constant(value=None)), lambda n=node, v=old: setattr(n, "value", v)))
    return out


def annotation_nodes(tree):
    """The id() of every node inside an annotation (parameters, return types, `x: T = ...`). Python 3.14 no longer
    evaluates them when a `def` runs, 3.13 does, so a change there would be killed or survive depending on the
    interpreter and not on the tests."""
    inside = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)):
            note = node.annotation
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            note = node.returns
        else:
            continue
        if note is not None:
            inside.update(id(n) for n in ast.walk(note))
    return inside


def enumerate_mutants(tree):
    """Every change of the tree as (id, line, kind, description, apply, undo). The id is the node's position in ast.walk."""
    result = []
    skip = annotation_nodes(tree)
    for index, node in enumerate(ast.walk(tree)):
        if id(node) in skip:
            continue
        for n, (kind, desc, apply, undo) in enumerate(changes(node)):
            result.append((f"{index}:{kind}:{n}", getattr(node, "lineno", 0), kind, desc, apply, undo))
    return result


def header(statement):
    """The statement's own code, as ast.unparse writes it, without the statements nested in it."""
    bare = copy.copy(statement)
    for field in ("body", "orelse", "finalbody", "handlers", "cases"):
        if isinstance(getattr(bare, field, None), list):
            setattr(bare, field, [])
    return ast.unparse(bare)


def mutant_keys(tree, mutants):
    """{id: key}: what finds a mutant again in an edited source, where its id (a position in ast.walk) has moved. A key holds
    the change, the functions and classes around it, its statement and which one it is among identical ones, in source order."""
    nodes = list(ast.walk(tree))
    where = {}

    def visit(node, scope, statement):
        if isinstance(node, (ast.stmt, ast.excepthandler, ast.match_case)):
            statement = node
        where[id(node)] = (scope, statement)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = f"{scope}.{node.name}"
        for child in ast.iter_child_nodes(node):
            visit(child, scope, statement)

    visit(tree, "", None)
    same = {}
    for mid, _, kind, desc, *_ in mutants:
        node = nodes[int(mid.split(":")[0])]
        scope, statement = where[id(node)]
        place = (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)
        same.setdefault((scope, header(statement), kind, desc), []).append((place, mid))
    keys = {}
    for what, group in same.items():
        for n, (_, mid) in enumerate(sorted(group)):
            keys[mid] = hashlib.sha256(json.dumps([*what, n, len(group)]).encode()).hexdigest()[:16]
    return keys


def match_earlier(entries, mutants, keys):
    """The entries of an earlier --out file placed on today's mutants ({id: entry}), and those with no mutant left."""
    by_key = {keys[m[0]]: m for m in mutants}
    by_id = {m[0]: m for m in mutants}
    found, gone = {}, []
    for entry in entries:
        if "key" in entry:
            m = by_key.get(entry["key"])
        else:  # a file without keys: its id is trusted only if it still is the same change on the same line
            m = by_id.get(entry["id"])
            if m is not None and m[1:4] != (entry["line"], entry["kind"], entry["desc"]):
                m = None
        if m is None:
            gone.append(entry)
        else:
            found[m[0]] = dict(entry, id=m[0], line=m[1], key=keys[m[0]])
    return found, gone


def gone_note(gone, earlier):
    survivors = [m for m in gone if m["status"] != "killed"]
    lines = ", ".join(str(n) for n in sorted({m["line"] for m in survivors}))
    return (f"not found in the source any more: {len(gone)} of {len(gone) + len(earlier)} mutants of the earlier run (the source "
            f"changed there), {len(survivors)} of them survivors" + (f" (old lines {lines})" if survivors else "")
            + "; judge the new code with --lines")


def line_range(text):
    try:
        a, b = text.split("-")
        return int(a), int(b)
    except ValueError:
        sys.exit(f"--lines wants A-B (two line numbers), got {text!r}")


def under_cwd(name, what):
    """A file named on the command line, which must be inside the current folder."""
    base = os.path.realpath(os.getcwd())
    path = os.path.realpath(name)
    if path.startswith(base + os.sep):
        return path
    raise SystemExit(f"{what} {name!r} must be inside the current folder")


def covered_lines(path, target_rel):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return {int(n) for n in data}
    for name, info in data.get("files", {}).items():
        if name.replace("\\", "/").endswith(target_rel.replace("\\", "/")):
            return set(info["executed_lines"])
    raise SystemExit(f"{path} has no entry for {target_rel}")


def copy_repo(dest):
    def ignore(folder, names):
        # a virtual environment inside the repo (it has a pyvenv.cfg) can be hundreds of MB, and every job gets a copy
        return [n for n in names if n in SKIP_FOLDERS or n.endswith(".pyc") or os.path.isfile(os.path.join(folder, n, "pyvenv.cfg"))]
    shutil.copytree(ROOT, dest, ignore=ignore)


def run_tests(core, names, timeout):
    """Run the test modules in a fresh interpreter inside one scratch copy: (status, tests run, skipped, seconds, why).
    why: the failing test and the end of its traceback, or the threads' stacks of a run that hung."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, str(Path(core).parent / "tools" / Path(__file__).name), "--run-driver", str(max(timeout - 30, timeout * 0.6)), *names]
    start = time.time()
    try:
        # cmd is this interpreter, this script and test module names read from core/tests; env is this process's own
        done = subprocess.run(  # nosec B603  # nosemgrep: dangerous-subprocess-use-audit
            cmd, cwd=core, env=env, capture_output=True, text=True, timeout=timeout, check=False)  # nosemgrep: dangerous-subprocess-use-tainted-env-args
    except subprocess.TimeoutExpired as e:
        # bytes on POSIX, text on Windows
        err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else e.stderr or ""
        return ("no-ports" if out_of_ports(err) else "timeout"), 0, 0, time.time() - start, stacks(err)
    ran = skipped = 0
    why = []
    lines = done.stdout.splitlines()
    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) == 3 and parts[0] == "DRIVER" and parts[1].isdigit() and parts[2].isdigit():
            ran, skipped = int(parts[1]), int(parts[2])
            why = lines[i + 1:]
    why = "\n".join(why)
    status = "survived" if done.returncode == 0 else "no-ports" if out_of_ports(why) else "killed"
    return status, ran, skipped, time.time() - start, why


def out_of_ports(text):
    """Whether a run failed or hung for lack of a free port, which says nothing about the code. connect() then fails with
    WinError 10048; where asyncio makes a socketpair out of two loopback connections (Windows), it hangs in accept() instead."""
    return "WinError 10048" in text or "_fallback_socketpair" in text


def stacks(text):
    """The stacks the driver dumped shortly before it was stopped."""
    start = text.rfind("Timeout (")
    return "\n".join(text[max(start, 0):].splitlines()[:STACK_LINES])


def run_controls(copies, names, timeout):
    """The unmutated copies run at the same time: what run_tests returns for each. With --jobs N the mutants run N at a
    time, so the control does too, and a test that only fails under that load stops the run here instead of counting as a kill."""
    found = [("error", 0, 0, 0.0, "")] * len(copies)

    def one(n):
        found[n] = run_tests(os.path.join(copies[n], "core"), names, timeout)

    threads = [threading.Thread(target=one, args=(n,)) for n in range(len(copies))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return found


def driver(names, dump_after=0):
    """Inside the scratch copy: run the named test modules, stop at the first failure, print `DRIVER <ran> <skipped>` and then
    what failed. A run still going after dump_after seconds writes every thread's stack to stderr."""
    if dump_after:
        faulthandler.dump_traceback_later(dump_after)
    sys.path.insert(0, "tests")
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        result = unittest.TextTestRunner(stream=devnull, failfast=True).run(suite)
    print(f"DRIVER {result.testsRun} {len(result.skipped)}")
    for test, trace in result.errors + result.failures:
        print(f"FAILED {test.id()}")
        print("\n".join(trace.strip().splitlines()[-12:]))
    sys.stdout.flush()  # a thread that keeps the process alive must not take this with it
    return 0 if result.wasSuccessful() else 1


def save(path, target_rel, tests, done):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"target": target_rel, "tests": tests, "mutants": sorted(done.values(), key=lambda m: (m["line"], m["id"]))},
                  f, indent=1)
    os.replace(tmp, path)


def report(target_rel, results, rerun, gone):
    """The score of results; rerun is what this run tried again of an earlier one (empty without --only)."""
    counts = {}
    for m in results.values():
        counts[m["status"]] = counts.get(m["status"], 0) + 1
    total, unjudged = len(results), counts.get("no-ports", 0)
    caught = counts.get("killed", 0) + counts.get("timeout", 0)
    print()
    if rerun:
        print(f"rerun: {sum(m['status'] in ('killed', 'timeout') for m in rerun.values())} of {len(rerun)} now caught")
    print(f"{target_rel}: {total} mutants, {caught} caught ({counts.get('killed', 0)} killed, {counts.get('timeout', 0)} timeout), "
          f"{counts.get('survived', 0)} survived" + (f", {unjudged} not judged (no free port)" if unjudged else "")
          + (f", score {100 * caught // (total - unjudged)}%" if total > unjudged else ""))
    for m in sorted(results.values(), key=lambda m: (m["line"], m["id"])):
        if m["status"] != "killed":
            print(f"  line {m['line']:>5} [{m['kind']}] {m['desc']}  ({m['status']})")
    if gone:
        print(gone_note(gone, results))


def find_in_repo(args):
    """The sources under core/, the target's path in the repo and the names of the test modules."""
    # The target and the test files are looked up in the repo itself: what is used is what was found there, not the typed text.
    sources = {p.relative_to(ROOT).as_posix(): p for p in ROOT.joinpath("core").rglob("*.py")}
    wanted = Path(os.path.relpath(os.path.realpath(args.target), ROOT)).as_posix()
    target_rel = next((known for known in sources if known == wanted), None)
    if target_rel is None:
        sys.exit(f"{args.target}: not a Python file under core/ in this repo")
    available = {p.name: p.stem for p in ROOT.joinpath("core", "tests").glob("test_*.py")}
    names = []
    for item in args.tests.split(","):
        item = Path(item.strip()).name
        item = item if item.endswith(".py") else item + ".py"
        if item not in available:
            sys.exit(f"core/tests has no {item}")
        names.append(available[item])
    return sources, target_rel, names


def select_mutants(args, sources, target_rel):
    """The mutants to try, narrowed by --only, --lines, --covered and --limit; with --only also the earlier results by id
    and the earlier entries whose mutant is gone."""
    tree = ast.parse(sources[target_rel].read_text(encoding="utf-8"))
    mutants = enumerate_mutants(tree)
    earlier, gone = {}, []
    if args.only:
        with open(under_cwd(args.only, "--only"), encoding="utf-8") as f:
            earlier, gone = match_earlier(json.load(f)["mutants"], mutants, mutant_keys(tree, mutants))
        mutants = [m for m in mutants if m[0] in earlier and earlier[m[0]]["status"] != "killed"]
    else:
        if args.lines:
            lo, hi = line_range(args.lines)
            mutants = [m for m in mutants if lo <= m[1] <= hi]
        if args.covered:
            lines = covered_lines(under_cwd(args.covered, "--covered"), target_rel)
            mutants = [m for m in mutants if m[1] in lines]
    if args.limit:
        mutants = mutants[:args.limit]
    if not mutants:
        sys.exit("no mutants selected" + (f"\n{gone_note(gone, earlier)}" if gone else ""))
    return mutants, earlier, gone


def run_all(args, names, target_rel, sources, mutants, out, earlier=None, gone=()):
    """Check the control run, then try every mutant in scratch copies of the repo and report."""
    scratch = tempfile.mkdtemp(prefix="buia-mut-")
    try:
        copies = []
        for n in range(max(1, args.jobs)):
            dest = os.path.join(scratch, f"job{n}")
            copy_repo(dest)
            copies.append(dest)
        controls = run_controls(copies, names, args.timeout or CONTROL_TIMEOUT)
        for n, (status, ran, skipped, seconds, why) in enumerate(controls):
            label = f" {n + 1}/{len(controls)}" if len(controls) > 1 else ""
            print(f"control run{label}: {status}, {ran} tests, {skipped} skipped, {seconds:.1f} s")
            for line in why.splitlines():
                print(f"    {line}")
        sys.stdout.flush()
        if any(status != "survived" or ran == 0 or (skipped and not args.allow_skips) for status, ran, skipped, _, _ in controls):
            sys.exit("the unmutated copy must pass with at least one test run and none skipped (--allow-skips); "
                     "install the agent requirements (fastapi, httpx) and check the test names"
                     + ("; with --jobs, the copies run at once, so a test that fails only under that load has to be fixed "
                        "(or use fewer --jobs) before the mutants can be judged" if len(controls) > 1 else ""))
        timeout = args.timeout or 3 * max(c[3] for c in controls) + 10  # the slowest copy: the mutants run under the same load

        todo = queue.Queue()
        for m in mutants:
            todo.put(m)
        done, lock, starved = {}, threading.Lock(), threading.Event()
        earlier = earlier or {}  # kept in every save: what this run has not tried yet stays as it was
        tree = ast.parse(sources[target_rel].read_text(encoding="utf-8"))
        keys = mutant_keys(tree, enumerate_mutants(tree))

        def worker(copy, source, retry):
            core = os.path.join(copy, "core")
            target = os.path.join(copy, *target_rel.split("/"))
            local = ast.parse(sources[target_rel].read_text(encoding="utf-8"))
            by_id = {m[0]: m for m in enumerate_mutants(local)}
            while True:
                try:
                    mid = source.get_nowait()[0]
                except queue.Empty:
                    return
                _, line, kind, desc, apply, undo = by_id[mid]
                apply()
                Path(target).write_text(ast.unparse(local) + "\n", encoding="utf-8")
                undo()
                state, _, _, took, _ = run_tests(core, names, timeout)
                if retry is not None and (state == "no-ports" or (state == "timeout" and len(copies) > 1)):
                    if state == "no-ports":
                        starved.set()
                    retry.put(by_id[mid])  # judged after the other runs, alone
                    continue
                with lock:
                    done[mid] = {"id": mid, "key": keys[mid], "line": line, "kind": kind, "desc": desc, "status": state,
                                 "seconds": round(took, 1)}
                    count = len(done)
                    if state != "killed":
                        print(f"[{count}/{len(mutants)}] line {line} [{kind}] {desc}: {state}", flush=True)
                    if count % SAVE_EVERY == 0:
                        save(out, target_rel, names, {**earlier, **done})

        again = queue.Queue()
        threads = [threading.Thread(target=worker, args=(c, todo, again)) for c in copies]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if starved.is_set():
            print(f"some runs found no free port: waiting {PORT_WAIT} s before trying them again", flush=True)
            time.sleep(PORT_WAIT)  # nosemgrep: arbitrary-sleep  # the wait is the point: the ports come back only with time
        worker(copies[0], again, None)
        results = {**earlier, **done}
        save(out, target_rel, names, results)
        report(target_rel, results, done if earlier else {}, gone)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--run-driver":
        return driver(sys.argv[3:], float(sys.argv[2]))
    ap = argparse.ArgumentParser(description="Mutation testing for one module of buia (see the top of this file).")
    ap.add_argument("target", help="the module to mutate, e.g. core/agent/auth.py")
    ap.add_argument("tests", help="comma-separated test files of core/tests, e.g. test_auth.py,test_video_api.py")
    ap.add_argument("--lines")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--covered")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=float)
    ap.add_argument("--out")
    ap.add_argument("--allow-skips", action="store_true")
    args = ap.parse_args()

    sources, target_rel, names = find_in_repo(args)
    out = under_cwd(args.out, "--out") if args.out else None

    mutants, earlier, gone = select_mutants(args, sources, target_rel)

    run_all(args, names, target_rel, sources, mutants, out, earlier, gone)
    return 0


if __name__ == "__main__":
    sys.exit(main())
