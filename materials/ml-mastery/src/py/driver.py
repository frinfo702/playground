"""Runs one cell: setup, then the learner's code, then the tests, each in the same fresh namespace."""
import linecache
import sys
import traceback

sys.path.insert(0, ".")


def _tb():
    et, ev, tb = sys.exc_info()
    if tb.tb_next:  # drop the driver's own frame
        tb = tb.tb_next
    return "".join(traceback.format_exception(et, ev, tb))


def _run(setup, code, tests):
    g = {"__name__": "__main__"}
    for name, src in (("<setup>", setup), ("<cell>", code)):
        linecache.cache[name] = (len(src), None, src.splitlines(True), name)  # so tracebacks show source lines
        try:
            exec(compile(src, name, "exec"), g)
        except BaseException:
            return ["error", _tb()]
    if not tests.strip():
        return ["ok", ""]
    linecache.cache["<tests>"] = (len(tests), None, tests.splitlines(True), "<tests>")
    try:
        exec(compile(tests, "<tests>", "exec"), g)
    except AssertionError as e:
        return ["fail", str(e) or _tb()]
    except BaseException:
        return ["fail", _tb()]
    return ["pass", ""]
