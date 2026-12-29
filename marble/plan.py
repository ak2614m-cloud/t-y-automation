"""The finished plan the renderer draws. planner.py makes it once; Windows render workers (separate processes, no fork) load the saved copy."""
import ast, os, pickle, types

def save_plan(path):
    """Write the planner's data for the worker processes. Functions and modules are left out: workers rebuild those from the source."""
    import sys
    out = {}
    for k, v in vars(sys.modules["marble.planner"]).items():
        if k.startswith("__") or callable(v) or isinstance(v, types.ModuleType): continue
        try: pickle.dumps(v); out[k] = v
        except Exception: pass                          # nothing the drawing code needs is unpicklable (checked by the first frame a worker draws)
    with open(path, "wb") as f: pickle.dump(out, f, pickle.HIGHEST_PROTOCOL)

_SAVED = os.environ.get("MARBLE_PLAN")
if not _SAVED:
    from .planner import *
else:
    with open(_SAVED, "rb") as _f: globals().update(pickle.load(_f))
    for _name in ("audio.py", "planner.py"):            # their imports and functions only: the analysis and planning are not run again
        _path = os.path.join(os.path.dirname(__file__), _name)
        with open(_path, encoding="utf-8") as _f: _tree = ast.parse(_f.read())
        _tree.body = [n for n in _tree.body if isinstance(n, (ast.FunctionDef, ast.Import))
                      or (isinstance(n, ast.ImportFrom) and n.level == 0)]
        exec(compile(_tree, _path, "exec"), globals())
