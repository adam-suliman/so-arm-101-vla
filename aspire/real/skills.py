"""Evolvable SO-101 search programs. The NVIDIA executor only sees numeric data and a proposal API."""

import ast
import hashlib
from stand import a, np, read, RUNS, save
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor

LIBRARY = RUNS / "skills"
BASELINE = """s = sense()
if s['target']:
    choose('already', -1)
elif s['ik']:
    choose('pick', -1)
elif s['hint']:
    choose('reframe', -1)
elif s['more']:
    best = 99
    for v in views():
        if v['id'] < best:
            best = v['id']
    choose('scan', best)
else:
    choose('wait', -1)
"""
FIELDS = {
    "pose",
    "ik",
    "target",
    "hint",
    "more",
    "x",
    "y",
    "turn",
    "reframes",
    "pan",
    "tilt",
    "visible",
    "rejected",
    "elbow",
    "elbow_error",
    "elbow_load",
}
VIEW_FIELDS = {"id", "pan", "tilt", "x", "y", "travel", "elbow"}
ACTIONS = {"pick", "already", "reframe", "scan", "wait", "stop"}


def digest(code):
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def check_code(code):
    """Finite subset: no attributes, strings as data, recursion or open-ended iteration."""
    if not isinstance(code, str) or not 1 <= len(code) <= 3200:
        raise ValueError("program length")
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))
    if len(nodes) > 480:
        raise ValueError("program too long")
    parents = {child: n for n in nodes for child in ast.iter_child_nodes(n)}
    allowed = (
        ast.Module,
        ast.Assign,
        ast.If,
        ast.For,
        ast.Compare,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Store,
        ast.Constant,
        ast.Subscript,
        ast.Expr,
        ast.UnaryOp,
        ast.USub,
        ast.UAdd,
        ast.Not,
        ast.BoolOp,
        ast.And,
        ast.Or,
        ast.BinOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Mod,
        ast.Eq,
        ast.NotEq,
        ast.Gt,
        ast.GtE,
        ast.Lt,
        ast.LtE,
        ast.IfExp,
        ast.Continue,
        ast.Break,
        ast.Pass,
    )
    loops = [n for n in nodes if isinstance(n, ast.For)]
    if len(loops) > 3:
        raise ValueError("at most three passes")
    for n in nodes:
        p = parents.get(n)
        if not isinstance(n, allowed):
            raise ValueError("unsupported syntax: " + type(n).__name__)
        if isinstance(n, ast.Assign):
            if len(n.targets) != 1 or not isinstance(n.targets[0], ast.Name):
                raise ValueError("single variable assignment only")
        if isinstance(n, ast.For):
            if (
                not isinstance(n.target, ast.Name)
                or n.target.id != "v"
                or not isinstance(n.iter, ast.Call)
                or not isinstance(n.iter.func, ast.Name)
                or n.iter.func.id != "views"
                or any(c is not n and isinstance(c, ast.For) for c in ast.walk(n))
            ):
                raise ValueError("only for v in views(), no nesting")
        if isinstance(n, ast.Name):
            if (
                n.id.startswith("_")
                or n.id in ("sense", "views", "choose", "abs", "min", "max")
                and not (isinstance(p, ast.Call) and p.func is n)
            ):
                raise ValueError("reserved name")
            if (
                n.id in ("s", "v")
                and isinstance(n.ctx, ast.Load)
                and not (isinstance(p, ast.Subscript) and p.value is n)
            ):
                raise ValueError("s and v are records only")
            if n.id == "v" and isinstance(n.ctx, ast.Store) and not isinstance(p, ast.For):
                raise ValueError("v is read-only")
            if (
                n.id == "s"
                and isinstance(n.ctx, ast.Store)
                and not (
                    isinstance(p, ast.Assign)
                    and isinstance(p.value, ast.Call)
                    and getattr(p.value.func, "id", None) == "sense"
                )
            ):
                raise ValueError("use s = sense()")
        if isinstance(n, ast.Subscript):
            if not (
                isinstance(n.value, ast.Name)
                and isinstance(n.slice, ast.Constant)
                and n.slice.value in {"s": FIELDS, "v": VIEW_FIELDS}.get(n.value.id, set())
            ):
                raise ValueError("unknown record field")
        if isinstance(n, ast.Call):
            f = getattr(n.func, "id", "")
            if f not in ("sense", "views", "choose", "abs", "min", "max") or n.keywords:
                raise ValueError("unknown function")
            if f == "sense" and (n.args or not isinstance(p, ast.Assign) or p.targets[0].id != "s"):
                raise ValueError("use s = sense()")
            if f == "views" and (n.args or not isinstance(p, ast.For) or p.iter is not n):
                raise ValueError("views() only in for")
            if f == "choose" and not (
                isinstance(p, ast.Expr)
                and len(n.args) == 2
                and isinstance(n.args[0], ast.Constant)
                and n.args[0].value in ACTIONS
            ):
                raise ValueError("choose(literal_action, view_id)")
        if isinstance(n, ast.Constant):
            if isinstance(n.value, str):
                if not (
                    isinstance(p, ast.Subscript)
                    or isinstance(p, ast.Call)
                    and getattr(p.func, "id", None) == "choose"
                    and p.args[0] is n
                ):
                    raise ValueError("no string expressions")
            elif type(n.value) not in (bool, int, float) or not abs(n.value) <= 1e9:
                raise ValueError("invalid numeric literal")
            elif type(n.value) in (int, bool):
                # Keep arithmetic bounded even after repeated squaring in a for loop.
                n.value = float(n.value)
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            n.left = ast.BinOp(ast.Constant(1.0), ast.Mult(), n.left)
    # Keep comparisons usable as flags without allowing arbitrary-precision repeated squaring.
    return ast.unparse(tree)


def allowed(s):
    if s["target"]:
        return ["already"]
    if s["ik"]:
        return ["pick"]
    return (["reframe"] if s["hint"] else []) + (["scan"] if s["more"] else []) or ["wait"]


class Skill:
    def __init__(self, name, code, lesson=""):
        self.name, self.code, self.lesson = name, code, lesson
        self.source = check_code(code)
        self.sha = digest(code)
        registry = ToolRegistry(
            shared_public_names=("sense", "views", "choose"), public_extension_allowlist=()
        )
        for tool in (self.sense, self.views, self.choose):
            registry.register(
                tool, layer="shared_high_level", capability="so101_search", public=True
            )
        self.executor = ProgramExecutor(registry)

    def sense(self):
        return self.state

    def views(self):
        return self.rows

    def choose(self, action, view):
        if type(view) not in (float, int) or view != int(view):
            raise ValueError("view must be an integer")
        self.outputs.append((action, int(view)))

    def propose(self, state, views):
        if set(state) != FIELDS or len(views) > 18 or any(set(v) != VIEW_FIELDS for v in views):
            raise ValueError("invalid skill input")
        self.state = {k: float(v) for k, v in state.items()}
        self.rows = [{k: float(v) for k, v in row.items()} for row in views]
        self.outputs = []
        result = self.executor.execute_program(self.source)
        if not result.ok or len(self.outputs) != 1:
            raise ValueError(str(result.error or "must call choose exactly once")[:350])
        action, view = self.outputs[0]
        if action == "stop" and allowed(state) == ["wait"]:
            action = "wait"  # Archived codes used stop to denote an empty offline menu.
        if action not in allowed(state) or (
            view not in [r["id"] for r in views] if action == "scan" else view != -1
        ):
            raise ValueError(f"illegal proposal: {action}, {view}")
        return dict(name=self.name, sha256=self.sha, action=action, view=view, lesson=self.lesson)

    def record(self):
        return dict(name=self.name, code=self.code, lesson=self.lesson, sha256=self.sha)


def champion(area, folder=None, library=LIBRARY):
    if area not in ("mat", "visible"):
        raise ValueError("unknown workcell area")
    path = library / (area + ".json")
    if not path.is_file():
        return None
    ref = read(path)
    sha = ref["sha256"]
    if not isinstance(sha, str) or len(sha) != 64 or set(sha) - set("0123456789abcdef"):
        raise ValueError("invalid skill reference")
    data = read(library / "programs" / (sha + ".json"))
    if (
        digest(data["code"]) != sha
        or data["sha256"] != sha
        or ref["area"] != area
        or ref["validated"] is not True
    ):
        raise ValueError("unverified skill")
    if folder:
        save(folder / "skill.json", dict(program=data, selection=ref))
    return Skill(data["name"], data["code"], data["lesson"])


def current_skill(area, folder, library):
    """A clean checkout offers the same reference program as the recorded run."""
    skill = champion(area, folder, library)
    if skill is not None:
        return skill
    skill = Skill("reference", BASELINE)
    save(
        folder / "skill.json",
        dict(program=skill.record(), selection=dict(area=area, source="built-in")),
    )
    return skill


def features(m, queue, q):
    rows = []
    for i, pose in queue.items():
        x, y = a.ground(m, pose, a.CAM, [[193, 240]], a.TABLE + 0.019)[0]
        pan, tilt = np.rad2deg(pose[:2])
        rows.append(
            dict(
                id=i,
                pan=round(float(pan)),
                tilt=round(float(tilt)),
                x=round(x * 1000),
                y=round(y * 1000),
                elbow=round(float(a.act(pose)[2]), 3),
                travel=round(float(max(abs(np.rad2deg(pose[:4] - q[:4])))), 1),
            )
        )
    return rows


def inputs(
    area, q, point, turn, reframes, pose, ik, target, hint, more, rejected=False, *, feedback=None
):
    x, y = (0, 0) if point is None else np.array(point) * 1000
    pan, tilt = np.rad2deg(q[:2])
    elbow = float(a.act(q)[2])
    measured, load = (elbow, 0.0) if feedback is None else feedback
    return dict(
        pose=bool(pose),
        ik=bool(ik),
        target=bool(target),
        hint=bool(hint),
        more=bool(more),
        elbow=round(elbow, 3),
        elbow_error=round(float(measured - elbow), 4),
        elbow_load=float(load),
        x=round(float(x)),
        y=round(float(y)),
        turn=turn,
        reframes=reframes,
        pan=round(float(pan), 1),
        tilt=round(float(tilt), 1),
        visible=area == "visible",
        rejected=bool(rejected),
    )


def payload(skill, state, rows, fallback):
    # Legacy programs may abstain. Only the controller resolves an exhausted search.
    options = [key for key in allowed(state) if key != "wait"]
    result = dict(phase="search", search=state, allowed=options, views=rows)
    if fallback in options:
        result["baseline"] = fallback
    if skill:
        try:
            proposal = skill.propose(state, rows)
            if proposal["action"] in options:
                result["skill"] = proposal
                result["allowed"].append("skill")
        except ValueError as exc:
            result["skill_error"] = str(exc)[:250]
    return result
