"""Process-local Codex settings. No device, policy or simulation imports."""

import json
import shutil
import subprocess


PRESETS = {
    "sol": dict(model="gpt-6.2-sol", effort="low", service_tier="ultrafast"),
    "astra": dict(model="gpt-6.3-astra", effort="max", service_tier="priority"),
}
STAGES = ("decision", "review", "evolve")
SETTINGS_ENV = "ASPIRE_CODEX_SETTINGS"
SPEEDS = {
    "standard": "default",
    "default": "default",
    "fast": "priority",
    "priority": "priority",
    "ultrafast": "ultrafast",
}
SPEED_LABELS = {"default": "Standard", "priority": "Fast", "ultrafast": "Ultrafast"}
EXTRA = ("verbosity", "reasoning_summary")


def catalog():
    """Use the signed-in CLI's visible models, never a bundled list of entitlements."""
    cli = shutil.which("codex.exe")
    if not cli:
        raise ValueError("Не найден Codex CLI")
    try:
        proc = subprocess.run(
            [cli, "debug", "models"],
            capture_output=True,
            check=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        models = json.loads(proc.stdout)["models"]
        result = {}
        for m in models:
            if m.get("visibility") != "list" or "image" not in m.get("input_modalities", []):
                continue
            tiers = ["default"] + [
                s["id"] for s in m.get("service_tiers", []) if s["id"] in ("priority", "ultrafast")
            ]
            result[m["slug"]] = dict(
                efforts=[v["effort"] for v in m["supported_reasoning_levels"]],
                default=m["default_reasoning_level"],
                tiers=tiers,
                verbosity=m.get("support_verbosity", False),
            )
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(
            "Не удалось прочитать каталог Codex. Проверьте codex debug models"
        ) from exc
    if not result:
        raise ValueError("В каталоге Codex нет доступных моделей с изображениями")
    return result


def list_models(models):
    print("Codex · модели с изображениями · без запросов к модели и устройствам")
    for name, spec in models.items():
        aliases = [k for k, v in PRESETS.items() if v["model"] == name]
        title = name + (" (" + aliases[0] + ")" if aliases else "")
        print(
            f"{title:24}  {' '.join(spec['efforts']):43}  "
            + " ".join(SPEED_LABELS[t].lower() for t in spec["tiers"])
        )


def label(p):
    name = {"gpt-6.2-sol": "Sol 6.2", "gpt-6.3-astra": "Astra 6.3"}.get(p["model"], p["model"])
    fields = [name, p["effort"], SPEED_LABELS[p["service_tier"]]]
    fields.extend(f"{k}={p[k]}" for k in EXTRA if k in p)
    return " / ".join(fields)


def identifier(p):
    if p == PRESETS["astra"]:
        return "astra-max"
    if p == PRESETS["sol"]:
        return "sol-ultrafast"
    return "-".join(
        [p["model"], p["effort"], SPEED_LABELS[p["service_tier"]].lower()]
        + [f"{k}-{p[k]}" for k in EXTRA if k in p]
    )


def options(parser):
    """Stage-specific model options for the public launcher."""
    for prefix, title in [
        ("", "Настройки Codex для всех этапов"),
        ("review-", "Только разбор эпизода"),
        ("evolve-", "Только эволюция навыков"),
    ]:
        group = parser.add_argument_group(title)

        def add(key, *names, prefix=prefix, group=group, **kw):
            flags = ["--" + prefix + n for n in names]
            if not prefix and key == "model":
                flags.append("-m")
            group.add_argument(*flags, dest=(prefix + key).replace("-", "_"), type=str.lower, **kw)

        add(
            "model",
            "model",
            "profile",
            metavar="MODEL",
            help="sol, astra или полный ID из --list-models",
        )
        add(
            "effort",
            "reasoning",
            "effort",
            "reasoning-effort",
            "model-reasoning-effort",
            metavar="LEVEL",
            help="Уровень рассуждения из --list-models",
        )
        add(
            "service_tier",
            "speed",
            "service-tier",
            "tier",
            choices=tuple(SPEEDS),
            metavar="SPEED",
            help="standard, fast (priority), ultrafast",
        )
        add("verbosity", "verbosity", "model-verbosity", choices=("low", "medium", "high"))
        add(
            "reasoning_summary",
            "reasoning-summary",
            "summary",
            choices=("auto", "concise", "detailed", "none"),
        )


def overrides(opts, prefix=""):
    keys = ("model", "effort", "service_tier", *EXTRA)
    values = {k: getattr(opts, prefix + k) for k in keys if getattr(opts, prefix + k) is not None}
    if "service_tier" in values:
        values["service_tier"] = SPEEDS[values["service_tier"]]
    return values


def customized(opts):
    return any(overrides(opts, prefix) for prefix in ("", "review_", "evolve_"))


def validate(settings, models, stage):
    model = settings["model"]
    if model not in models:
        raise ValueError(f"{stage} · модель {model} недоступна для изображений. См. --list-models")
    spec = models[model]
    if settings["effort"] not in spec["efforts"]:
        raise ValueError(
            f"{stage} · {model} не поддерживает reasoning={settings['effort']}. "
            "Допустимы " + ", ".join(spec["efforts"])
        )
    if settings["service_tier"] not in spec["tiers"]:
        allowed = ", ".join(SPEED_LABELS[t] for t in spec["tiers"])
        raise ValueError(
            f"{stage} · {model} не поддерживает {SPEED_LABELS[settings['service_tier']]}. "
            f"Доступны {allowed}"
        )
    if "verbosity" in settings and not spec["verbosity"]:
        raise ValueError(f"{stage} · {model} не поддерживает --verbosity")


def resolve(opts, models, base="sol", classic=False, cap=False):
    def apply(previous, values):
        result = previous.copy()
        if "model" in values:
            selected = values["model"]
            model = PRESETS[selected]["model"] if selected in PRESETS else selected
            if model not in models:
                raise ValueError(f"Модель {model} недоступна для изображений. См. --list-models")
            preset = next((p for p in PRESETS.values() if p["model"] == model), None)
            result.update(
                preset or dict(model=model, effort=models[model]["default"], service_tier="default")
            )
        result.update({k: v for k, v in values.items() if k != "model"})
        return result

    stages = {}
    common = overrides(opts)
    for stage in STAGES:
        initial = PRESETS[base]
        if classic and not (cap and stage == "decision"):
            initial = dict(
                model=initial["model"],
                effort="low" if stage == "decision" else "medium",
                service_tier="default",
            )
        settings = apply(initial, common)
        if stage != "decision":
            settings = apply(settings, overrides(opts, stage + "_"))
        validate(settings, models, stage)
        stages[stage] = settings
    return stages


def matches(record, profile):
    return all(record.get(k) == profile.get(k) for k in ("model", "effort", "service_tier", *EXTRA))


def cli_options(profile):
    """Whitelist model controls. Never forward arbitrary CLI/config overrides."""
    values = {"model_reasoning_effort": profile["effort"]}
    if profile["service_tier"] != "default":
        values["service_tier"] = profile["service_tier"]
    for k in EXTRA:
        if k in profile:
            values["model_" + k] = profile[k]
    return [s for k, v in values.items() for s in ("-c", k + "=" + json.dumps(v))]
