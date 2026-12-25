#!/usr/bin/env python3
"""SlabLLM v4.2 agent setup helper. Stdlib only."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8080/v1"
AGENTS = ("claude-code", "codex", "opencode", "hermes")


def home() -> Path:
    return Path(os.environ.get("USERPROFILE") or os.environ.get("HOME") or ".")


def targets(agent: str) -> list[Path]:
    h = home()
    if agent == "claude-code":
        return [h / ".claude" / "settings.json"]
    if agent == "codex":
        return [h / ".codex" / "config.toml"]
    if agent == "opencode":
        return [h / ".config" / "opencode" / "opencode.json"]
    if agent == "hermes":
        return [h / ".hermes" / "config.json"]
    raise SystemExit(f"unknown agent: {agent}")


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    bak = path.with_name(path.name + ".bak." + stamp())
    shutil.copy2(path, bak)
    return bak


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def planned(agent: str, url: str) -> dict:
    path = targets(agent)[0]
    return {
        "agent": agent,
        "path": str(path),
        "exists": path.exists(),
        "url": url,
        "action": "write OpenAI-compatible SlabLLM endpoint",
    }


def apply_json(path: Path, url: str, force: bool) -> None:
    data = {}
    if path.exists():
        raw = read_text(path).strip()
        data = json.loads(raw) if raw else {}
        if not isinstance(data, dict):
            raise SystemExit(f"refusing non-object JSON: {path}")
        current = json.dumps(data, sort_keys=True)
    else:
        current = ""
        path.parent.mkdir(parents=True, exist_ok=True)
    env = data.setdefault("env", {}) if path.name == "settings.json" else data
    key = "ANTHROPIC_BASE_URL" if path.name == "settings.json" else "base_url"
    if key in env and env[key] != url and not force:
        raise SystemExit(f"refusing to overwrite {path} without --force")
    env[key] = url
    if path.name != "settings.json":
        data["model"] = data.get("model") or "slabllm"
        data["base_url"] = url
    new = json.dumps(data, indent=2) + "\n"
    if path.exists() and current and not force and key in (json.loads(read_text(path) or "{}").get("env", {}) if path.name == "settings.json" else json.loads(read_text(path) or "{}")):
        existing = json.loads(read_text(path) or "{}")
        have = existing.get("env", {}).get(key) if path.name == "settings.json" else existing.get(key)
        if have and have != url:
            raise SystemExit(f"refusing to overwrite {path} without --force")
    backup(path)
    path.write_text(new, encoding="utf-8")


def apply_toml(path: Path, url: str, force: bool) -> None:
    text = read_text(path)
    marker = "# slabllm-v4.2"
    block = f"\n{marker}\nopenai_base_url = \"{url}\"\n"
    if marker in text and not force:
        raise SystemExit(f"refusing to overwrite {path} without --force")
    if path.exists():
        backup(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    if marker in text:
        pre, _, rest = text.partition(marker)
        rest = rest.split("\n", 2)[-1] if rest else ""
        text = pre.rstrip() + "\n"
    path.write_text(text.rstrip() + block, encoding="utf-8")


def check_agent(agent: str, url: str) -> bool:
    path = targets(agent)[0]
    if not path.exists():
        print(f"CHECK FAIL {agent}: missing {path}")
        return False
    text = read_text(path)
    ok = url in text
    print(("CHECK PASS" if ok else "CHECK FAIL") + f" {agent}: {path}")
    return ok


def uninstall_agent(agent: str) -> None:
    path = targets(agent)[0]
    baks = sorted(path.parent.glob(path.name + ".bak.*")) if path.parent.exists() else []
    if baks:
        shutil.copy2(baks[-1], path)
        print(f"UNINSTALL restored {path} from {baks[-1].name}")
        return
    if path.exists():
        print(f"UNINSTALL no backup for {path}; left unchanged")
    else:
        print(f"UNINSTALL nothing to do for {agent}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Point a local agent at SlabLLM")
    ap.add_argument("agent", nargs="?", choices=AGENTS)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--url", default=DEFAULT_URL)
    args = ap.parse_args()
    if args.list:
        for agent in AGENTS:
            info = planned(agent, args.url)
            print(f"{agent}: {info['path']} exists={info['exists']}")
        return 0
    if not args.agent:
        ap.print_help()
        return 2
    info = planned(args.agent, args.url)
    if args.dry_run or not any((args.apply, args.check, args.uninstall)):
        print(json.dumps(info, indent=2))
        return 0
    if args.check:
        return 0 if check_agent(args.agent, args.url) else 1
    if args.uninstall:
        uninstall_agent(args.agent)
        return 0
    path = targets(args.agent)[0]
    if path.suffix == ".toml":
        apply_toml(path, args.url, args.force)
    else:
        apply_json(path, args.url, args.force)
    print(f"APPLY {args.agent}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
