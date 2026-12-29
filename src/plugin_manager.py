"""Safe self-extending plugin manager for Theodore (Theo).

Provides AST static validation, staging for human-in-the-loop Telegram
approval, dynamic hot-loading, runtime error isolation, and git rollback.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.memory import MemoryStore

logger = logging.getLogger(__name__)

PLUGIN_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")
PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

MODULE_TO_PYPI: dict[str, str] = {
    "kasa": "python-kasa",
    "bs4": "beautifulsoup4",
    "yaml": "pyyaml",
    "dotenv": "python-dotenv",
    "PIL": "pillow",
    "cv2": "opencv-python",
    "sklearn": "scikit-learn",
    "jwt": "pyjwt",
    "dateutil": "python-dateutil",
    "dns": "dnspython",
    "telegram": "python-telegram-bot",
    "google": "google-genai",
    "genai": "google-genai",
    "serial": "pyserial",
}

FORBIDDEN_MODULES = frozenset(
    {
        "subprocess",
        "shutil",
        "ctypes",
        "importlib",
        "sys",
        "socket",
        "multiprocessing",
        "signal",
        "pty",
        "fcntl",
        "resource",
        "pickle",
        "marshal",
        "pathlib",
    }
)

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "breakpoint",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
    }
)

FORBIDDEN_OS_ATTRS = frozenset(
    {
        "system",
        "popen",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "rename",
        "replace",
        "chmod",
        "chown",
        "truncate",
        "symlink",
        "link",
        "mkdir",
        "makedirs",
        "utime",
        "execv",
        "execl",
        "execlp",
        "execle",
        "execvp",
        "execve",
        "execvpe",
        "fork",
        "forkpty",
        "kill",
        "killpg",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "startfile",
    }
)


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str]
    entry_function: str | None = None
    missing_deps: list[str] | None = None
    missing_env_vars: list[str] | None = None


@dataclass
class LoadedPlugin:
    name: str
    path: Path
    entry_function: str
    func: Callable[..., Any]
    docstring: str


class PluginManager:
    """Validates, stages, approves, hot-loads, and disables Theo plugins."""

    def __init__(
        self,
        base_dir: Path,
        plugins_dir: Path,
        staging_dir: Path,
        disabled_dir: Path,
        memory: MemoryStore | None = None,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.plugins_dir = Path(plugins_dir).resolve()
        self.staging_dir = Path(staging_dir).resolve()
        self.disabled_dir = Path(disabled_dir).resolve()
        self.memory = memory

        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.disabled_dir.mkdir(parents=True, exist_ok=True)

        self._loaded: dict[str, LoadedPlugin] = {}

    # ------------------------------------------------------------------
    # Static validation
    # ------------------------------------------------------------------
    @staticmethod
    def validate_plugin_name(plugin_name: str) -> str | None:
        if not PLUGIN_NAME_RE.match(plugin_name):
            return (
                "Invalid plugin_name. Use 2-49 lowercase letters, digits, or underscores, "
                "starting with a letter (e.g., 'weather_open_meteo')."
            )
        return None

    def validate_plugin_code(
        self,
        python_code: str,
        plugin_name: str | None = None,
    ) -> ValidationResult:
        errors: list[str] = []

        if plugin_name is not None:
            name_err = self.validate_plugin_name(plugin_name)
            if name_err:
                errors.append(name_err)

        if not python_code or not python_code.strip():
            return ValidationResult(ok=False, errors=["Plugin code is empty."])

        try:
            tree = ast.parse(python_code)
        except SyntaxError as exc:
            errors.append(f"Syntax error at line {exc.lineno}: {exc.msg}")
            return ValidationResult(ok=False, errors=errors)

        os_module_aliases: set[str] = set()
        forbidden_direct_aliases: dict[str, str] = {}
        imported_modules: set[str] = set()
        referenced_env_vars: set[str] = set()

        # Pass 1: collect imports and simple variable aliases (e.g. `x = os`, `f = os.system`)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    imported_modules.add(root)
                    if root in FORBIDDEN_MODULES or alias.name in FORBIDDEN_MODULES:
                        errors.append(f"Forbidden import: '{alias.name}' (line {node.lineno}).")
                    if alias.name == "os":
                        os_module_aliases.add(alias.asname or "os")

            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                root = module.split(".")[0]
                if root:
                    imported_modules.add(root)
                if root in FORBIDDEN_MODULES or module in FORBIDDEN_MODULES:
                    errors.append(f"Forbidden import from module: '{module}' (line {node.lineno}).")
                if module == "os":
                    for alias in node.names:
                        if alias.name == "*":
                            errors.append(
                                f"Wildcard import 'from os import *' is forbidden (line {node.lineno})."
                            )
                        elif alias.name in FORBIDDEN_OS_ATTRS:
                            errors.append(
                                f"Forbidden import: 'from os import {alias.name}' (line {node.lineno})."
                            )
                            forbidden_direct_aliases[alias.asname or alias.name] = f"os.{alias.name}"

        # Propagate simple assignments like `x = os` or `fn = os.system` or `fn = eval`
        changed = True
        while changed:
            changed = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    target_name = node.targets[0].id
                    val = node.value
                    if isinstance(val, ast.Name):
                        if (val.id in os_module_aliases or val.id == "os") and target_name not in os_module_aliases:
                            os_module_aliases.add(target_name)
                            changed = True
                        elif val.id in FORBIDDEN_CALL_NAMES and target_name not in forbidden_direct_aliases:
                            forbidden_direct_aliases[target_name] = val.id
                            changed = True
                        elif val.id in forbidden_direct_aliases and target_name not in forbidden_direct_aliases:
                            forbidden_direct_aliases[target_name] = forbidden_direct_aliases[val.id]
                            changed = True
                    elif (
                        isinstance(val, ast.Attribute)
                        and isinstance(val.value, ast.Name)
                        and (val.value.id in os_module_aliases or val.value.id == "os")
                        and val.attr in FORBIDDEN_OS_ATTRS
                        and target_name not in forbidden_direct_aliases
                    ):
                        forbidden_direct_aliases[target_name] = f"os.{val.attr}"
                        changed = True

        # Pass 2: check calls, forbidden attributes, and referenced env vars
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    if func.id in FORBIDDEN_CALL_NAMES:
                        errors.append(f"Forbidden call: '{func.id}(...)' (line {node.lineno}).")
                    elif func.id in forbidden_direct_aliases:
                        msg = f"Forbidden call: '{forbidden_direct_aliases[func.id]}(...)' (line {node.lineno})."
                        if msg not in errors:
                            errors.append(msg)
                elif isinstance(func, ast.Attribute):
                    if (
                        isinstance(func.value, ast.Name)
                        and (func.value.id in os_module_aliases or func.value.id == "os")
                        and func.attr in FORBIDDEN_OS_ATTRS
                    ):
                        msg = f"Forbidden call: 'os.{func.attr}(...)' (line {node.lineno})."
                        if msg not in errors:
                            errors.append(msg)
                    # Detect os.getenv("KEY") / os.environ.get("KEY")
                    if (
                        func.attr == "getenv"
                        and isinstance(func.value, ast.Name)
                        and (func.value.id in os_module_aliases or func.value.id == "os")
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        referenced_env_vars.add(node.args[0].value)
                    elif (
                        func.attr == "get"
                        and isinstance(func.value, ast.Attribute)
                        and func.value.attr == "environ"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        referenced_env_vars.add(node.args[0].value)

            elif isinstance(node, ast.Subscript):
                if (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "environ"
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)
                ):
                    referenced_env_vars.add(node.slice.value)

            elif isinstance(node, ast.Attribute):
                if (
                    isinstance(node.value, ast.Name)
                    and (node.value.id in os_module_aliases or node.value.id == "os")
                    and node.attr in FORBIDDEN_OS_ATTRS
                ):
                    msg = f"Forbidden reference: 'os.{node.attr}' (line {node.lineno})."
                    if msg not in errors:
                        errors.append(msg)

        missing_deps = sorted(
            mod
            for mod in imported_modules
            if mod not in FORBIDDEN_MODULES and self._is_module_missing(mod)
        )
        missing_env_vars = sorted(
            var for var in referenced_env_vars if not os.getenv(var, "").strip()
        )

        # Contract check: exactly one public top-level function with docstring
        public_funcs = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not node.name.startswith("_")
        ]

        entry_name: str | None = None
        if len(public_funcs) != 1:
            errors.append(
                f"Plugin contract requires exactly 1 public top-level function "
                f"(helpers may start with '_'), found {len(public_funcs)}."
            )
        else:
            fn = public_funcs[0]
            entry_name = fn.name
            if not ast.get_docstring(fn):
                errors.append(
                    f"Top-level function '{fn.name}' must have a clear docstring "
                    f"(used as the Gemini tool description)."
                )
            untyped_args = [
                arg.arg
                for arg in fn.args.args + fn.args.kwonlyargs
                if arg.annotation is None
            ]
            if untyped_args:
                errors.append(
                    f"Top-level function '{fn.name}' must include type hints on all parameters "
                    f"(missing on: {', '.join(untyped_args)})."
                )
            if fn.returns is None:
                errors.append(
                    f"Top-level function '{fn.name}' must include a return type annotation."
                )

        return ValidationResult(
            ok=not errors,
            errors=errors,
            entry_function=entry_name,
            missing_deps=missing_deps,
            missing_env_vars=missing_env_vars,
        )

    @staticmethod
    def _is_module_missing(module_name: str) -> bool:
        if module_name in sys.stdlib_module_names:
            return False
        try:
            return importlib.util.find_spec(module_name) is None
        except Exception:
            return True

    @staticmethod
    def resolve_pypi_package(module_name: str) -> str:
        """Map a Python import name to its PyPI package name."""
        return MODULE_TO_PYPI.get(module_name, module_name)

    @classmethod
    def install_packages(cls, module_or_package_names: list[str], timeout: int = 120) -> dict[str, Any]:
        """Safely install missing PyPI packages into the active virtualenv (no shell=True)."""
        resolved: list[str] = []
        for raw in module_or_package_names:
            pkg = cls.resolve_pypi_package(raw.strip())
            if not pkg or not PACKAGE_NAME_RE.match(pkg):
                return {"ok": False, "error": f"Invalid package name rejected: {raw!r}"}
            if pkg not in resolved:
                resolved.append(pkg)

        if not resolved:
            return {"ok": True, "installed": [], "output": "Nothing to install."}

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-input", "-q", *resolved],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except Exception as exc:
            return {"ok": False, "error": f"pip install failed to run: {type(exc).__name__}: {exc}"}

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            return {"ok": False, "error": f"pip install failed for {', '.join(resolved)}: {err[:500]}"}

        importlib.invalidate_caches()
        return {"ok": True, "installed": resolved, "output": (proc.stdout or "").strip()}

    # ------------------------------------------------------------------
    # Staging & Human-in-the-loop approval
    # ------------------------------------------------------------------
    def _staged_paths(self, plugin_name: str) -> tuple[Path, Path]:
        py_path = (self.staging_dir / f"{plugin_name}.py").resolve()
        meta_path = (self.staging_dir / f"{plugin_name}.meta.json").resolve()
        if py_path.parent != self.staging_dir or meta_path.parent != self.staging_dir:
            raise ValueError(f"Invalid plugin path for {plugin_name!r}")
        return py_path, meta_path

    def _active_path(self, plugin_name: str) -> Path:
        py_path = (self.plugins_dir / f"{plugin_name}.py").resolve()
        if py_path.parent != self.plugins_dir:
            raise ValueError(f"Invalid plugin path for {plugin_name!r}")
        return py_path

    def stage_plugin(
        self,
        plugin_name: str,
        python_code: str,
        summary: str,
        topic: str | None = None,
    ) -> dict[str, Any]:
        validation = self.validate_plugin_code(python_code, plugin_name=plugin_name)
        if not validation.ok:
            return {
                "ok": False,
                "plugin_name": plugin_name,
                "errors": validation.errors,
            }

        py_path, meta_path = self._staged_paths(plugin_name)
        py_path.write_text(python_code.rstrip() + "\n", encoding="utf-8")
        metadata = {
            "plugin_name": plugin_name,
            "summary": summary.strip(),
            "topic": topic.strip().lower() if topic else None,
            "entry_function": validation.entry_function,
            "missing_deps": validation.missing_deps or [],
            "missing_env_vars": validation.missing_env_vars or [],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        return {
            "ok": True,
            "plugin_name": plugin_name,
            "summary": metadata["summary"],
            "topic": metadata["topic"],
            "entry_function": validation.entry_function,
            "missing_deps": metadata["missing_deps"],
            "missing_env_vars": metadata["missing_env_vars"],
            "code": python_code.rstrip() + "\n",
            "staged_path": str(py_path),
        }

    def dry_check_plugin(self, plugin_name: str) -> dict[str, Any]:
        """Run safe static checks (AST, compile, signature compatibility, deps/env) on a staged plugin."""
        name_err = self.validate_plugin_name(plugin_name)
        if name_err:
            return {"ok": False, "errors": [name_err]}

        staged_py, _ = self._staged_paths(plugin_name)
        if not staged_py.exists():
            return {"ok": False, "errors": [f"Staged plugin '{plugin_name}' not found."]}

        code = staged_py.read_text(encoding="utf-8")
        validation = self.validate_plugin_code(code, plugin_name=plugin_name)
        errors = list(validation.errors)

        # Safe bytecode syntax check (does NOT execute plugin code)
        if not errors:
            try:
                compile(code, str(staged_py), "exec")
            except SyntaxError as exc:
                errors.append(f"Compile error at line {exc.lineno}: {exc.msg}")

        # Verify no *args / **kwargs on the public entry function via AST
        if not errors and validation.entry_function:
            tree = ast.parse(code)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == validation.entry_function:
                    if node.args.vararg is not None:
                        errors.append(
                            f"Parameter '*{node.args.vararg.arg}' is not supported in Gemini tool schemas."
                        )
                    if node.args.kwarg is not None:
                        errors.append(
                            f"Parameter '**{node.args.kwarg.arg}' is not supported in Gemini tool schemas."
                        )

        return {
            "ok": not errors,
            "plugin_name": plugin_name,
            "entry_function": validation.entry_function,
            "errors": errors,
            "missing_deps": validation.missing_deps or [],
            "missing_env_vars": validation.missing_env_vars or [],
        }

    def list_staged_plugins(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for meta_path in sorted(self.staging_dir.glob("*.meta.json")):
            try:
                results.append(json.loads(meta_path.read_text(encoding="utf-8")))
            except Exception as exc:
                logger.warning("Failed to read staged plugin metadata %s: %s", meta_path, exc)
        return results

    def approve_plugin(self, plugin_name: str) -> dict[str, Any]:
        name_err = self.validate_plugin_name(plugin_name)
        if name_err:
            return {"ok": False, "error": name_err}

        staged_py, meta_path = self._staged_paths(plugin_name)
        if not staged_py.exists():
            return {"ok": False, "error": f"Staged plugin '{plugin_name}' not found."}

        code = staged_py.read_text(encoding="utf-8")
        validation = self.validate_plugin_code(code, plugin_name=plugin_name)
        if not validation.ok:
            return {
                "ok": False,
                "error": "Re-validation failed: " + "; ".join(validation.errors),
            }

        metadata: dict[str, Any] = {}
        if meta_path.exists():
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Could not parse metadata for %s: %s", plugin_name, exc)

        target_py = self._active_path(plugin_name)
        meta_backup = meta_path.read_text(encoding="utf-8") if meta_path.exists() else None
        shutil.move(str(staged_py), str(target_py))
        if meta_path.exists():
            meta_path.unlink()

        try:
            loaded = self._load_single_plugin(plugin_name, target_py)
            # Smoke-check that the plugin signature converts cleanly to a Gemini tool schema
            from google.genai import types

            if hasattr(types.FunctionDeclaration, "from_callable"):
                # Validate parameter/docstring JSON schema compatibility without a live API call
                sig = inspect.signature(loaded.func)
                for p_name, param in sig.parameters.items():
                    if param.kind == inspect.Parameter.VAR_POSITIONAL:
                        raise TypeError(
                            f"Parameter '*{p_name}' is not supported in Gemini tool schemas."
                        )
                    if param.kind == inspect.Parameter.VAR_KEYWORD:
                        raise TypeError(
                            f"Parameter '**{p_name}' is not supported in Gemini tool schemas."
                        )
        except Exception as exc:
            # Keep the draft staged so the user can install missing packages / Theo can auto-fix
            self._loaded.pop(plugin_name, None)
            shutil.move(str(target_py), str(staged_py))
            if meta_backup is not None:
                meta_path.write_text(meta_backup, encoding="utf-8")
            hint = ""
            if isinstance(exc, ModuleNotFoundError) and exc.name:
                pypi_name = self.resolve_pypi_package(exc.name)
                hint = f" (install it with: pip install {pypi_name}, then approve again)"
            return {
                "ok": False,
                "error": f"Failed to hot-load plugin '{plugin_name}': {exc}{hint}",
                "kept_staged": True,
                "missing_module": exc.name if isinstance(exc, ModuleNotFoundError) else None,
            }

        git_result = self._git_commit_file(target_py, f"Approve plugin: {plugin_name}")

        topic = metadata.get("topic")
        summary = metadata.get("summary") or loaded.docstring
        if topic and self.memory is not None:
            try:
                self.memory.upsert_tool_suggestion(topic, f"{plugin_name} plugin", "installed")
            except Exception as exc:
                logger.warning("Failed to mark topic %r as installed: %s", topic, exc)

        return {
            "ok": True,
            "plugin_name": plugin_name,
            "entry_function": loaded.entry_function,
            "topic": topic,
            "summary": summary,
            "missing_deps": validation.missing_deps or [],
            "missing_env_vars": validation.missing_env_vars or [],
            "git": git_result,
        }

    def approve_plugin_with_deps(self, plugin_name: str) -> dict[str, Any]:
        """Install any staged plugin's missing PyPI dependencies, then approve and hot-load it."""
        name_err = self.validate_plugin_name(plugin_name)
        if name_err:
            return {"ok": False, "error": name_err}
        _, meta_path = self._staged_paths(plugin_name)
        missing_deps: list[str] = []
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                missing_deps = list(meta.get("missing_deps") or [])
            except Exception:
                missing_deps = []

        installed: list[str] = []
        if missing_deps:
            inst = self.install_packages(missing_deps)
            if not inst["ok"]:
                return {"ok": False, "error": inst["error"], "kept_staged": True}
            installed = list(inst.get("installed") or [])

        res = self.approve_plugin(plugin_name)
        if installed:
            res["installed_packages"] = installed
        return res

    def reject_plugin(self, plugin_name: str) -> dict[str, Any]:
        name_err = self.validate_plugin_name(plugin_name)
        if name_err:
            return {"ok": False, "error": name_err}

        staged_py, meta_path = self._staged_paths(plugin_name)
        existed = staged_py.exists() or meta_path.exists()
        staged_py.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        return {"ok": existed, "plugin_name": plugin_name}

    def disable_plugin(self, plugin_name: str, reason: str = "Disabled by user") -> dict[str, Any]:
        name_err = self.validate_plugin_name(plugin_name)
        if name_err:
            return {"ok": False, "error": name_err}

        active_py = self._active_path(plugin_name)
        self._loaded.pop(plugin_name, None)

        if not active_py.exists():
            return {"ok": False, "error": f"Active plugin '{plugin_name}' not found."}

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archived = self.disabled_dir / f"{plugin_name}.{timestamp}.py"
        shutil.move(str(active_py), str(archived))

        git_result = self._git_remove_and_commit(active_py, f"Disable plugin: {plugin_name} ({reason})")
        return {
            "ok": True,
            "plugin_name": plugin_name,
            "archived_path": str(archived),
            "git": git_result,
        }

    def rollback_plugin(self, plugin_name: str, reason: str = "Runtime error") -> dict[str, Any]:
        return self.disable_plugin(plugin_name, reason=f"rollback: {reason}")

    def restore_plugin(self, plugin_name: str) -> dict[str, Any]:
        """Restore the most recently archived copy of a disabled plugin."""
        name_err = self.validate_plugin_name(plugin_name)
        if name_err:
            return {"ok": False, "error": name_err}

        candidates = sorted(self.disabled_dir.glob(f"{plugin_name}.*.py"))
        if not candidates:
            return {"ok": False, "error": f"No archived copy found for plugin '{plugin_name}'."}

        latest = candidates[-1]
        code = latest.read_text(encoding="utf-8")
        validation = self.validate_plugin_code(code, plugin_name=plugin_name)
        if not validation.ok:
            return {
                "ok": False,
                "error": "Archived plugin failed validation: " + "; ".join(validation.errors),
            }

        target_py = self._active_path(plugin_name)
        shutil.move(str(latest), str(target_py))
        try:
            loaded = self._load_single_plugin(plugin_name, target_py)
        except Exception as exc:
            shutil.move(str(target_py), str(latest))
            return {"ok": False, "error": f"Failed to hot-load restored plugin '{plugin_name}': {exc}"}

        git_result = self._git_commit_file(target_py, f"Restore plugin: {plugin_name}")
        return {
            "ok": True,
            "plugin_name": plugin_name,
            "entry_function": loaded.entry_function,
            "restored_from": latest.name,
            "git": git_result,
        }

    # ------------------------------------------------------------------
    # Dynamic loading & execution
    # ------------------------------------------------------------------
    def _load_single_plugin(self, plugin_name: str, path: Path) -> LoadedPlugin:
        code = path.read_text(encoding="utf-8")
        validation = self.validate_plugin_code(code, plugin_name=plugin_name)
        if not validation.ok or not validation.entry_function:
            raise ValueError("; ".join(validation.errors))

        module_name = f"theo_plugin_{plugin_name}"
        sys.modules.pop(module_name, None)

        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create import spec for {path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        func = getattr(module, validation.entry_function, None)
        if not callable(func):
            raise AttributeError(f"Function '{validation.entry_function}' is not callable")

        loaded = LoadedPlugin(
            name=plugin_name,
            path=path,
            entry_function=validation.entry_function,
            func=func,
            docstring=(inspect.getdoc(func) or "").strip(),
        )
        self._loaded[plugin_name] = loaded
        return loaded

    def load_all_plugins(self) -> list[str]:
        self._loaded.clear()
        loaded_names: list[str] = []
        for path in sorted(self.plugins_dir.glob("*.py")):
            if path.name.startswith("_"):
                continue
            plugin_name = path.stem
            try:
                self._load_single_plugin(plugin_name, path)
                loaded_names.append(plugin_name)
                logger.info("Loaded plugin: %s", plugin_name)
            except Exception as exc:
                logger.error("Failed to load plugin '%s': %s", plugin_name, exc)
        return loaded_names

    def list_active_plugins(self) -> list[dict[str, str]]:
        return [
            {
                "name": p.name,
                "entry_function": p.entry_function,
                "docstring": p.docstring.splitlines()[0] if p.docstring else "",
            }
            for p in sorted(self._loaded.values(), key=lambda x: x.name)
        ]

    def get_loaded_plugins(self) -> dict[str, LoadedPlugin]:
        return dict(self._loaded)

    def get_tool_functions(self) -> list[Callable[..., Any]]:
        return [p.func for p in self._loaded.values()]

    def find_plugin_by_function(self, func_name: str) -> LoadedPlugin | None:
        for plugin in self._loaded.values():
            if plugin.entry_function == func_name:
                return plugin
        return None

    async def call_plugin_safe(self, func_name: str, arguments: dict[str, Any]) -> Any:
        plugin = self.find_plugin_by_function(func_name)
        if plugin is None:
            return {"error": f"Plugin function '{func_name}' is not loaded."}
        try:
            if inspect.iscoroutinefunction(plugin.func):
                result = await plugin.func(**arguments)
            else:
                result = await asyncio.to_thread(plugin.func, **arguments)
                if inspect.isawaitable(result):
                    result = await result
            return result
        except Exception as exc:
            logger.exception("Plugin '%s' (%s) crashed at runtime", plugin.name, func_name)
            return {
                "error": (
                    f"Plugin '{plugin.name}' raised {type(exc).__name__}: {exc}. "
                    f"You can disable it with /disable_plugin {plugin.name}."
                )
            }

    # ------------------------------------------------------------------
    # Git helpers (rollback & audit history)
    # ------------------------------------------------------------------
    def _is_git_repo(self) -> bool:
        return (self.base_dir / ".git").exists()

    def _run_git(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.base_dir),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    def _git_commit_file(self, path: Path, message: str) -> str:
        if not self._is_git_repo():
            return "skipped (not a git repository)"
        try:
            rel = str(path.resolve().relative_to(self.base_dir))
            add_res = self._run_git(["add", rel])
            if add_res.returncode != 0:
                return f"git add failed: {add_res.stderr.strip()}"
            commit_res = self._run_git(["commit", "-m", message, "--", rel])
            if commit_res.returncode != 0:
                stderr = (commit_res.stderr or commit_res.stdout).strip()
                if "nothing to commit" in stderr.lower():
                    return "already committed"
                return f"git commit failed: {stderr}"
            return "committed"
        except Exception as exc:
            return f"git error: {exc}"

    def _git_remove_and_commit(self, path: Path, message: str) -> str:
        if not self._is_git_repo():
            return "skipped (not a git repository)"
        try:
            rel = str(path.resolve().relative_to(self.base_dir))
            tracked = self._run_git(["ls-files", "--error-unmatch", rel]).returncode == 0
            if not tracked:
                return "not tracked in git"
            rm_res = self._run_git(["rm", "--cached", "--ignore-unmatch", rel])
            if rm_res.returncode != 0:
                return f"git rm failed: {rm_res.stderr.strip()}"
            commit_res = self._run_git(["commit", "-m", message, "--", rel])
            if commit_res.returncode != 0:
                return f"git commit failed: {(commit_res.stderr or commit_res.stdout).strip()}"
            return "committed removal"
        except Exception as exc:
            return f"git error: {exc}"
