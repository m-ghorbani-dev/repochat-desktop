"""Optional Tree-sitter grammar registry; grammar packages are never installed here."""

from __future__ import annotations

import importlib
import importlib.metadata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class GrammarSpec:
    language: str
    distribution: str
    module: str
    factory: str
    suffixes: tuple[str, ...]
    symbol_nodes: frozenset[str]
    import_nodes: frozenset[str]
    call_nodes: frozenset[str]


def _spec(
    language: str,
    distribution: str,
    suffixes: str,
    *,
    factory: str = "language",
    symbols: str = "function_definition function_declaration function_item method_definition method_declaration method_item class_definition class_declaration class_specifier struct_item struct_declaration interface_declaration interface_definition enum_item enum_declaration type_declaration type_definition trait_item impl_item module_definition module_declaration",
    imports: str = "import_statement import_declaration use_declaration include_directive preproc_include",
    calls: str = "call_expression call method_invocation macro_invocation",
) -> GrammarSpec:
    return GrammarSpec(
        language=language,
        distribution=distribution,
        module="tree_sitter_" + distribution.removeprefix("tree-sitter-").replace("-", "_"),
        factory=factory,
        suffixes=tuple(suffixes.split()),
        symbol_nodes=frozenset(symbols.split()),
        import_nodes=frozenset(imports.split()),
        call_nodes=frozenset(calls.split()),
    )


GRAMMARS = (
    _spec("bash", "tree-sitter-bash", ".sh .bash"),
    _spec("c", "tree-sitter-c", ".c .h"),
    _spec("c_sharp", "tree-sitter-c-sharp", ".cs"),
    _spec("cpp", "tree-sitter-cpp", ".cc .cpp .cxx .hpp .hh .hxx"),
    _spec("elixir", "tree-sitter-elixir", ".ex .exs"),
    _spec("fortran", "tree-sitter-fortran", ".f .for .f90 .f95 .f03"),
    _spec("go", "tree-sitter-go", ".go"),
    _spec("groovy", "tree-sitter-groovy", ".groovy"),
    _spec("java", "tree-sitter-java", ".java"),
    _spec("javascript", "tree-sitter-javascript", ".js .jsx .mjs .cjs"),
    _spec("json", "tree-sitter-json", ".json"),
    _spec("julia", "tree-sitter-julia", ".jl"),
    _spec("kotlin", "tree-sitter-kotlin", ".kt .kts"),
    _spec("lua", "tree-sitter-lua", ".lua"),
    _spec("objective_c", "tree-sitter-objc", ".m .mm"),
    _spec("php", "tree-sitter-php", ".php", factory="language_php"),
    _spec("powershell", "tree-sitter-powershell", ".ps1 .psm1 .psd1"),
    _spec("python", "tree-sitter-python", ".py .pyi"),
    _spec("ruby", "tree-sitter-ruby", ".rb .rake"),
    _spec("rust", "tree-sitter-rust", ".rs"),
    _spec("scala", "tree-sitter-scala", ".scala .sc"),
    _spec("swift", "tree-sitter-swift", ".swift"),
    _spec("typescript", "tree-sitter-typescript", ".ts .mts .cts", factory="language_typescript",
          symbols="function_declaration function_expression method_definition class_declaration interface_declaration type_alias_declaration enum_declaration",
          imports="import_statement import_require_clause", calls="call_expression"),
    _spec("tsx", "tree-sitter-typescript", ".tsx", factory="language_tsx",
          symbols="function_declaration function_expression method_definition class_declaration interface_declaration type_alias_declaration enum_declaration",
          imports="import_statement import_require_clause", calls="call_expression"),
    _spec("verilog", "tree-sitter-verilog", ".v .sv"),
    _spec("zig", "tree-sitter-zig", ".zig"),
)

_BY_SUFFIX = {suffix: spec for spec in GRAMMARS for suffix in spec.suffixes}


def grammar_for_path(path: str | Path) -> GrammarSpec | None:
    return _BY_SUFFIX.get(Path(path).suffix.casefold())


@lru_cache(maxsize=None)
def load_parser(distribution: str) -> tuple[Any, str, str | None]:
    """Return parser, installed version, and license metadata for a grammar."""
    spec = next(item for item in GRAMMARS if item.distribution == distribution)
    from tree_sitter import Language, Parser

    module = importlib.import_module(spec.module)
    capsule = getattr(module, spec.factory)()
    language = Language(capsule)
    return Parser(language), importlib.metadata.version(distribution), _license(distribution)


def _license(distribution: str) -> str | None:
    metadata = importlib.metadata.metadata(distribution)
    declared = metadata.get("License")
    if declared and declared not in {"UNKNOWN", "?"}:
        return declared
    for item in importlib.metadata.files(distribution) or ():
        if Path(str(item)).name.casefold() not in {"license", "license.txt", "copying"}:
            continue
        try:
            text = importlib.metadata.distribution(distribution).locate_file(item).read_text(encoding="utf-8", errors="ignore")[:4096]
        except (OSError, AttributeError):
            continue
        folded = text.casefold()
        if "the mit license" in folded:
            return "MIT"
        if "apache license" in folded and "version 2.0" in folded:
            return "Apache-2.0"
    return declared


def grammar_inventory() -> list[dict[str, str | None]]:
    inventory = []
    for spec in GRAMMARS:
        try:
            version = importlib.metadata.version(spec.distribution)
            license_name = _license(spec.distribution)
            try:
                load_parser(spec.distribution)
                state = "available"
            except Exception:
                state = "load_error"
        except importlib.metadata.PackageNotFoundError:
            version, license_name, state = None, None, "not_installed"
        inventory.append({
            "language": spec.language,
            "distribution": spec.distribution,
            "version": version,
            "license": license_name,
            "status": state,
        })
    return inventory


def parser_for_path(path: str | Path) -> tuple[GrammarSpec | None, Any | None, str | None]:
    spec = grammar_for_path(path)
    if spec is None:
        return None, None, None
    try:
        parser, _version, _license = load_parser(spec.distribution)
        # TS and TSX share a package but need different language capsules.
        if spec.language == "tsx":
            from tree_sitter import Language, Parser

            module = importlib.import_module(spec.module)
            parser = Parser(Language(getattr(module, spec.factory)()))
        return spec, parser, None
    except importlib.metadata.PackageNotFoundError:
        return spec, None, "grammar_not_installed"
    except Exception:
        return spec, None, "grammar_load_error"


def walk_nodes(root):
    """Yield named syntax nodes without evaluating source text."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.named_children))
