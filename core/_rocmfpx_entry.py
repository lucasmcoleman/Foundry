"""Importable entry module for the ROCmFPX quantization stage.

``ROCmFPXService.build_script`` emits a thin shim that writes a JSON config
and invokes ``core/_rocmfpx_entry.py:run()``. The heavy work (ROCmFPX
discovery/auto-install/build, BF16 GGUF conversion, per-format quantize)
lives here as ordinary Python, mirroring ``_magicquant_entry.py``'s shape.

Module import is stdlib-only so config/format-mapping/path-resolution helpers
are unit-testable without a real ROCmFPX checkout.

ROCmFPX auto-install is pinned to a known commit (audit L-supply-chain
convention, matching ``_magicquant_entry.LLAMACPP_PIN``): a specific SHA, not
a floating branch.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

try:
    import ppl_smoke
except ModuleNotFoundError:  # Installed package, without core/ on sys.path.
    from . import ppl_smoke

ROCMFPX_REPO = "https://github.com/ciru-ai/ROCmFPX.git"
ROCMFPX_PIN = "68f23f34c12d7e61177a034b0d8d3fea2129565e"  # laguna-capable; bump deliberately

# Env override to bypass the runtime type-support probe (validate_types_supported)
# entirely -- e.g. a CI sandbox with no real ROCmFPX binary at all. Advisory
# only; the probe itself is already advisory-on-unknown (a --help that can't
# be run warns and proceeds rather than blocking).
SKIP_TYPE_PROBE_ENV = "FOUNDRY_SKIP_TYPE_PROBE"

# A build lacking these doesn't carry the full ROCmFPX family (e.g. a plain
# ROCmFP4-only rocmfp4-llama checkout) and is rejected as a discovery hit.
REQUIRED_TYPES = ("Q3_0_ROCMFPX", "Q6_0_ROCMFPX", "Q8_0_ROCMFPX")

# FORMAT/PROFILE -> GGML type name, from ROCmFPX's README quantize table.
FORMAT_TABLE = {
    ("rocmfp3", "straight"): "Q3_0_ROCMFPX",
    ("rocmfp3", "agent"): "Q3_0_ROCMFPX_AGENT",
    ("rocmfp4", "straight"): "Q4_0_ROCMFP4",
    ("rocmfp4", "agent"): "Q4_0_ROCMFP4_COHERENT",
    ("rocmfp6", "straight"): "Q6_0_ROCMFPX",
    ("rocmfp6", "agent"): "Q6_0_ROCMFPX_AGENT",
    ("rocmfp8", "straight"): "Q8_0_ROCMFPX",
    ("rocmfp8", "agent"): "Q8_0_ROCMFPX_AGENT",
}

# MagicQuant scheme name -> ROCmFPX-family ggml type, rounding UP in quality so
# MagicQuant's per-group sensitivity intent is preserved (a group MagicQuant
# kept at Q6 shouldn't drop to fp4). Float/high-precision groups pass through
# unchanged (the ROCmFPX fork loads stock ggml types too). ROCmFPX-native
# scheme names (from a search run with --magicquant-rocmfpx) map to themselves.
SCHEME_TO_ROCMFPX = {
    "BF16": "BF16", "F16": "F16", "F32": "F32",
    "Q8_0": "Q8_0_ROCMFPX",
    "Q6_K": "Q6_0_ROCMFPX", "Q5_K": "Q6_0_ROCMFPX",
    "Q4_K_M": "Q4_0_ROCMFP4", "Q4_K": "Q4_0_ROCMFP4",
    "IQ4_NL": "Q4_0_ROCMFP4", "MXFP4_MOE": "Q4_0_ROCMFP4", "MXFP4": "Q4_0_ROCMFP4",
    "Q3_K": "Q3_0_ROCMFPX", "Q2_K": "Q3_0_ROCMFPX",
    "ROCMFP8": "Q8_0_ROCMFPX", "ROCMFP6": "Q6_0_ROCMFPX",
    "ROCMFP4": "Q4_0_ROCMFP4", "ROCMFP3": "Q3_0_ROCMFPX",
    # Opt-in MagicQuant IQ (importance-quant) schemes round UP to the nearest
    # ROCmFPX family type at-or-above their bit width; Q3_0_ROCMFPX is the
    # smallest ROCmFPX type, so every sub-3-bit IQ scheme bottoms out there.
    "IQ4_XS": "Q4_0_ROCMFP4",
    "IQ3_S": "Q3_0_ROCMFPX", "IQ3_XXS": "Q3_0_ROCMFPX",
    "IQ2_S": "Q3_0_ROCMFPX", "IQ2_XS": "Q3_0_ROCMFPX", "IQ2_XXS": "Q3_0_ROCMFPX",
    "IQ1_M": "Q3_0_ROCMFPX", "IQ1_S": "Q3_0_ROCMFPX",
}

# Quality order (best first) for picking a base type when a tier's groups
# disagree — used only as the default for tensors no group pattern covers.
_ROCMFPX_QUALITY_ORDER = [
    "BF16", "F16", "Q8_0_ROCMFPX", "Q6_0_ROCMFPX", "Q4_0_ROCMFP4",
    "Q3_0_ROCMFPX", "F32",
]

# Float types are non-quantizing: passing one as llama-quantize's positional
# base ftype makes the whole op a no-op copy that SKIPS the per-tensor
# overrides. The base must therefore be a quantizing type; these are excluded.
_NON_QUANTIZING = {"BF16", "F16", "F32"}
# Highest-quality quantizing base to fall back to if a tier is all-float.
_DEFAULT_QUANTIZING_BASE = "Q8_0_ROCMFPX"


def parse_config(cfg_path: str) -> dict:
    return json.loads(Path(cfg_path).read_text())


def parse_mq_spec(spec: str) -> str | None:
    """Return the MagicQuant tier for an ``mq-<tier>`` spec, else None.

    ``mq-q4`` -> ``"Q4"``, ``mq-q6`` -> ``"Q6"``. Case-insensitive. A plain
    preset spec (``rocmfp4-agent``) returns None so the caller routes it to
    the uniform-preset path.

    Two BUDGET forms, for v2 size-target builds:

    - ``mq-budget`` -> ``"BUDGET"``, a sentinel the caller resolves against
      whichever ``BUDGET-*`` pseudo-tier key(s) are actually present in
      ``search_results.json`` (see ``_resolve_budget_key``).
    - ``mq-budget=<KEY>`` -> the literal ``<KEY>``, CASE-EXACT -- budget keys
      are written by ``magicquant.v2.budget_tier_key`` as e.g.
      ``"BUDGET-12.5GiB"`` and must be sliced from the ORIGINAL ``spec``
      argument, not the lowercased comparison copy used for prefix matching,
      or the "GiB" casing would be mangled into "GIB" and never match what's
      actually in the file. This is why the budget-key form is handled before
      the generic ``tier.upper()`` return below (which is correct for every
      other ``mq-<tier>`` spec, where tiers like "Q4" have no meaningful case).
    """
    original = spec.strip()
    s = original.lower()
    if not s.startswith("mq-"):
        return None
    tier = s[len("mq-"):]
    if not tier:
        return None
    if tier.startswith("budget="):
        key = original[len("mq-budget="):]
        return key if key else None
    return tier.upper()


def translate_scheme(scheme: str) -> str:
    """Translate a MagicQuant scheme name to its ROCmFPX-family ggml type."""
    if scheme not in SCHEME_TO_ROCMFPX:
        raise ValueError(
            f"No ROCmFPX translation for MagicQuant scheme {scheme!r}. "
            f"Known: {sorted(SCHEME_TO_ROCMFPX)}"
        )
    return SCHEME_TO_ROCMFPX[scheme]


def _type_bpw(ggml_type: str) -> float:
    """Bits-per-weight for a rendered ggml/ROCmFPX-family type.

    Derived from ``magicquant.quant.ggml_facts.FORK_TYPES``' block/size facts
    -- and, for non-fork types, from the scheme registry's own bpw -- rather
    than a second hand-maintained table. Shared by ``predict_rendered_tier``
    (per-group) and ``predict_rendered_budget`` (per-tensor); factored out of
    the former so both use exactly one copy.
    """
    from magicquant.quant.ggml_facts import FORK_TYPES
    from magicquant.quant.schemes import get_scheme_by_name

    fact = FORK_TYPES.get(ggml_type)
    if fact:
        return fact["size"] * 8.0 / fact["block"]
    # Non-fork types keep their registry bpw (BF16/F32 groups pass through).
    for name, mapped in SCHEME_TO_ROCMFPX.items():
        if mapped == ggml_type:
            scheme = get_scheme_by_name(name)
            if scheme:
                return float(scheme.bits_per_weight)
    return 16.0


# Literal-width GGUF float types. These are NOT MagicQuant "schemes" -- no
# QuantizationScheme is registered for F32 or F16 in
# magicquant.quant.schemes (only BF16 is) -- but a per-TENSOR map
# (tensor_config/tensor_actual_types) legitimately contains them: 1-D
# norms/biases always resolve to F32, and a requested BF16 tensor can resolve
# to F16 on disk. Routing either through translate_scheme/_type_bpw raises
# (translate_scheme("F32") happens to succeed since SCHEME_TO_ROCMFPX maps
# "F32"->"F32", but _type_bpw then calls get_scheme_by_name("F32"), which is
# unregistered and raises). Priced here as literal bit-widths instead,
# case-insensitively, before anything is routed through the scheme
# vocabulary at all.
_LITERAL_WIDTH_BPW = {"F32": 32.0, "F16": 16.0, "BF16": 16.0}


def _bpw_for_scheme(scheme: str) -> float:
    """Bits-per-weight for one tensor's scheme/type-name value.

    F32/F16/BF16 price as literal widths (``_LITERAL_WIDTH_BPW``) before
    anything is routed through the MagicQuant-scheme/ROCmFPX-type vocabulary;
    every other name goes through ``translate_scheme``/``_type_bpw`` as
    before. Raises (propagated from ``translate_scheme`` or ``_type_bpw``)
    for a name that is neither a literal width nor a recognized scheme --
    callers that need a size guard to fail closed rather than silently skip
    must not blanket-catch this.
    """
    literal = _LITERAL_WIDTH_BPW.get(str(scheme).upper())
    if literal is not None:
        return literal
    return _type_bpw(translate_scheme(scheme))


def predict_rendered_tier(config: dict, bf16_gguf: str) -> tuple:
    """Predict which tier band a MagicQuant config will land in once rendered
    into ROCmFPX types.

    Returns ``(predicted_gib, baseline_gib, predicted_tier)``.

    The ROCmFPX family is sparse -- ROCMFP3/4/6/8 at 3.5/4.5/6.5/8.25 bpw,
    with **no 5-bit type**. ``SCHEME_TO_ROCMFPX`` therefore rounds Q5_K *up*
    to Q6_0_ROCMFPX, so a Q5 tier can render larger than the Q6 tier of the
    same model. Measured on Qwen3.6-35B-A3B: mq-q5 came out at 27.51 GiB
    against mq-q6's 26.94 GiB, and measured worse (PPL 7.07 vs 6.77 for
    mq-q4), i.e. strictly dominated on every axis.

    Predicting rather than measuring after the fact matters: a 35B render
    costs several minutes of quantize time, and the resulting file is
    unshippable.

    Bits-per-weight come from the block/size facts of each fork type rather
    than a second hand-maintained table -- see ``magicquant.quant.ggml_facts``.
    """
    from magicquant.gguf.reader import GGUFReader
    from magicquant.gguf.tensor_groups import TensorGroupClassifier

    reader = GGUFReader(bf16_gguf)
    reader.open()
    classifier = TensorGroupClassifier()
    per_group: dict = {}
    try:
        for name in reader.get_tensor_names():
            group = classifier.classify_tensor(name)
            info = reader.get_tensor_info(name)
            count = 1
            for dim in info["shape"]:
                count *= dim
            per_group[group] = per_group.get(group, 0) + count
    finally:
        reader.close()

    total = sum(per_group.values())
    rendered_bits = 0.0
    for group, count in per_group.items():
        scheme = config.get(group)
        if scheme is None:                     # untouched (norms etc.)
            rendered_bits += count * 32.0
            continue
        rendered_bits += count * _type_bpw(translate_scheme(scheme))

    predicted_gib = rendered_bits / 8.0 / 2 ** 30
    baseline_gib = total * 16.0 / 8.0 / 2 ** 30

    from magicquant.quant.tiers import classify_tier
    return predicted_gib, baseline_gib, classify_tier(predicted_gib, baseline_gib)


def predict_rendered_budget(
    tensor_schemes: dict, bf16_gguf: str, fallback_schemes: dict | None = None,
) -> tuple[float, float]:
    """Per-TENSOR analog of ``predict_rendered_tier``, for a v2 budget
    allocation (``{tensor_name: scheme}``, not ``{group: scheme}``).

    ``predict_rendered_tier`` is per-group by construction and cannot price a
    per-tensor map -- a budget allocation can (and typically does) assign two
    tensors in the same group two different schemes, something a per-group
    config has no way to represent.

    Sums ``n_elems * bpw(scheme)`` for each tensor present in
    ``tensor_schemes``; a tensor NOT in it (untouched norms etc.) counts as
    32-bit, the same convention ``predict_rendered_tier`` uses for groups
    absent from its config.

    ``tensor_schemes`` is deliberately generic -- the caller
    (``_quantize_mq_budget``) passes whichever of v2's two per-tensor maps is
    the better size proxy: ``tensor_actual_types`` (v2's own record of the
    type it actually resolved on disk, accounting for ggml-side block-size
    fallback) when present, else the plainly-REQUESTED ``tensor_config``.
    Both maps share the same ``{tensor_name: scheme-or-ggml-type-name}``
    shape, but NOT one uniform vocabulary: most values are MagicQuant scheme
    names or ROCmFPX-native type names, priced via
    ``translate_scheme``/``_type_bpw``'s shared vocabulary, but 1-D
    norms/biases legitimately resolve to bare ``F32``, and a requested
    ``BF16`` tensor can resolve to ``F16`` on disk -- ``F32``/``F16`` are
    literal-width GGUF float types, not MagicQuant schemes (no
    ``QuantizationScheme`` is registered for them), so routing them through
    the scheme vocabulary raises. ``_bpw_for_scheme`` prices those three
    (F32/F16/BF16, case-insensitive) as literal widths first and only falls
    through to ``translate_scheme``/``_type_bpw`` for everything else. Real
    data: a 753-tensor budget block had 228 F32 tensors in both maps plus 40
    F16 in ``tensor_actual_types`` -- this used to raise, silently disabling
    the size guard entirely (see FAIL CLOSED below).

    ``fallback_schemes``, when given, supplies a per-tensor backup value
    (typically the REQUESTED ``tensor_config``, when ``tensor_schemes`` is
    the resolved ``tensor_actual_types``) to retry a tensor whose primary
    value still can't be priced by ``_bpw_for_scheme``. FAIL CLOSED: if BOTH
    the primary and the fallback value for a tensor are unpriceable, this
    raises ``ValueError`` naming that tensor, deliberately NOT swallowed
    here -- a caller using this for a ship/refuse decision must not be able
    to mistake "could not price" for "priced fine and it's small."

    Returns ``(predicted_gib, baseline_gib)`` -- no third ``tier`` element,
    since a budget build claims a GiB target, not a size band, so there is no
    band to classify into.
    """
    from magicquant.gguf.reader import GGUFReader

    fallback_schemes = fallback_schemes or {}
    reader = GGUFReader(bf16_gguf)
    reader.open()
    rendered_bits = 0.0
    total = 0
    try:
        for name in reader.get_tensor_names():
            info = reader.get_tensor_info(name)
            count = 1
            for dim in info["shape"]:
                count *= dim
            total += count
            scheme = tensor_schemes.get(name)
            if scheme is None:                 # untouched (norms etc.)
                rendered_bits += count * 32.0
                continue
            try:
                bpw = _bpw_for_scheme(scheme)
            except Exception as primary_exc:
                fb_scheme = fallback_schemes.get(name)
                if fb_scheme is None:
                    raise ValueError(
                        f"Cannot price tensor {name!r}: {scheme!r} is not a "
                        f"literal width (F32/F16/BF16) or a known "
                        f"MagicQuant/ROCmFPX scheme ({primary_exc}), and no "
                        f"fallback value for this tensor is available."
                    ) from primary_exc
                try:
                    bpw = _bpw_for_scheme(fb_scheme)
                except Exception as fallback_exc:
                    raise ValueError(
                        f"Cannot price tensor {name!r}: neither its primary "
                        f"value {scheme!r} ({primary_exc}) nor its fallback "
                        f"value {fb_scheme!r} ({fallback_exc}) is a literal "
                        f"width or a known MagicQuant/ROCmFPX scheme."
                    ) from fallback_exc
            rendered_bits += count * bpw
    finally:
        reader.close()

    predicted_gib = rendered_bits / 8.0 / 2 ** 30
    baseline_gib = total * 16.0 / 8.0 / 2 ** 30
    return predicted_gib, baseline_gib


def pick_base_type(config: dict) -> str:
    """Pick the positional base ggml type for the quantize call.

    MUST be a quantizing type: llama-quantize with a float base ftype
    (BF16/F16) is a no-op copy that never applies the per-tensor overrides, so
    the whole hybrid would ship uncompressed (learned the hard way — a BF16
    base produced a 69 GB "Q4" with quant size == model size). Every searched
    group has an explicit override, so the base only governs tensors no pattern
    covers (norms, which stay at source precision anyway); pick the
    highest-quality *quantizing* type present so any stray tensor errs toward
    precision. Falls back to a high-bit quantizing base for an all-float tier.
    """
    translated = {translate_scheme(s) for s in config.values()}
    for t in _ROCMFPX_QUALITY_ORDER:
        if t in translated and t not in _NON_QUANTIZING:
            return t
    return _DEFAULT_QUANTIZING_BASE


def build_tensor_type_lines(config: dict, group_patterns: dict) -> list[str]:
    """Emit ``<regex>=<TYPE>`` lines for a per-group config.

    ``config`` maps group letters (E/H/Q/K/O/U/D/X/R/S) to MagicQuant scheme
    names; ``group_patterns`` is MagicQuant's ``TensorGroupClassifier.
    GROUP_PATTERNS`` (ordered dict, first-match-wins). Lines are emitted in the
    classifier's own group order so llama-quantize's first-match regex
    semantics reproduce the classifier's assignment (e.g. the X pattern
    ``ffn_(up|gate|down)_exps`` precedes the U pattern ``ffn_up``, so fused
    expert tensors resolve to X, not U).
    """
    lines: list[str] = []
    for group, patterns in group_patterns.items():
        if group not in config:
            continue  # groups the search didn't vary (N norms, V vision) keep defaults
        ggml_type = translate_scheme(config[group])
        for pat in patterns:
            lines.append(f"{pat}={ggml_type}")
    return lines


def build_tensor_type_lines_per_tensor(tensor_config: dict) -> list[str]:
    """Emit ``<anchored-regex>=<TYPE>`` lines for a v2 PER-TENSOR allocation
    (``{tensor_name: scheme}``, not ``build_tensor_type_lines``'s per-group
    ``{group: scheme}``).

    The ROCmFPX fork's ``--tensor-type-file`` parser splits each line's
    tokens on WHITESPACE and matches the pattern with unanchored
    ``std::regex_search`` -- so every line here must be (a) anchored
    (``^...$``), so a substring of one tensor's name can't accidentally match
    another; (b) regex-escaped, so literal ``.`` in a tensor name (e.g.
    ``blk.0.ffn_up.weight``) doesn't become a wildcard; and (c)
    whitespace-free, or the fork's split would misparse the line entirely.
    Tensor names containing whitespace or ``=`` can't be expressed safely at
    all and are refused loudly rather than silently emitting a line that
    would corrupt or misparse the type file.
    """
    lines: list[str] = []
    for name, scheme in tensor_config.items():
        if any(ch.isspace() for ch in name) or "=" in name:
            raise ValueError(
                f"Tensor name {name!r} contains whitespace or '=' -- the "
                f"ROCmFPX fork's --tensor-type-file parser splits lines on "
                f"whitespace and uses '=' as the pattern/type separator, so "
                f"this name cannot be expressed as a safe line."
            )
        ggml_type = translate_scheme(scheme)
        lines.append(f"^{re.escape(name)}$={ggml_type}")
    return lines


def parse_format_spec(spec: str) -> tuple[str, str]:
    """Split a ``"<format>-<profile>"`` spec into ``(format, profile)``.

    Profile defaults to ``"straight"`` when omitted (e.g. ``"rocmfp3"``).
    Raises ``ValueError`` for an unknown format/profile combination.
    """
    parts = spec.strip().lower().split("-", 1)
    fmt = parts[0]
    profile = parts[1] if len(parts) > 1 else "straight"
    if (fmt, profile) not in FORMAT_TABLE:
        valid = ", ".join(f"{f}-{p}" for f, p in FORMAT_TABLE)
        raise ValueError(f"Unknown ROCmFPX format spec {spec!r} (valid: {valid})")
    return fmt, profile


def _run_quantize_help(quantize_bin: Path) -> str | None:
    """Return ``<quantize_bin> --help``'s stdout, or None if it couldn't be run
    (missing binary, not executable, hung past the timeout). Shared probe seam
    for both family discovery (``_has_full_family``) and per-run type-support
    validation (``validate_types_supported``) -- one subprocess contract, not
    two hand-rolled ones.
    """
    import subprocess

    try:
        return subprocess.run(
            [str(quantize_bin), "--help"], capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


def _has_full_family(quantize_bin: Path) -> bool:
    """True if this ``llama-quantize`` carries the full ROCmFPX family (not
    just a ROCmFP4-only build, e.g. a plain rocmfp4-llama checkout).
    """
    out = _run_quantize_help(quantize_bin)
    if out is None:
        return False
    return all(t in out for t in REQUIRED_TYPES)


def parse_quantize_help_types(help_text: str) -> set[str]:
    """Extract the set of ggml type NAMES a ``llama-quantize`` build actually
    supports from its own ``--help`` output, instead of hand-maintaining a
    local list that can silently drift from the binary (mission: probe
    binaries for facts about themselves rather than shadow them locally).

    The "allowed quantization types" table lists one type per line as
    ``  <numeric-id>  or  <NAME>  :  <description>`` (see the trimmed real
    sample embedded in tests/test_rocmfpx_entry.py). Pure string parsing --
    no dependency on the binary or on any local type-name registry.

    NAMESPACE WARNING (read before touching the numeric ids): the table this
    parses is llama-quantize's own listing of ``LLAMA_FTYPE`` values -- the
    allowed values for the *positional* base-type argument
    (``model-f32.gguf model-quant.gguf <type> [nthreads]``). Those numeric ids
    (100-106, 110-115 on this fork; see the sample table) are LLAMA_FTYPE ids.
    They are NOT the same namespace as the ggml type ids used internally when
    the binary resolves a ``--tensor-type-file`` entry (``<regex>=<NAME>``,
    written by ``build_tensor_type_lines``/``_quantize_mq_hybrid``) -- those
    are looked up by a separate ggml-type-name table inside the binary with
    its own (different) numeric ids. This function only ever extracts and
    returns the NAME string (the regex capture group, ``\\S+`` after "or"),
    never the numeric id, and both ``validate_types_supported`` call sites
    (uniform preset base type + mq-hybrid base type/override types) only ever
    check name membership -- so the two distinct id spaces happen to share
    the same name strings for every type both paths care about today
    (verified against a real full-family build; no false positive), and
    nothing here parses or reuses the ids across the two tables. If a future
    change starts threading a numeric id from this parse through to a
    ``--tensor-type`` or ``--tensor-type-file`` call (instead of a name), stop
    -- that would be conflating LLAMA_FTYPE ids with ggml type ids, two
    different namespaces that just happen to overlap in the ids-discarded,
    names-only path used here.
    """
    return set(re.findall(r"^\s*\d+\s+or\s+(\S+)", help_text, re.MULTILINE))


def validate_types_supported(required_types, quantize_bin: Path) -> None:
    """Raise ``RuntimeError`` if ``quantize_bin --help`` doesn't advertise
    every type in ``required_types``.

    Run BEFORE quantizing so an unsupported target type (a stale/partial
    ROCmFPX build missing a newer fork type) surfaces as a clear, actionable
    message here instead of an opaque llama-quantize failure deep in a run.
    Advisory-on-unknown: if ``--help`` itself can't be run, warn and proceed
    rather than blocking the stage on the probe's own failure. Set
    ``FOUNDRY_SKIP_TYPE_PROBE=1`` to bypass the probe entirely.

    NAMESPACE NOTE: ``required_types`` here (from callers) and the
    ``supported`` set below (from ``parse_quantize_help_types``) are both
    ggml type NAME strings, never LLAMA_FTYPE numeric ids -- see the
    namespace warning on ``parse_quantize_help_types`` above.
    ``required_types`` is used both as the positional base ftype (a
    LLAMA_FTYPE by name) and as ``--tensor-type-file`` override values (a
    ggml type by name); this function's name-only membership check is valid
    for both because it never touches either side's numeric id, only the
    name string each side happens to share.
    """
    import os

    if os.environ.get(SKIP_TYPE_PROBE_ENV) == "1":
        return
    help_text = _run_quantize_help(quantize_bin)
    if help_text is None:
        print(
            f"Warning: could not run {quantize_bin} --help to verify type "
            "support -- proceeding without the probe",
            flush=True,
        )
        return
    supported = parse_quantize_help_types(help_text)
    missing = sorted(t for t in required_types if t not in supported)
    if missing:
        raise RuntimeError(
            f"llama-quantize at {quantize_bin} does not support type(s): "
            f"{', '.join(missing)}. This ROCmFPX build is likely stale or "
            f"missing the required fork commit (pinned: {ROCMFPX_PIN}) -- "
            "rebuild/update the checkout. Set "
            f"{SKIP_TYPE_PROBE_ENV}=1 to bypass this check (not recommended)."
        )


def find_rocmfpx(hint: str = "") -> str | None:
    """Return a ROCmFPX build dir containing a full-family llama-quantize, or None."""
    import os

    candidates = [
        hint,
        os.environ.get("ROCMFPX_PATH", ""),
        str(Path.home() / "ROCmFPX"),
        "./ROCmFPX",
        # Optional extra ROCmFP4-focused sibling build (FOUNDRY_ROCMFPX_ALT_SRC);
        # only usable if it carries the full FP3/FP6/FP8 family too.
        os.environ.get("FOUNDRY_ROCMFPX_ALT_SRC", ""),
    ]
    for p in candidates:
        if not p:
            continue
        pp = Path(p)
        for sub in ("build-strix-rocmfp4/bin/llama-quantize", "build/bin/llama-quantize"):
            qbin = pp / sub
            if qbin.exists() and _has_full_family(qbin):
                return str(pp)
    return None


def _find_rocm_sdk_devel() -> str | None:
    """Locate a ``_rocm_sdk_devel`` pip package (CMake HIP-lang support)
    somewhere on this box, honoring ``ROCM_SDK_DEVEL_PATH`` first.
    """
    import os

    devel = os.environ.get("ROCM_SDK_DEVEL_PATH", "")
    if devel:
        return devel
    for cand in Path("/server").glob("*/*/.venv/lib/*/site-packages/_rocm_sdk_devel"):
        return str(cand)
    return None


def _overlay_missing(dst: Path, src: Path) -> None:
    """Symlink each top-level entry of ``src`` into ``dst`` that ``dst``
    doesn't already have (additive only -- never touches an existing entry).
    """
    if not src.exists():
        return
    for entry in src.iterdir():
        target = dst / entry.name
        if not target.exists():
            target.symlink_to(entry)
            print(f"  overlaid {target} -> {entry}", flush=True)


def _ensure_hip_lang_cmake() -> None:
    """Work around a TheRock pip-ROCm packaging split: ``rocm-sdk-core``
    (this venv's HIP runtime, where ``hipcc`` lives) ships no CMake package
    files or hipBLAS/etc. headers at all -- the CMake support
    (``hip-lang-config.cmake`` and friends) and the missing headers live in
    the separate ``rocm-sdk-devel`` wheel. CMake's own HIP-language detection
    derives the "ROCm root" strictly from ``hipcc``'s location and looks for
    ``hip-lang-config.cmake`` only inside that root (not searchable via
    ``CMAKE_PREFIX_PATH``), so the fix is a symlink overlay, not an env var.

    Best-effort and idempotent: does nothing if no devel package can be found
    anywhere on the box (the build then fails with CMake's/the compiler's own
    clear error rather than silently skipping).
    """
    try:
        import _rocm_sdk_core
    except ImportError:
        return
    core_root = Path(_rocm_sdk_core.__file__).resolve().parent
    devel = _find_rocm_sdk_devel()
    if not devel:
        return
    devel_root = Path(devel)
    _overlay_missing(core_root / "lib", devel_root / "lib")
    _overlay_missing(core_root / "include", devel_root / "include")
    _alias_versioned_libs(core_root / "lib", devel_root / "lib" / "cmake")


def _alias_versioned_libs(core_lib: Path, devel_cmake: Path) -> None:
    """The devel package's *-targets*.cmake files were generated against its
    own build and hardcode exact ``libFOO.so.<version>-<buildhash>`` filenames
    as ``IMPORTED_LOCATION``. This venv's matching ``rocm-sdk-core`` ships the
    same libraries but only under the plain soname (``libFOO.so.<major>``) --
    same binaries (verified: identical file size for libamdhip64), just a
    different wheel-packaging naming convention. Symlink each missing
    hardcoded name to the plain soname that is its prefix, so CMake's
    IMPORTED_LOCATION existence check passes without vendoring or rebuilding
    anything.
    """
    import re

    pattern = re.compile(r'IMPORTED_LOCATION\w*\s+"\$\{_IMPORT_PREFIX\}/lib/([\w.+-]+\.so\.[\w.-]+)"')
    required = set()
    for cmake_file in devel_cmake.rglob("*.cmake"):
        required.update(pattern.findall(cmake_file.read_text(errors="ignore")))

    existing = {p.name for p in core_lib.iterdir() if p.is_file() or p.is_symlink()}
    for name in sorted(required):
        if name in existing:
            continue
        # Longest existing name that is a strict prefix of the required one --
        # e.g. "libamdhip64.so.7" is the real file behind "libamdhip64.so.7.2.53150-aee46ad448".
        candidates = [e for e in existing if name.startswith(e) and e != name]
        if not candidates:
            continue
        real = max(candidates, key=len)
        (core_lib / name).symlink_to(real)
        print(f"  aliased {name} -> {real}", flush=True)


def _build_env() -> dict:
    """Subprocess env for the C++ build.

    ``enable_language(HIP)``'s ROCm-root auto-detection needed the
    ``lib/cmake`` symlink (``_ensure_hip_lang_cmake``); the ordinary
    ``find_package(hip)`` CMake calls that follow it need
    ``_rocm_sdk_core``'s root on ``CMAKE_PREFIX_PATH`` instead -- both are
    needed, for two different CMake lookup mechanisms.
    """
    import os

    env = dict(os.environ)
    try:
        import _rocm_sdk_core
        core_root = str(Path(_rocm_sdk_core.__file__).resolve().parent)
        prefix = env.get("CMAKE_PREFIX_PATH", "")
        env["CMAKE_PREFIX_PATH"] = f"{core_root}{os.pathsep}{prefix}" if prefix else core_root
    except ImportError:
        pass
    # This pip-packaged HIP has no hipconfig executable to auto-detect the
    # platform from; hip-config.cmake falls back to $ENV{HIP_PLATFORM} and
    # hard-errors if neither is set.
    env.setdefault("HIP_PLATFORM", "amd")
    return env


def ensure_rocmfpx(hint: str = "") -> str | None:
    """Find a full-family ROCmFPX build, auto-installing a pinned one if absent.

    Returns the install dir, or None if discovery + install both failed.
    """
    import multiprocessing
    import subprocess

    rocmfpx = find_rocmfpx(hint)
    if rocmfpx:
        return rocmfpx

    install_dir = Path.home() / "ROCmFPX"
    rc = 0
    if (install_dir / ".git").exists():
        print(f"Reusing existing checkout at {install_dir}", flush=True)
    else:
        print("ROCmFPX not found -- auto-installing (pinned commit)...", flush=True)
        rc = subprocess.run(["git", "clone", ROCMFPX_REPO, str(install_dir)]).returncode
        if rc == 0:
            rc = subprocess.run(["git", "checkout", ROCMFPX_PIN], cwd=str(install_dir)).returncode
    if rc == 0:
        _ensure_hip_lang_cmake()
        jobs = str(multiprocessing.cpu_count())
        env = _build_env()
        env["JOBS"] = jobs
        rc = subprocess.run(
            ["scripts/build-strix-rocmfp4-mtp.sh"], cwd=str(install_dir), env=env,
        ).returncode
    quantize_bin = install_dir / "build-strix-rocmfp4" / "bin" / "llama-quantize"
    if rc == 0 and quantize_bin.exists() and _has_full_family(quantize_bin):
        print(f"ROCmFPX installed: {install_dir}", flush=True)
        return str(install_dir)
    print("Error: ROCmFPX install/build failed", flush=True)
    return None


def _disclose_if_lora_adapter_dir(c: Path) -> None:
    """Loudly flag when a resolve_source() candidate is a LoRA ADAPTER
    directory (adapter_model.safetensors + adapter_config.json), not a
    merged model.

    Mirrors ``_magicquant_entry._disclose_if_lora_adapter_dir`` -- see its
    docstring for the incident (rsLoRA audit, 2026-07-28) this fixes.
    Behavior is UNCHANGED (the adapter dir is still returned); this only
    makes the choice loud instead of silent.
    """
    adapter_cfg = c / "adapter_config.json"
    if not adapter_cfg.exists():
        return
    base_model = "<unknown -- adapter_config.json has no base_model_name_or_path>"
    try:
        cfg = json.loads(adapter_cfg.read_text())
        candidate = cfg.get("base_model_name_or_path")
        if candidate:
            base_model = candidate
    except Exception:
        pass
    print(
        f"NOTE: ROCmFPX source {c} is a LoRA ADAPTER directory "
        f"(adapter_config.json + adapter_model.safetensors), not a merged "
        f"model. It will be used as-is, merged onto base model "
        f"'{base_model}' (read from adapter_config.json) wherever "
        f"downstream conversion/quantization expects a full checkpoint. If "
        f"you meant to quantize the fully-merged model instead, run the "
        f"export stage first (produces merged_model/) or point the source "
        f"at that directory explicitly.",
        flush=True,
    )


def resolve_source(override: str, out_dir: Path, pipeline_root: str) -> str | None:
    """Resolve the ROCmFPX source model (reap > heretic > merged > bf16 gguf).

    Mirrors ``_magicquant_entry.resolve_source``. Pure path logic; unit-testable.
    """
    candidates: list[Path] = []
    if override:
        p = Path(override)
        if not p.is_absolute():
            candidates = [out_dir / override, Path(pipeline_root) / override]
        else:
            candidates = [p]
    if not candidates:
        candidates = [out_dir]
    for c in candidates:
        if c.is_dir():
            for sub in ("reap_model", "heretic_model", "merged_model"):
                d = c / sub
                if d.exists() and any(d.glob("*.safetensors")):
                    return str(d)
            if any(c.glob("*.safetensors")):
                _disclose_if_lora_adapter_dir(c)
                return str(c)
            gguf = c / "model-bf16.gguf"
            if gguf.exists():
                return str(gguf)
        elif c.is_file():
            return str(c)
    return None


def _ensure_bf16_gguf(rocmfpx_dir: str, source: str, out_dir: Path,
                       model_name: str | None = None) -> str:
    """Return a BF16 GGUF path for ``source``.

    Converts via ROCmFPX's bundled ``convert_hf_to_gguf.py`` when ``source``
    is a safetensors directory and no cached ``model-bf16.gguf`` already
    exists (reused across stages/runs, matching the existing
    ``Artifacts.bf16_gguf`` convention).

    ``model_name``, when given, is passed through as ``--model-name`` so the
    GGUF's ``general.name`` reflects the real model rather than the
    converter's directory-name fallback (run dirs stage the checkpoint under
    a literal ``source/`` directory, which otherwise leaks into the metadata
    as ``general.name = "Source"``). ``None`` preserves old behavior.
    """
    try:
        from conversion_source import bf16_conversion_policy, cached_bf16_matches, run_bf16_conversion
    except ImportError:
        from .conversion_source import bf16_conversion_policy, cached_bf16_matches, run_bf16_conversion

    if source.endswith(".gguf"):
        return source

    cached = out_dir / "model-bf16.gguf"
    policy = bf16_conversion_policy(source)
    if cached_bf16_matches(cached, policy):
        print(f"Reusing cached BF16 GGUF: {cached}", flush=True)
        return str(cached)
    if cached.exists():
        print("Cached BF16 GGUF lacks a matching Qwen MTP conversion receipt; reconverting", flush=True)

    # The converter lives in the llama.cpp source root, but rocmfpx_dir is
    # usually a build subdir (e.g. <src>/build-strix-rocmfp4). Check the dir,
    # its bin/, and walk up to the source root.
    d = Path(rocmfpx_dir)
    convert_script = None
    for c in [d / "convert_hf_to_gguf.py", d / "bin" / "convert_hf_to_gguf.py",
              *[p / "convert_hf_to_gguf.py" for p in list(d.parents)[:4]]]:
        if c.exists():
            convert_script = c
            break
    if convert_script is None:
        raise RuntimeError(
            f"convert_hf_to_gguf.py not found near {rocmfpx_dir} "
            "(needed to convert safetensors -> BF16 GGUF)"
        )
    print(f"Converting {source} -> {cached} (BF16)...", flush=True)
    argv = [
        sys.executable, str(convert_script), source,
        "--outfile", str(cached), "--outtype", "bf16",
    ]
    if model_name:
        argv += ["--model-name", model_name]
    run_bf16_conversion(argv, cached, policy)
    return str(cached)


def _refusal_key_for_spec(spec: str, out_dir: Path) -> str | None:
    """Map a requested format spec to the ``_refusals.json`` key that would
    disclose its refusal, mirroring the same tier/key resolution ``run()``'s
    own quantize loop uses -- so a spec is only ever considered "disclosed"
    via the exact key its own quantize path would have recorded under.

    Returns ``None`` when the spec has no possible key at all:

    - A uniform preset (``parse_mq_spec`` returns ``None``, e.g.
      ``rocmfp4-agent``) never writes a refusal record -- see
      ``_quantize_preset`` and the memo's "Uniform presets can never satisfy
      the predicate" note. Correctly always falls through to undisclosed.
    - A bare ``mq-budget`` spec whose ``BUDGET-*`` key can't be resolved
      (missing/malformed ``search_results.json``, zero or multiple
      ``BUDGET-*`` tiers) has no key to look up either -- also correctly
      undisclosed, the same fail-closed direction ``_resolve_budget_key``
      itself takes.
    """
    tier = parse_mq_spec(spec)
    if tier is None:
        return None
    if tier == "BUDGET" or tier.startswith("BUDGET-"):
        try:
            return _resolve_budget_key(out_dir, tier)
        except (FileNotFoundError, KeyError, ValueError):
            return None
    return tier


def run(cfg_path: str | None = None) -> None:
    if cfg_path is None:
        cfg_path = sys.argv[1]
    cfg = parse_config(cfg_path)

    core_path = str(Path(cfg["pipeline_root"]) / "core")
    if core_path not in sys.path:
        sys.path.insert(0, core_path)

    rocmfpx_dir = ensure_rocmfpx(cfg.get("rocmfpx_hint", ""))
    if not rocmfpx_dir:
        print("Error: ROCmFPX not available (build failed) -- aborting", flush=True)
        sys.exit(1)
    print(f"ROCmFPX: {rocmfpx_dir}", flush=True)

    out_dir = Path(cfg["out_abs_str"])
    source = resolve_source(cfg.get("source_override", ""), out_dir, cfg["pipeline_root_str"])
    if not source:
        print(
            "Error: no source model found. Enable Export/MagicQuant or set a "
            "Source Model path in ROCmFPX config.",
            flush=True,
        )
        sys.exit(1)
    print(f"ROCmFPX source: {source}", flush=True)

    bf16_gguf = _ensure_bf16_gguf(rocmfpx_dir, source, out_dir, cfg.get("model_name"))

    quantize_bin = Path(rocmfpx_dir) / "build-strix-rocmfp4" / "bin" / "llama-quantize"
    rocmfpx_out_dir = out_dir / "rocmfpx"
    rocmfpx_out_dir.mkdir(parents=True, exist_ok=True)

    formats = json.loads(cfg["formats_json"])
    imatrix = cfg.get("imatrix", "")
    model_name = cfg["model_name"]
    allow_requantize = cfg.get("allow_requantize", False)
    allow_partial = cfg.get("allow_partial", False)


    produced = []
    built_specs = []
    for spec in formats:
        tier = parse_mq_spec(spec)
        if tier is not None and (tier == "BUDGET" or tier.startswith("BUDGET-")):
            # A per-tensor v2 allocation cannot be read as a per-group
            # config, so BUDGET/BUDGET-* specs get their own quantize path
            # rather than _quantize_mq_hybrid's per-group one.
            out_path = _quantize_mq_budget(
                spec, tier, out_dir, rocmfpx_out_dir, model_name,
                quantize_bin, bf16_gguf, imatrix, allow_requantize,
            )
        elif tier is not None:
            out_path = _quantize_mq_hybrid(
                spec, tier, out_dir, rocmfpx_out_dir, model_name,
                quantize_bin, bf16_gguf, imatrix, allow_requantize,
            )
        else:
            out_path = _quantize_preset(
                spec, rocmfpx_out_dir, model_name, quantize_bin, bf16_gguf, imatrix,
                allow_requantize,
            )
        if out_path is not None:
            produced.append(out_path)
            built_specs.append(spec)

    # Disclosure predicate (docs/decisions/rocmfpx-stage-failure-handling.md,
    # "Option D"): `produced == []` is NOT synonymous with "cleanly refused".
    # A requested format that failed silently (no _refusals.json entry -- a
    # typo'd spec, a stale fork build missing a type, a quantizer crash, ...)
    # must always abort, flag or no flag. --allow-partial only ever licenses
    # continuing past gaps that are *disclosed* -- never past silent ones.
    #
    # Keyed by re-reading _refusals.json after the loop rather than plumbing
    # reason codes back through the three _quantize_* helpers: testing the
    # disclosure channel itself (what a public model card actually renders
    # from) is stronger than testing a parallel in-memory signal that could
    # pass this gate while the card still had a silent gap.
    requested = set(formats)
    built = set(built_specs)
    missing = requested - built
    disclosed = set()
    if missing:
        try:
            from publish_records import read_refusals
        except ImportError:  # pragma: no cover - when imported as the `core` package
            from core.publish_records import read_refusals
        refusals = read_refusals(rocmfpx_out_dir, family=ROCMFPX_FAMILY)
        refusal_keys = {r.get("tier") for r in refusals}
        for spec in missing:
            key = _refusal_key_for_spec(spec, out_dir)
            if key is not None and key in refusal_keys:
                disclosed.add(spec)
    undisclosed = missing - disclosed

    if undisclosed:
        # Regardless of --allow-partial: a licence to ship an incomplete
        # ladder is never a licence to ignore errors.
        print(
            "Error: requested ROCmFPX format(s) failed with no disclosed "
            f"refusal record in {REFUSALS_FILENAME}: {sorted(undisclosed)} "
            "-- aborting. --allow-partial only covers cleanly-disclosed "
            "gaps, never silent failures.",
            flush=True,
        )
        sys.exit(1)

    if not produced:
        # Every requested format was cleanly refused with a disclosed record
        # (a deliberate band/budget guard) -- nothing to ship this run.
        if not allow_partial:
            print("Error: no ROCmFPX GGUF files produced", flush=True)
            sys.exit(1)
        print(
            "Warning: no ROCmFPX GGUF files produced, but every requested "
            f"format's refusal is disclosed in {REFUSALS_FILENAME} -- "
            "continuing past ROCmFPX under --allow-partial. Upload will "
            "proceed without a ROCmFPX repo split.",
            flush=True,
        )
    print(f"Generated {len(produced)} ROCmFPX GGUF files", flush=True)

    # Post-generation PPL smoke gate (mirrors _magicquant_entry.run's -- see
    # ppl_smoke module docstring for the incident this closes). Advisory on
    # unknown binary/corpus; a completed run that comes back pathological
    # hard-fails the stage before upload.
    #
    # smoke_reasons captures each FAILED file's reason via the log callback
    # (rather than re-running the smoke test) so the file can be quarantined
    # with its actual failure reason recorded (Foundry #2) -- upload discovers
    # GGUFs by glob("*.gguf") with no smoke-status filter, so a failed file
    # left in place is publishable by any later upload-only run.
    perplexity_bin = ppl_smoke.find_perplexity_bin(rocmfpx_dir)
    smoke_reasons: dict[str, str] = {}

    def _smoke_log(msg: str, _reasons=smoke_reasons) -> None:
        print(msg, flush=True)
        prefix = "PPL smoke test FAILED: "
        if msg.startswith(prefix):
            name, _, reason = msg[len(prefix):].partition(" -- ")
            _reasons[name] = reason

    failed = [p for p in produced if not ppl_smoke.smoke_test_gguf(perplexity_bin, Path(p), log=_smoke_log)]
    if failed:
        for p in failed:
            path = Path(p)
            reason = smoke_reasons.get(path.name, "PPL smoke test failed (reason unavailable)")
            ppl_smoke.quarantine_gguf(path, reason)
        print(
            f"Error: PPL smoke test FAILED for {len(failed)}/{len(produced)} "
            f"file(s): {[Path(p).name for p in failed]} -- aborting before "
            f"upload. Override with {ppl_smoke.SKIP_ENV}=1 if this is a known "
            "false positive (not recommended).",
            flush=True,
        )
        sys.exit(1)

    print("PIPELINE_STAGE_COMPLETE=rocmfpx", flush=True)


def _quantize_cmd_base(quantize_bin, allow_requantize: bool = False) -> list[str]:
    """Base llama-quantize argv: the binary, plus --allow-requantize (double-
    quantization of an already-quantized source) when opted in. llama-quantize
    flags must precede its positionals, so this goes first; pure/testable.
    """
    cmd = [str(quantize_bin)]
    if allow_requantize:
        cmd.append("--allow-requantize")
    return cmd


# The LM head (`output.weight`) is kept at full precision in uniform presets.
#
# WHY (2026-08-04): our published Fable-Fusion Q8_0_ROCMFPX quantized the head
# with everything else, while every reference build of the same base protects
# it -- DavidAU's NEO-MAX Q8 keeps `output.weight` at BF16 and documents it
# ("the output tensor (10-20% of output) was modified to full precision").
# The head emits the logits, so its error lands straight on token
# probabilities and thus on sampling behavior; the reported symptom was
# shorter, blander generations. It is ~4.7% of parameters but was sitting at
# the file's LOWEST precision.
#
# Uniform presets are the only path that needed this: mq-* hybrid builds
# already get per-group precision for the head from MagicQuant's `H` group.
DEFAULT_HEAD_TYPE = "bf16"

# Bodies already at or above 16-bit need no protection -- and forcing bf16 on
# an f32 body would DOWNGRADE the head.
_FULL_PRECISION_TYPES = {"bf16", "f16", "f32"}


def _preset_quantize_cmd(quantize_bin, allow_requantize, imatrix, bf16_gguf,
                         out_path, ggml_type, head_type=DEFAULT_HEAD_TYPE):
    """Build the uniform-preset llama-quantize argv.

    Factored out of ``_quantize_preset`` so the head-precision policy is
    testable without spawning the binary. Options must precede the
    ``in out type`` positionals or llama-quantize misparses them.
    """
    cmd = _quantize_cmd_base(quantize_bin, allow_requantize)
    if imatrix:
        cmd += ["--imatrix", imatrix]
    if head_type and ggml_type.lower() not in _FULL_PRECISION_TYPES:
        cmd += ["--output-tensor-type", head_type]
    cmd += [str(bf16_gguf), str(out_path), ggml_type]
    return cmd


def _quantize_preset(spec, out_dir, model_name, quantize_bin, bf16_gguf, imatrix,
                     allow_requantize=False, head_type=DEFAULT_HEAD_TYPE):
    """Run one uniform-preset quantize pass (rocmfp4-agent etc.)."""
    try:
        fmt, profile = parse_format_spec(spec)
    except ValueError as e:
        print(f"Warning: skipping ROCmFPX format {spec!r}: {e}", flush=True)
        return None
    ggml_type = FORMAT_TABLE[(fmt, profile)]
    try:
        validate_types_supported({ggml_type}, quantize_bin)
    except RuntimeError as e:
        print(f"Error: skipping ROCmFPX format {spec!r}: {e}", flush=True)
        return None
    out_path = out_dir / f"{model_name}-{ggml_type}.gguf"
    cmd = _preset_quantize_cmd(quantize_bin, allow_requantize, imatrix,
                               bf16_gguf, out_path, ggml_type, head_type)
    if "--output-tensor-type" in cmd:
        print(f"  keeping output.weight at {head_type} (head precision policy)",
              flush=True)
    print(f"Quantizing {spec} ({ggml_type})...", flush=True)
    if not _run_quantize_atomic(cmd, out_path, f"{spec} ({ggml_type})"):
        return None
    print(f"  {out_path.name} ({out_path.stat().st_size / 1e9:.1f} GB)", flush=True)
    return out_path


def _validate_quantized_gguf(path: Path) -> None:
    """Check bounded GGUF structure without interpreting fork tensor types.

    This checks tables, alignment and minimum payload spans, not numerical
    quality or the exact encoded byte count of every custom tensor type.
    """
    import math
    import struct

    size = path.stat().st_size
    scalar_widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4,
                     6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with path.open("rb") as handle:
        def read(n):
            if n > size - handle.tell():
                raise ValueError("truncated GGUF header or table")
            data = handle.read(n)
            if len(data) != n:
                raise ValueError("truncated GGUF header or table")
            return data

        def integer(fmt):
            return struct.unpack(fmt, read(struct.calcsize(fmt)))[0]

        def skip(n):
            if n > size - handle.tell():
                raise ValueError("GGUF string/array exceeds file size")
            handle.seek(n, 1)

        def string(key=False):
            length = integer("<Q")
            if key and length <= 64:
                return read(length)
            skip(length)
            return None

        remaining_items = 4_000_000

        def skip_value(kind, depth=0):
            nonlocal remaining_items
            if kind in scalar_widths:
                skip(scalar_widths[kind])
            elif kind == 8:
                string()
            elif kind == 9:
                if depth >= 4:
                    raise ValueError("GGUF array nesting exceeds validation limit")
                subtype, count = integer("<I"), integer("<Q")
                minimum = scalar_widths.get(subtype, {8: 8, 9: 12}.get(subtype))
                if minimum is None or count > (size - handle.tell()) // minimum:
                    raise ValueError("invalid GGUF array type or count")
                if subtype in scalar_widths:
                    skip(count * minimum)
                else:
                    remaining_items -= count
                    if remaining_items < 0:
                        raise ValueError("GGUF metadata exceeds validation limit")
                    for _ in range(count):
                        skip_value(subtype, depth + 1)
            else:
                raise ValueError("invalid GGUF metadata value type")

        magic, version, tensor_count, metadata_count = struct.unpack("<4sIQQ", read(24))
        if magic != b"GGUF" or version not in (2, 3) or not tensor_count:
            raise ValueError("invalid GGUF header")
        if (tensor_count > 1_000_000 or metadata_count > 1_000_000
                or 24 + tensor_count * 32 + metadata_count * 13 > size):
            raise ValueError("GGUF table counts exceed file size or validation limit")

        alignment = 32
        for _ in range(metadata_count):
            key, kind = string(key=True), integer("<I")
            if key == b"general.alignment":
                if kind != 4:
                    raise ValueError("invalid GGUF alignment value type")
                alignment = integer("<I")
                if not alignment or alignment & (alignment - 1):
                    raise ValueError("invalid GGUF alignment")
            else:
                skip_value(kind)

        tensors = []
        for _ in range(tensor_count):
            name_length = integer("<Q")
            if not name_length:
                raise ValueError("empty GGUF tensor name")
            skip(name_length)
            dimensions = integer("<I")
            if not 1 <= dimensions <= 4:
                raise ValueError("invalid GGUF tensor dimension count")
            shape = [integer("<Q") for _ in range(dimensions)]
            elements = math.prod(shape)
            if not all(shape) or elements > size * 8:
                raise ValueError("invalid GGUF tensor dimensions")
            integer("<I")  # Opaque GGML type: ROCmFPX extends the stock enum.
            offset = integer("<Q")
            if offset % alignment:
                raise ValueError("unaligned GGUF tensor offset")
            # All supported GGML encodings use at least one bit per weight.
            tensors.append((offset, (elements + 7) // 8))

        data_start = (handle.tell() + alignment - 1) // alignment * alignment
        tensors.sort()
        for index, (offset, minimum_bytes) in enumerate(tensors):
            end = (data_start + tensors[index + 1][0]
                   if index + 1 < len(tensors) else size)
            if data_start + offset + minimum_bytes > min(end, size):
                raise ValueError("GGUF tensor payload is missing, overlapping or truncated")


def _run_quantize_atomic(cmd: list[str], out_path: Path, spec: str) -> bool:
    """Publish a native quantizer output only after success and structural checks.

    Both callers end argv with ``input output type``. Staging beside the
    destination keeps replacement atomic and partial files outside upload's
    ``*.gguf`` discovery. Validation deliberately avoids interpreting
    fork-specific tensor types; inference/smoke validation still runs later.
    """
    import signal
    import stat
    import subprocess
    import uuid

    pending = None
    try:
        candidate = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.partial")
        # Exclusive creation honors the process umask for a new output.
        with candidate.open("xb"):
            pending = candidate
        staged_cmd = [*cmd[:-2], str(pending), cmd[-1]]
        rc = subprocess.run(staged_cmd).returncode
        if rc != 0:
            reason = f"exit {rc}"
            if rc < 0:
                try:
                    name = signal.Signals(-rc).name
                except ValueError:
                    name = "unknown signal"
                reason = f"signal {-rc} ({name})"
                if rc == -signal.SIGKILL:
                    reason += "; check system logs for OOM or external termination"
            print(f"Warning: {spec} quantize failed ({reason})", flush=True)
            return False

        _validate_quantized_gguf(pending)
        if out_path.exists():
            pending.chmod(stat.S_IMODE(out_path.stat().st_mode))
        pending.replace(out_path)
        return True
    except (OSError, ValueError) as exc:
        print(f"Warning: {spec} quantize failed ({exc})", flush=True)
        return False
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _load_mq_tier_config(out_dir: Path, tier: str) -> dict:
    """Read the per-group config for ``tier`` from MagicQuant's search results.

    Raises with an actionable message if the file or tier is missing.

    Compatibility: a search_results.json written before MagicQuant's 2026-07
    TIER_SCHEME_VERSION fix has no ``tier_scheme_version`` field and its
    tier labels follow the OLD, wider size-ratio boundaries (e.g. its "Q5"
    entry can actually be Q6_K-sized -- see magicquant.quant.tiers' module
    docstring). The config STILL LOADS -- the per-group scheme mapping
    stored under a tier key is unaffected by which boundaries produced the
    label -- but a non-fatal warning is printed so an ``mq-<tier>`` ROCmFPX
    build (whose OUTPUT FILENAME bakes the tier string in, e.g.
    "...-MQ-Q5.gguf") doesn't silently ship a file whose name no longer
    matches what that tier means under the current scheme.
    """
    results_path = out_dir / "magicquant" / "search_results.json"
    if not results_path.exists():
        raise FileNotFoundError(
            f"MagicQuant search_results.json not found at {results_path}. "
            f"Run the MagicQuant stage first (it now persists results from "
            f"both search paths), or drop the mq-* formats."
        )
    data = json.loads(results_path.read_text())

    # Lazy import (magicquant is a heavier optional dependency; every other
    # magicquant touchpoint in this module imports it function-local too --
    # see _quantize_mq_hybrid).
    from magicquant.quant.tiers import CURRENT_TIER_SCHEME_VERSION, tier_scheme_version

    version = tier_scheme_version(data)
    if version < CURRENT_TIER_SCHEME_VERSION:
        print(
            f"Warning: {results_path} was written under tier_scheme_version="
            f"{version} (current: {CURRENT_TIER_SCHEME_VERSION}) -- its tier "
            f"labels follow OLDER, wider size-ratio boundaries. The "
            f"requested tier {tier!r} config still loads correctly, but the "
            f"resulting mq-{tier} filename may not match what {tier!r} "
            f"means under the current scheme (e.g. an old 'Q5' can be "
            f"Q6_K-sized). Disclose this on the model card, or re-run the "
            f"MagicQuant search for labels matching current semantics.",
            flush=True,
        )

    tiered = data.get("tiered") or {}
    if tier not in tiered:
        raise KeyError(
            f"Tier {tier!r} not in search_results.json (have: "
            f"{sorted(tiered)}). Use one of those or re-run the search."
        )
    config = tiered[tier].get("config")
    if not config:
        raise KeyError(f"Tier {tier!r} has no 'config' in search_results.json")
    return config


def _resolve_budget_key(out_dir: Path, requested: str) -> str:
    """Resolve an ``mq-budget``/``mq-budget=<KEY>`` spec (``parse_mq_spec``'s
    ``"BUDGET"`` sentinel or a literal key) against the ``BUDGET-*``
    pseudo-tier keys actually present in ``search_results.json``.

    ``requested == "BUDGET"`` (bare ``mq-budget``): exactly one ``BUDGET-*``
    key must be present -- zero or multiple are both a loud error, since
    silently picking one would build the wrong budget target. An explicit
    ``requested`` (from ``mq-budget=<KEY>``) must name a key that actually
    exists.
    """
    results_path = out_dir / "magicquant" / "search_results.json"
    if not results_path.exists():
        raise FileNotFoundError(
            f"MagicQuant search_results.json not found at {results_path}. "
            f"Run the MagicQuant stage with a size-target (budget_gib) "
            f"search first, or drop the mq-budget format."
        )
    data = json.loads(results_path.read_text())
    tiered = data.get("tiered") or {}
    budget_keys = sorted(k for k in tiered if k.startswith("BUDGET-"))

    if requested != "BUDGET":
        if requested in tiered:
            return requested
        raise KeyError(
            f"Budget tier {requested!r} not in search_results.json (available "
            f"BUDGET-* tiers: {budget_keys or 'none'}). Use one of those, or "
            f"re-run the MagicQuant budget search."
        )

    if len(budget_keys) == 1:
        return budget_keys[0]
    if not budget_keys:
        raise FileNotFoundError(
            f"No BUDGET-* tier found in {results_path} (have: "
            f"{sorted(tiered)}). Run the MagicQuant stage with a budget_gib "
            f"size target first, or drop the mq-budget format."
        )
    raise ValueError(
        f"Multiple BUDGET-* tiers in {results_path}: {budget_keys}. Specify "
        f"which one with mq-budget=<KEY>, e.g. mq-budget={budget_keys[0]}."
    )


def _load_mq_budget_block(out_dir: Path, key: str) -> dict:
    """Read the full interchange block for a resolved ``BUDGET-*`` pseudo-tier
    key (written by ``magicquant.v2.interchange.write_interchange_block``).

    Unlike ``_load_mq_tier_config`` (which returns only the per-group
    ``config`` projection), a budget block also carries the exact per-tensor
    allocation (``tensor_config``) and the requested size (``budget_bytes``)
    that ``_quantize_mq_budget`` needs.
    """
    results_path = out_dir / "magicquant" / "search_results.json"
    if not results_path.exists():
        raise FileNotFoundError(
            f"MagicQuant search_results.json not found at {results_path}."
        )
    data = json.loads(results_path.read_text())
    tiered = data.get("tiered") or {}
    if key not in tiered:
        raise KeyError(
            f"Budget tier {key!r} not in search_results.json (have: "
            f"{sorted(tiered)}). Use one of those or re-run the budget search."
        )
    return tiered[key]


REFUSALS_FILENAME = "_refusals.json"

# The one family this module ever produces refusals for. Every real caller
# writes into ``<out>/rocmfpx/`` -- a directory whose name IS this literal
# string -- see ``_record_refusal``'s per-family-dir contract note.
ROCMFPX_FAMILY = "rocmfpx"


def _rewrite_refusals(rocmfpx_out_dir: Path, tier: str, family: str,
                       entry: dict | None) -> None:
    """Set (``entry``) or clear (``None``) this (tier, family)'s refusal record.

    Advisory-only: a failure here (unwritable dir, races, disk full, a
    hand-mangled file) must never fail an otherwise-successful build, so every
    failure mode is caught and logged rather than raised.
    """
    record_path = rocmfpx_out_dir / REFUSALS_FILENAME
    try:
        existing = []
        if record_path.exists():
            try:
                existing = json.loads(record_path.read_text())
                if not isinstance(existing, list):
                    raise ValueError(f"expected a list, got {type(existing).__name__}")
            except (ValueError, UnicodeDecodeError) as exc:
                # Loud, because the discarded content is disclosure: an
                # unreadable file used to be silently replaced, which is how a
                # previously-recorded refusal could vanish with nothing said --
                # the same "disclosed nowhere" failure this record exists to fix.
                print(
                    f"Warning: {record_path} is unreadable ({type(exc).__name__}: "
                    f"{exc}); starting a fresh record. Any refusal it held is "
                    f"lost -- re-run the build to regenerate it.",
                    flush=True,
                )
                existing = []

        kept = [
            e for e in existing
            if not (isinstance(e, dict) and e.get("tier") == tier
                     and e.get("family") == family)
        ]
        if entry is not None:
            kept.append(entry)
        elif len(kept) == len(existing):
            return      # nothing recorded for this tier; no need to touch the file

        if kept:
            rocmfpx_out_dir.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(kept, indent=2) + "\n")
        elif record_path.exists():
            record_path.unlink()
    except Exception as exc:  # noqa: BLE001 -- advisory, never blocks a valid build
        verb = "record" if entry is not None else "clear"
        print(
            f"Warning: could not {verb} refusal of {family} {tier} to "
            f"{record_path}: {type(exc).__name__}: {exc}",
            flush=True,
        )


def _record_refusal(rocmfpx_out_dir: Path, *, tier: str, family: str, reason: str,
                     predicted_gib: float, baseline_gib: float,
                     predicted_band: str, claimed_band: str,
                     rule: str = "band",
                     requested_budget_gib: float | None = None) -> None:
    """Append a build-time refusal to ``<out>/rocmfpx/_refusals.json``.

    The "Refusing mq-qN: ..." log line above used to be the ONLY trace of a
    band-guard refusal, and the publish stage recovered it by regex-scraping
    run logs -- which breaks the moment logs are rotated, cleaned up (cleanup
    DOES delete logs), or reworded. This is the machine-readable twin, read by
    ``_publish_tiers.find_refusals()`` in preference to the logs: a refusal
    record a public model card can still render after the log that produced it
    is gone.

    ``reason`` is the CARD-voice sentence, not the log line -- the consumer
    renders it as "- **Q5** -- <reason>", where a "Refusing mq-q5: " prefix
    would put build-log imperative voice on a public page and name the tier
    twice. The log line is that same sentence with the prefix prepended, so
    the human- and machine-readable copies still cannot drift.

    Idempotent -- re-running a build replaces this tier's entry rather than
    duplicating it, keyed on (tier, family) since a future non-ROCmFPX family
    could in principle share this file.

    BINDING per-family-dir contract: a record is only ever found again by
    ``hf_upload._find_refused_tiers``, which calls
    ``core.publish_records.read_refusals(parent, family=parent.name)`` --
    i.e. it filters strictly on ``family == <the directory's own name>``. A
    record whose ``family`` disagrees with the directory it was written into
    is therefore invisible to every real reader, not merely mislabeled --
    this is the "exact CRITICAL we already fixed once" shape (a disclosure
    that exists on disk but that nothing reading the repo will ever surface).
    This module's own ``rocmfpx_out_dir`` IS the ROCmFPX family's directory
    (name == ``ROCMFPX_FAMILY``), so passing any other ``family`` for it is a
    caller bug: raises rather than writing an unreachable record. (A
    hypothetical future SHARED refusals file keyed on (tier, family) alone,
    instead of one file per family directory, would silently break this --
    don't build that without updating the reader to match.)

    ``rule``/``requested_budget_gib`` are ADDITIVE, for a BUDGET (size-target)
    refusal: ``rule="budget"`` plus the requested GiB target lets the
    consumer tell a size-guard refusal from a band-guard one. They are
    omitted from the record entirely (not written as ``"rule": "band"`` /
    ``"requested_budget_gib": null``) when left at their defaults, so every
    existing band-guard caller's record keeps its exact original shape --
    this is what makes the change additive rather than a schema break.
    """
    if rocmfpx_out_dir.name == ROCMFPX_FAMILY and family != ROCMFPX_FAMILY:
        raise ValueError(
            f"_record_refusal({rocmfpx_out_dir!s}, family={family!r}, ...): "
            f"this directory IS the {ROCMFPX_FAMILY!r} family directory (by "
            f"name), so family must be {ROCMFPX_FAMILY!r} too -- a mismatched "
            f"family would write a record that read_refusals(parent, "
            f"family=parent.name) can never find again. Refusing to write "
            f"rather than silently producing an unreachable disclosure."
        )
    record = {
        "tier": tier,
        "family": family,
        "reason": reason,
        "predicted_gib": predicted_gib,
        "baseline_gib": baseline_gib,
        "predicted_band": predicted_band,
        "claimed_band": claimed_band,
    }
    if rule != "band":
        record["rule"] = rule
    if requested_budget_gib is not None:
        record["requested_budget_gib"] = requested_budget_gib
    _rewrite_refusals(rocmfpx_out_dir, tier, family, record)


def _clear_refusal(rocmfpx_out_dir: Path, *, tier: str, family: str) -> None:
    """Drop a stale refusal once that tier actually builds.

    A refusal depends on the MagicQuant config it was predicting against, so a
    re-search can make a previously-refused tier buildable. Without this the
    record keeps asserting "Q5 was not built" while the Q5 GGUF sits next to
    it -- which is bug #2 (a card calling a tier unpublished with the file
    right there in the repo) rebuilt inside the mechanism meant to prevent it,
    and worse than the log scrape it replaced: a durable JSON asserts it
    forever, where a deleted log at least went quiet.
    """
    _rewrite_refusals(rocmfpx_out_dir, tier, family, None)


def _run_ttf_quantize(*, spec, key, lines, base_type, rocmfpx_out_dir, model_name,
                      quantize_bin, bf16_gguf, imatrix, allow_requantize):
    """Write a ``--tensor-type-file`` and drive llama-quantize with it.

    Shared tail of ``_quantize_mq_hybrid`` (per-group, ``key`` == tier) and
    ``_quantize_mq_budget`` (per-tensor, ``key`` == budget key). The two
    paths differ only in how ``lines``/``key`` are produced upstream; this is
    the part that must never drift between them -- in particular the output
    filename formula (``{model_name}-ROCMFPX-MQ-{key}.gguf``), which is what
    the publish stage keys on to find the file it's grading.
    """
    rocmfpx_out_dir.mkdir(parents=True, exist_ok=True)
    type_file = rocmfpx_out_dir / f"_ttf-mq-{key}.txt"
    type_file.write_text("\n".join(lines) + "\n")
    out_path = rocmfpx_out_dir / f"{model_name}-ROCMFPX-MQ-{key}.gguf"

    cmd = _quantize_cmd_base(quantize_bin, allow_requantize)
    cmd += ["--tensor-type-file", str(type_file)]
    if imatrix:
        cmd += ["--imatrix", imatrix]
    cmd += [str(bf16_gguf), str(out_path), base_type]
    if not _run_quantize_atomic(cmd, out_path, spec):
        return None
    print(f"  {out_path.name} ({out_path.stat().st_size / 1e9:.1f} GB)", flush=True)
    # This key built, so a refusal an earlier run recorded for it is stale.
    _clear_refusal(rocmfpx_out_dir, tier=key, family=ROCMFPX_FAMILY)
    return out_path


def _quantize_mq_hybrid(spec, tier, out_dir, rocmfpx_out_dir, model_name,
                        quantize_bin, bf16_gguf, imatrix, allow_requantize=False):
    """Produce a ROCmFPX hybrid matching MagicQuant's per-group config for ``tier``.

    Translates each group's MagicQuant scheme to a ROCmFPX-family type and
    drives llama-quantize with a per-tensor override file so the AMD-native
    formats land exactly where MagicQuant's search placed each precision.
    """
    try:
        from magicquant.gguf.tensor_groups import TensorGroupClassifier
    except ImportError as e:
        print(
            f"Error: mq-hybrid format {spec!r} needs the magicquant package "
            f"(pip install -e ../MagicQuant): {e}",
            flush=True,
        )
        return None

    try:
        config = _load_mq_tier_config(out_dir, tier)

        # A tier name is a SIZE BAND. If rendering this config into the sparse
        # ROCmFPX family lands it in a different band, the artifact would be
        # mislabelled no matter how it is named -- refuse before spending the
        # quantize. Checked by prediction, not by a hardcoded "q5 is bad" rule,
        # so it also catches whatever the next sparse family or new scheme does.
        try:
            pred_gib, base_gib, pred_tier = predict_rendered_tier(config, bf16_gguf)
            if pred_tier != tier:
                # Built once and reused for both the human-readable log line
                # (byte-identical to before -- find_refusals' regex and other
                # things match on it) and the machine-readable record below,
                # so the two can never drift. The record stores the sentence
                # WITHOUT the "Refusing {spec}: " prefix, because a card
                # renders it as "- **Q5** -- <reason>" and the prefix would put
                # build-log voice on a public page.
                refusal_reason = (
                    f"rendering MagicQuant's {tier} config into "
                    f"ROCmFPX types predicts {pred_gib:.2f} GiB against a "
                    f"{base_gib:.2f} GiB BF16 baseline (ratio "
                    f"{pred_gib / base_gib:.4f}), which is the {pred_tier} band, "
                    f"not {tier}."
                )
                print(f"Refusing {spec}: {refusal_reason}", flush=True)
                print(
                    f"  The ROCmFPX family has no type between "
                    f"{4.5:.1f} and {6.5:.1f} bpw, so schemes round to the "
                    f"nearest available and a tier can render outside its own "
                    f"band. Skipping rather than shipping a mislabelled file.",
                    flush=True,
                )
                _record_refusal(
                    rocmfpx_out_dir,
                    tier=tier,
                    family=ROCMFPX_FAMILY,
                    reason=refusal_reason,
                    predicted_gib=pred_gib,
                    baseline_gib=base_gib,
                    predicted_band=pred_tier,
                    claimed_band=tier,
                )
                return None
        except Exception as exc:  # noqa: BLE001 -- advisory, never blocks a valid build
            print(f"  (tier-band prediction unavailable: {exc})", flush=True)

        group_patterns = TensorGroupClassifier.GROUP_PATTERNS
        lines = build_tensor_type_lines(config, group_patterns)
        base_type = pick_base_type(config)
        required_types = {base_type} | {translate_scheme(s) for s in config.values()}
        validate_types_supported(required_types, quantize_bin)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as e:
        print(f"Error ({spec}): {e}", flush=True)
        return None

    schemes = " ".join(f"{g}:{s}" for g, s in sorted(config.items()))
    print(f"Quantizing {spec}: MagicQuant {tier} layout in ROCmFPX types", flush=True)
    print(f"  base={base_type}  groups={schemes}", flush=True)

    return _run_ttf_quantize(
        spec=spec, key=tier, lines=lines, base_type=base_type,
        rocmfpx_out_dir=rocmfpx_out_dir, model_name=model_name,
        quantize_bin=quantize_bin, bf16_gguf=bf16_gguf, imatrix=imatrix,
        allow_requantize=allow_requantize,
    )


def _quantize_mq_budget(spec, requested, out_dir, rocmfpx_out_dir, model_name,
                        quantize_bin, bf16_gguf, imatrix, allow_requantize=False):
    """Render a v2 per-tensor ``BUDGET-*`` size-target allocation into ROCmFPX
    types.

    Mirrors ``_quantize_mq_hybrid``'s shape, but the allocation is per-TENSOR
    (not per-group), so it needs its own line-builder
    (``build_tensor_type_lines_per_tensor``) and its own size guard: a budget
    build claims a GiB target, not a Q-tier band, so the guard compares
    predicted size against ``budget_gib`` within ``BUDGET_TOLERANCE`` (shared
    with the publish stage's ``decide_budget_build``, so build-time and
    publish-time can never disagree) instead of checking a band match.

    The size guard prices REQUESTED types, but reality can differ two ways:

    (a) v2's own ggml-side fallback -- a K-quant landing on a row that isn't
        256-divisible falls back to a block-32 type (the GGUF writer's Pass-1
        rule, mirrored by ``magicquant.v2.resolve.resolve_tensor_type``). v2
        already carries the answer for this one: ``tensor_actual_types``
        (written by ``magicquant.v2.interchange``) is the on-disk type v2
        actually resolved per tensor, not merely what was requested. Priced
        here in preference to ``tensor_config`` whenever present -- falls
        back to ``tensor_config`` (the old behavior) when it's absent, e.g.
        a block written before ``tensor_actual_types`` existed.
    (b) the ROCmFPX fork's OWN ``tensor_type_fallback``, applied AFTER our
        per-tensor override file is handed to its ``llama-quantize``. This
        module has no visibility into that fallback at all -- it is a
        SEPARATE, still-unpriced gap, only narrowed by (a), not eliminated.
    """
    from core.publish_criteria import BUDGET_TOLERANCE

    try:
        key = _resolve_budget_key(out_dir, requested)
        block = _load_mq_budget_block(out_dir, key)

        tensor_config = block.get("tensor_config") or {}
        # v2's own record of the type it ACTUALLY resolved per tensor
        # (ggml-side block-size fallback already applied) -- the better size
        # proxy when present; see the docstring's (a)/(b) note above.
        tensor_actual_types = block.get("tensor_actual_types") or {}
        config = block.get("config") or {}
        budget_bytes = block.get("budget_bytes")
        if not budget_bytes:
            raise ValueError(
                f"{key!r} has no 'budget_bytes' in search_results.json"
            )
        budget_gib = budget_bytes / 1024 ** 3

        try:
            from magicquant.gguf.tensor_groups import TensorGroupClassifier
        except ImportError as e:
            print(
                f"Error: mq-budget format {spec!r} needs the magicquant "
                f"package (pip install -e ../MagicQuant): {e}",
                flush=True,
            )
            return None

        # Prefer the exact per-tensor allocation; fall back to the per-group
        # projection (config) for a block that has none.
        if tensor_config:
            lines = build_tensor_type_lines_per_tensor(tensor_config)
        elif config:
            lines = build_tensor_type_lines(config, TensorGroupClassifier.GROUP_PATTERNS)
        else:
            raise ValueError(f"{key!r} has neither 'tensor_config' nor 'config'")

        if not config:
            raise ValueError(f"{key!r} has no 'config' -- cannot pick a base type")
        base_type = pick_base_type(config)
        # Fork-binary type validation must cover every scheme that can reach
        # the fork, not just the per-group ones -- a scheme appearing ONLY in
        # tensor_config (the common case: a per-tensor allocation routinely
        # diverges from its own group's config) must not sneak past the probe.
        required_types = (
            {base_type}
            | {translate_scheme(s) for s in config.values()}
            | {translate_scheme(s) for s in tensor_config.values()}
        )

        # A tier name is a size band; a budget build's "name" is a GiB target.
        # Refuse before spending the quantize if rendering into the sparse
        # ROCmFPX family predicts a size outside that target's tolerance --
        # the same check the publish stage repeats after the fact, sharing
        # BUDGET_TOLERANCE so the two guards can never disagree. Runs BEFORE
        # validate_types_supported (parity with _quantize_mq_hybrid's band
        # guard, which also precedes its validate call) so a tier that is
        # both over budget AND needs a type a stale fork build lacks still
        # gets its refusal recorded instead of falling into the validate
        # RuntimeError -> outer except -> silent `return None`.
        #
        # FAIL CLOSED: a prediction failure here must never be advisory. It
        # used to be caught, printed, and ignored -- leaving pred_gib at
        # None, which silently skipped the comparison below and let an
        # unpriceable (and therefore completely unguarded) build ship. This
        # was live on real data: 228 of 753 tensors in a real budget block
        # are F32 (1-D norms/biases always resolve to F32), which raised
        # inside predict_rendered_budget and was swallowed here every time.
        # Now a raise from predict_rendered_budget/predict_rendered_tier is
        # caught ONCE, right here, and converted directly into a refusal
        # record naming what couldn't be priced -- never into a bare
        # `pred_gib = None` that lets the ship/refuse comparison below fall
        # through unchecked. When pricing ``tensor_actual_types``, a
        # per-tensor value that still can't be priced (an actual fallback
        # scheme this module has no width for) gets one more chance via the
        # REQUESTED ``tensor_config`` for that same tensor
        # (predict_rendered_budget's own fallback_schemes arg); only if that
        # also fails does pricing raise and this refuse.
        pred_gib = None
        base_gib = None
        try:
            if tensor_actual_types:
                pred_gib, base_gib = predict_rendered_budget(
                    tensor_actual_types, bf16_gguf, fallback_schemes=tensor_config,
                )
            elif tensor_config:
                pred_gib, base_gib = predict_rendered_budget(tensor_config, bf16_gguf)
            else:
                pred_gib, base_gib, _ = predict_rendered_tier(config, bf16_gguf)
        except Exception as exc:
            refusal_reason = (
                f"the {key} allocation's rendered size could not be "
                f"predicted ({exc}) -- refusing rather than shipping a "
                f"build with no working size guard."
            )
            print(f"Refusing {spec}: {refusal_reason}", flush=True)
            _record_refusal(
                rocmfpx_out_dir,
                tier=key,
                family=ROCMFPX_FAMILY,
                reason=refusal_reason,
                predicted_gib=None,
                baseline_gib=None,
                predicted_band="",
                claimed_band="",
                rule="budget",
                requested_budget_gib=budget_gib,
            )
            return None

        if pred_gib is not None and pred_gib > budget_gib * (1 + BUDGET_TOLERANCE):
            refusal_reason = (
                f"rendering the {key} allocation into ROCmFPX types "
                f"predicts {pred_gib:.2f} GiB against the requested "
                f"{budget_gib:.2f} GiB budget (tolerance "
                f"{BUDGET_TOLERANCE:.0%}) -- the ROCmFPX family has no "
                f"type between 4.5 and 6.5 bpw, so a scheme can round up "
                f"past what the allocation intended."
            )
            print(f"Refusing {spec}: {refusal_reason}", flush=True)
            _record_refusal(
                rocmfpx_out_dir,
                tier=key,
                family=ROCMFPX_FAMILY,
                reason=refusal_reason,
                predicted_gib=pred_gib,
                baseline_gib=base_gib,
                predicted_band="",
                claimed_band="",
                rule="budget",
                requested_budget_gib=budget_gib,
            )
            return None

        validate_types_supported(required_types, quantize_bin)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as e:
        print(f"Error ({spec}): {e}", flush=True)
        return None

    print(f"Quantizing {spec}: budget {key} allocation in ROCmFPX types", flush=True)
    print(f"  base={base_type}  budget={budget_gib:.2f} GiB  "
          f"tensors={len(tensor_config) or len(config)}", flush=True)

    return _run_ttf_quantize(
        spec=spec, key=key, lines=lines, base_type=base_type,
        rocmfpx_out_dir=rocmfpx_out_dir, model_name=model_name,
        quantize_bin=quantize_bin, bf16_gguf=bf16_gguf, imatrix=imatrix,
        allow_requantize=allow_requantize,
    )


if __name__ == "__main__":
    run()
