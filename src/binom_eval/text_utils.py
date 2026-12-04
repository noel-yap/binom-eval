"""Text and regex utilities shared by per-skill `_assertions.py` modules.

These are pure string helpers with no dependency on the eval-running
machinery: extracting fenced code blocks from model output, taking a
capped first line for messages, and substring-presence checks. The
function-definition regexes (`NAMED_FN_RE`, `ARROW_FN_RE`) are exposed so
per-skill assertions can find declared functions in refactored TypeScript.
`comment_mark_re` and `marked_regions` locate decoration-tolerant
`// ... <phrase> ... // ... end <phrase>` comment markers, for skills that
ask a model to delimit a region (e.g. a "pure core") with comments.
`comment_sections` is the more general primitive: it splits a block into
`(header, body)` pairs at each unindented `//` comment line, for skills
whose sections are labeled with arbitrary wording rather than a single
known phrase. The `BEGIN_BEFORE_MARKER` / `END_BEFORE_MARKER` and
`BEGIN_AFTER_MARKER` / `END_AFTER_MARKER` sentinel pairs and
`before_after_snippets` are the framework's canonical before/refactor
delineators, for skills that ask a model to bracket its original and
refactored code in exact-match begin/end marker pairs rather than an
arbitrary phrase; `BEFORE_AFTER_PROMPT_INSTRUCTION` is the prompt-side
wording that tells the model to emit those markers if it shows a refactor,
`BEFORE_AFTER_ALWAYS_PROMPT_INSTRUCTION` the variant for evals expected to
trigger the skill, which requires them even when nothing changes.
`without_input_echo` drops a fenced block that merely quotes the eval's own
input back, for models that show the original code before the refactor
without using the sentinel markers. `before_after_or_echo` is the one call
that returns `(before, after)` either way: the markers when the model emitted
them, the echo of the eval's input otherwise.
"""

from __future__ import annotations

import re

NAMED_FN_RE = re.compile(r"\bfunction\s+(\w+)\s*\(")
ARROW_FN_RE = re.compile(
    r"\bconst\s+(\w+)\s*(?::[^=]+)?=\s*(?:\([^)]*\)|\w+)\s*(?::[^=]+)?=>"
)

# The framework's canonical before/refactor delineators. Consumer prompts
# instruct the model to emit these lines verbatim to bracket its original
# code and its refactored code -- see `before_after_snippets`. The
# `<<<...>>>` sentinel plus the trailing `//` are chosen precisely because
# that shape never occurs in ordinary code comments, so a plain `// before`
# narration line can never be mistaken for a delineator.
BEGIN_BEFORE_MARKER = "// <<<BEGIN BEFORE>>> //"
END_BEFORE_MARKER = "// <<<END BEFORE>>> //"
BEGIN_AFTER_MARKER = "// <<<BEGIN AFTER>>> //"
END_AFTER_MARKER = "// <<<END AFTER>>> //"

# The prompt-side half of the delineator contract, derived from the marker
# constants so they stay the single source of truth; the extraction-side
# half is `before_after_snippets`. The framework appends this to every
# expanded eval prompt -- its wording is conditional ("If your response
# presents both..."), so it is harmless when no refactor is shown.
_MARKER_LINES_INSTRUCTION = (
    "delimit them with these exact marker"
    f" lines: the original between `{BEGIN_BEFORE_MARKER}` and"
    f" `{END_BEFORE_MARKER}`, and the refactored code between"
    f" `{BEGIN_AFTER_MARKER}` and `{END_AFTER_MARKER}`."
)

# Shared by both instructions. The marker lines are not valid code, so
# any code the response emits goes in a language-tagged fenced block
# INSIDE the markers, never wrapping them.
_MARKER_CONTENT_INSTRUCTION = (
    " Put all code inside the markers, and only code: no commentary,"
    " narration, or explanation; put any explanation outside them."
    " Emit code inside triple-backtick fenced blocks with the language"
    " specified (for example ```typescript), and place those fenced"
    " blocks inside the markers, since the marker lines are not valid"
    " code and must not be inside or around the code fences."
)

# Conditional form, appended to evals that do not expect the skill to
# trigger: harmless when no refactor is shown.
BEFORE_AFTER_PROMPT_INSTRUCTION = (
    "If your response presents both the original and the refactored"
    f" code, {_MARKER_LINES_INSTRUCTION}" + _MARKER_CONTENT_INSTRUCTION
)

# Unconditional form, appended to `should_trigger` evals: a skill/agent
# that triggers but decides to change nothing would otherwise emit no
# before/after and fail extraction-based assertions spuriously.
BEFORE_AFTER_ALWAYS_PROMPT_INSTRUCTION = (
    "Always present both the original and the refactored code, even if"
    " you decide no change is needed (then the refactored code is"
    f" identical to the original); {_MARKER_LINES_INSTRUCTION}"
    + _MARKER_CONTENT_INSTRUCTION
)

# A fence line: up to three spaces of indent, ``` and the rest of the line
# as the info string (CommonMark reads the whole remainder, so multi-word
# tags like `ts twoslash` and arbitrary tags such as Cursor's
# `start:end:path.ts` citation fences all open a block). `[^`]*` keeps
# lines of four or more backticks from matching. A fence line whose info
# string strips to empty closes the open block; a closing fence never
# carries an info string.
_FENCE_RE = re.compile(r"^ {0,3}```([^`]*)$")

# Info strings `code_blocks` treats as TypeScript output.
_TS_INFOS = frozenset({"", "ts", "typescript"})


def fenced_blocks(text: str) -> list[tuple[str, str]]:
    """Every fenced code block in `text`, as `(info, body)` pairs.

    Fences are parsed line-wise, the way CommonMark treats them: any
    ``` line opens a block whatever its info string, and the next bare
    ``` line closes it (a fence-like line carrying an info string inside
    an open block is body content, since per CommonMark a closing fence
    has no info string). Parsing line-wise is what keeps unknown tags
    from desynchronizing extraction -- a regex that recognizes only known
    language tags as openers skips e.g. a `start:end:path.ts` citation
    fence (as emitted by Cursor), mistakes that block's closing fence for
    an opener, and then captures the prose between real blocks instead of
    the code. An unterminated final block is dropped.

    Args:
      text: Model output that may contain fenced code blocks.

    Returns:
      One `(info, body)` pair per closed block, in order of appearance.
      `info` is the fence's full info string, stripped of surrounding
      whitespace but otherwise verbatim -- multi-word info strings such
      as `ts twoslash` are allowed, and a bare fence yields `""`; `body`
      carries no trailing newline.
    """
    blocks: list[tuple[str, str]] = []
    info: str | None = None
    body: list[str] = []
    for line in text.splitlines():
        fence = _FENCE_RE.match(line)
        if info is None:
            if fence:
                info = fence.group(1).strip()
                body = []
        elif fence and not fence.group(1).strip():
            blocks.append((info, "\n".join(body)))
            info = None
        else:
            body.append(line)
    return blocks


def code_blocks(text: str) -> list[str]:
    """Extract bodies of fenced ```ts / ```typescript / ``` code blocks.

    Classification looks at the info string's first word, so a
    multi-word tag such as ```ts twoslash still counts as TypeScript.
    Blocks whose first word is anything else (```json, a citation
    fence, ...) are skipped -- but skipped *correctly*, so the
    TypeScript blocks around them are still extracted (see
    `fenced_blocks`).
    """
    return [
        body
        for fence_info, body in fenced_blocks(text)
        if (fence_info.split() or [""])[0].lower() in _TS_INFOS
    ]


def first_line(block: str) -> str:
    """First non-empty line of `block`, capped at 80 chars for messages."""
    return next(iter(block.strip().splitlines()), "")[:80]


def missing_from(needles: tuple[str, ...], haystack: str) -> list[str]:
    """Return the substrings (needles) not found within a larger string.

    Each needle is checked with a plain substring test, so it matches
    anywhere in the haystack with no word-boundary requirement. The
    returned list preserves the original needle order, not the order the
    needles appear in the haystack.

    Args:
      needles: The substrings to look for.
      haystack: The string to search within.

    Returns:
      The needles absent from haystack, in their original order. An empty
      list means every needle was present.

    Example:
      >>> missing_from(("a", "z"), "abc")
      ['z']
      >>> missing_from(("a", "b"), "abc")
      []
    """
    return list(filter(lambda n: n not in haystack, needles))


def contains(haystack: str, needle: str) -> bool:
    """True when ``needle`` appears in ``haystack``."""
    return needle in haystack


def contains_all(haystack: str, needles: tuple[str, ...]) -> bool:
    """True when every ``needles`` entry appears in ``haystack``."""
    return not missing_from(needles, haystack)


def has_code_blocks(text: str) -> bool:
    """True when ``text`` contains at least one closed fenced code block.

    Counts a block with any info string: a response whose only code sits
    inside a ```json or citation fence still has a code block. Whether
    the right kind of block is present is the caller's stricter check,
    via `code_blocks`.
    """
    return bool(fenced_blocks(text))


def comment_mark_re(phrase: str) -> re.Pattern[str]:
    """Compile a decoration-tolerant regex for a `// <phrase> ...` comment.

    Matches a line comment whose LABEL -- the text before the comment's
    first `:` -- contains `phrase` (case-insensitive, words separated by
    whitespace, word-bounded), regardless of decoration such as
    `// --- pure core ---`. A marker must NAME its region: a comment that
    merely mentions `phrase` in its description after the colon (e.g.
    `// Imperative shell: calls the pure core and applies effects`) is not
    a marker and never matches. Lines marking the END of a region
    (`// ... end <phrase>`) are excluded, so the opener regex never
    matches a closing marker.

    A section marker is an UNINDENTED comment line -- the `//` must begin
    the line. An indented narration comment (`  // pure core: ...`) inside
    a function body, or a trailing same-line comment
    (`const x = 1; // pure core`), is not a marker and never matches.

    Args:
      phrase: The words to look for, e.g. "pure core".

    Returns:
      A compiled, case-insensitive regex matching an opening marker line.
    """
    words = r"\s+".join(map(re.escape, phrase.split()))
    return re.compile(
        rf"^//(?![^\n]*\bend\s+{words}\b)[^:\n]*\b{words}\b",
        re.IGNORECASE | re.MULTILINE,
    )


def marked_regions(text: str, phrase: str) -> list[str]:
    """Regions between `// <phrase>` and `// ... end <phrase>` comments.

    Each region runs from the line after a decoration-tolerant opening
    marker (see `comment_mark_re`) to the matching `// ... end <phrase>`
    closing marker, or to the end of `text` when the close is omitted.

    A marker must NAME its region: `phrase` has to appear in the
    comment's LABEL, the text before its first `:`. A comment that merely
    mentions `phrase` in its description after the colon (e.g.
    `// Imperative shell: calls the pure core and applies effects`) does
    not open a region.

    A section marker is an UNINDENTED comment line -- the `//` must begin
    the line. An indented narration comment (`  // pure core: ...`) inside
    a function body, or a trailing same-line comment
    (`const x = 1; // pure core`), is not a marker and never opens or
    closes a region.

    Args:
      text: The model output to search.
      phrase: The words identifying the marked region, e.g. "pure core".

    Returns:
      The text of each marked region, in the order they appear in `text`.
    """
    words = r"\s+".join(map(re.escape, phrase.split()))
    region_re = re.compile(
        rf"^//(?![^\n]*\bend\s+{words}\b)[^:\n]*\b{words}\b[^\n]*\n"
        rf"(.*?)(?=^//[^\n]*?\bend\s+{words}\b|\Z)",
        re.IGNORECASE | re.DOTALL | re.MULTILINE,
    )
    return region_re.findall(text)


def comment_sections(text: str) -> list[tuple[str, str]]:
    """Split `text` into sections headed by unindented `//` comment lines.

    A header is one or more consecutive lines each starting with `//` at
    column 0 (joined with newlines); its section body runs until the next
    header or the end of `text`. Text before the first header is not
    returned (it has no header to classify it by).

    Indented `//` comments (anything other than a column-0 `//`) belong
    to the current section body -- they never start or split a section.

    Args:
      text: The model output to split into headed sections.

    Returns:
      (header, body) pairs in document order.
    """
    sections: list[tuple[str, str]] = []
    header: list[str] = []
    body: list[str] = []
    in_body = False
    for line in text.splitlines():
        if line.startswith("//"):
            if in_body:
                sections.append(("\n".join(header), "\n".join(body)))
                header, body = [], []
                in_body = False
            header.append(line)
        elif header:
            body.append(line)
            in_body = True
    if header:
        sections.append(("\n".join(header), "\n".join(body)))
    return sections


def _marker_line_re(marker: str) -> re.Pattern[str]:
    r"""Compile a whole-line pattern for one delineator constant.

    The marker's whitespace-separated tokens are rejoined with `\s*`, so
    the match tolerates spacing between the `//`, the sentinel, and the
    trailing `//`, plus leading/trailing whitespace and case differences --
    while still requiring the ENTIRE line to be exactly the marker's
    tokens. Deriving the pattern from the constant keeps the constants the
    single source of truth. This is intentionally stricter than
    `comment_mark_re`'s decoration-tolerant label matching: the prompt
    dictates the exact line a model must emit, so extraction can demand it
    verbatim.

    Args:
      marker: A delineator constant such as `BEGIN_BEFORE_MARKER`.

    Returns:
      A compiled, case-insensitive, multiline whole-line regex.
    """
    words = r"\s*".join(map(re.escape, marker.split()))
    return re.compile(rf"^\s*{words}\s*$", re.IGNORECASE | re.MULTILINE)


_BEGIN_BEFORE_RE = _marker_line_re(BEGIN_BEFORE_MARKER)
_END_BEFORE_RE = _marker_line_re(END_BEFORE_MARKER)
_BEGIN_AFTER_RE = _marker_line_re(BEGIN_AFTER_MARKER)
_END_AFTER_RE = _marker_line_re(END_AFTER_MARKER)

# All four patterns, for finding the nearest marker line of ANY kind when
# a region's own closer is missing.
_ALL_MARKER_RES = (
    _BEGIN_BEFORE_RE,
    _END_BEFORE_RE,
    _BEGIN_AFTER_RE,
    _END_AFTER_RE,
)


def _marker_spans(text: str) -> list[tuple[int, int]]:
    """Every marker line of any kind in `text`, as (start, end) spans.

    Spans from all four delineator patterns are collected and sorted by
    position, so callers can find the nearest marker line after an opener
    whatever its kind.
    """
    return sorted(
        match.span()
        for pattern in _ALL_MARKER_RES
        for match in pattern.finditer(text)
    )


def _bracketed_region(
    text: str, begin_re: re.Pattern[str], end_re: re.Pattern[str]
) -> str | None:
    """The first `begin_re`...`end_re` region of `text`, or None.

    The region runs from the line after the first `begin_re` marker line
    to its `end_re` closer. When the closer is missing, the region
    degrades gracefully: it ends at the NEXT marker line of ANY kind after
    the opener, or at the end of `text` if none follows (the same
    degradation idiom as `marked_regions`' EOF fallback). Marker lines are
    excluded; the region is stripped only of leading/trailing newlines.
    """
    begin = begin_re.search(text)
    if begin is None:
        return None
    end = end_re.search(text, begin.end())
    if end is not None:
        region_end = end.start()
    else:
        following = [
            start for start, _ in _marker_spans(text) if start >= begin.end()
        ]
        region_end = following[0] if following else len(text)
    return text[begin.end():region_end].strip("\r\n")


def before_after_snippets(text: str) -> tuple[str | None, str | None]:
    r"""Extract the bracketed BEFORE and AFTER regions of `text`.

    A marker is a line whose ENTIRE content is one of the framework's four
    delineators (`BEGIN_BEFORE_MARKER`, `END_BEFORE_MARKER`,
    `BEGIN_AFTER_MARKER`, `END_AFTER_MARKER`), matched case-insensitively
    and tolerating whitespace between the marker's tokens and around the
    line (see `_marker_line_re`). Whole-line matching of an exact sentinel
    is deliberate: a decorated line (`// <<<BEGIN BEFORE>>> // the
    original`), a sentinel missing its trailing `//`, a prose comment
    (`// after extracting helpers, ...`), and a bare `// BEFORE` narration
    line as it might occur in real code are NOT markers -- only the exact
    sentinel line is, unlike the decoration-tolerant label matching
    `comment_mark_re` does. The prompt dictates the exact lines to emit,
    so extraction can demand them verbatim.

    Each side is extracted INDEPENDENTLY: the before snippet is the text
    between the first `BEGIN_BEFORE_MARKER` line and its closing
    `END_BEFORE_MARKER` line, and the after snippet likewise for the AFTER
    pair. Because the sides do not interact, the regions may appear in
    either order in `text`. First occurrence wins per side; a second
    bracketed region of the same kind is ignored.

    When a region's closer is missing, extraction degrades gracefully: the
    region ends at the NEXT marker line of ANY of the four kinds after its
    opener, or at the end of `text` if none follows (the same degradation
    idiom as `marked_regions`' EOF fallback). No BEGIN marker for a side
    yields `None` for that side. Marker lines themselves are excluded from
    both snippets. Each snippet is stripped only of leading/trailing
    newlines (`.strip("\r\n")`), so internal indentation -- including a
    snippet's first line -- is preserved verbatim.

    The regions are bracketed rather than merely opened so that trailing
    material a model appends after the refactor -- usage examples, updated
    tests -- does not leak into the after snippet.

    Typical use: the caller joins fenced code blocks (e.g.
    `"\n".join(code_blocks(run.assistant_text))`) and splits the result,
    so extraction works whether the model emitted one code block containing
    both bracketed regions or two blocks each containing its own.

    Args:
      text: Model output expected to contain the bracketed BEFORE and/or
        AFTER regions.

    Returns:
      `(before, after)`, either of which is `None` when its BEGIN marker
      is absent.
    """
    return (
        _bracketed_region(text, _BEGIN_BEFORE_RE, _END_BEFORE_RE),
        _bracketed_region(text, _BEGIN_AFTER_RE, _END_AFTER_RE),
    )


def _normalized(code: str) -> str:
    """`code` with trailing whitespace stripped per line and leading and
    trailing blank lines removed, so an echoed block compares equal to
    its source despite a stripped trailing newline or editor-trimmed
    spaces."""
    return "\n".join(line.rstrip() for line in code.strip("\r\n").splitlines())


def without_input_echo(blocks: list[str], source: str) -> list[str]:
    """`blocks` minus any block that is verbatim `source`.

    A model asked to refactor code often quotes the original in its own
    fenced block ("Before") ahead of the refactored one. Joining every
    block then makes a check that grades the *refactored* code see the
    original too, and flag a violation the model already fixed. Dropping
    blocks that merely repeat the eval's input (`EvalRun.prompt_input`)
    keeps only code the model wrote. This complements
    `before_after_snippets`, which needs the model to emit sentinel
    markers; this works when it does not.

    Blocks are compared after `_normalized`, so trailing whitespace and
    surrounding blank lines do not defeat the match, but any other
    difference (a changed token, a partial quote) keeps the block -- a
    block that only *contains* the source, or part of it, is not an echo.

    If every block is an echo (the model returned the input unchanged),
    all of `blocks` is returned, never an empty list: an unchanged answer
    must still be graded as the unchanged code it is, so a check cannot
    pass vacuously on nothing.

    Args:
      blocks: Block bodies, e.g. from `code_blocks` or `fenced_blocks`.
      source: The eval's input code to treat as an echo when repeated
        verbatim; typically `EvalRun.prompt_input`.

    Returns:
      `blocks` in their original order, without echoes of `source`
      unless that would leave none.
    """
    target = _normalized(source)
    if not target:
        return list(blocks)
    kept = [block for block in blocks if _normalized(block) != target]
    return kept or list(blocks)


def before_after_or_echo(
    blocks: list[str], source: str
) -> tuple[str | None, str | None]:
    """The `(before, after)` code of a response, with or without markers.

    If the model emitted any of the `BEGIN/END BEFORE/AFTER` sentinel
    markers, it followed the `BEFORE_AFTER_PROMPT_INSTRUCTION` protocol and
    the markers are trusted as-is: the result is exactly
    `before_after_snippets` of the blocks joined by newlines, including a
    `None` for a side it left unmarked.

    Otherwise the sides are recovered from the eval's own input:
    - `before` is `source` when some block echoes it verbatim (compared as
      `without_input_echo` does), else `None`;
    - `after` is the remaining blocks joined by newlines, i.e. the code the
      model wrote. If every block is an echo, `after` is that unchanged
      code, never `None`, so a check on it cannot pass vacuously. `None`
      only when there are no blocks.

    Args:
      blocks: Block bodies, e.g. from `code_blocks` or `fenced_blocks`.
      source: The eval's input code; typically `EvalRun.prompt_input`.

    Returns:
      `(before, after)`; either is `None` when it cannot be determined.
    """
    marked = before_after_snippets("\n".join(blocks))
    if marked != (None, None):
        return marked
    if not blocks:
        return None, None
    target = _normalized(source)
    echoed = bool(target) and any(_normalized(b) == target for b in blocks)
    after = "\n".join(without_input_echo(blocks, source))
    return (source if echoed else None), after
