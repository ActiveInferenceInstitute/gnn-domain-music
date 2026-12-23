"""Extended pure-stdlib LilyPond playback-clock measurer for proof extension I.

This module is additive and leaves the frozen parent measurer
`coupled_midi.meter_change_source` byte-identical. It adds:

* German and Italian note names with post-note accidentals (`!`/`?`) before
  octave marks and durations;
* balanced removal of Scheme expressions (`#(...)`, quoted symbols, boolean
  literals) before tokenization;
* zero-duration grace-note handling for single-note `\\grace` ornaments;
* `\\repeat tremolo N { ... }` repetition unfolding (repeated like
  `\\repeat unfold N`, giving the notated total duration);
* correct parallel parsing of braced sibling simultaneous voices
  (`<< { ... } { ... } >>`) as well as `\\\\`-separated branches, advancing by
  the first voice's duration as LilyPond does.

Meter checks remain edition-specific proof obligations.
"""

from fractions import Fraction
import re

TOKEN = re.compile(r'''
 (?P<chord><[^<>]*>)(?P<cdur>(?:128\.*|64\.*|32\.*|16\.*|8\.*|4\.*|2\.*|1\.*)|\\breve\b|\\longa\b|\\maxima\b)?
|(?P<cmd>\\(?:times|tuplet))\b
|(?P<note>(?<![A-Za-z])(?:(?:do|re|mi|fa|sol|la|si)(?:d|b)?|[a-h](?:es|is|s)?)[!?]?[',]*(?![A-Za-z])|(?<![A-Za-z])r(?![A-Za-z])|(?<![A-Za-z])R(?![A-Za-z])|(?<![A-Za-z])s(?![A-Za-z]))(?P<ndur>(?:128\.*|64\.*|32\.*|16\.*|8\.*|4\.*|2\.*|1\.*)|\\breve\b|\\longa\b|\\maxima\b)?
|\{|\}|\\\\|<<|>>|\||\*|/|\d+
''', re.X | re.S)

PURE_DIRECTIVE = re.compile(
    r'\\(?:mbreak|break|pageBreak|noPageBreak|stemNeutral|stemUp|stemDown|'
    r'clef\s+\S+|key\s+\S+(?:\s+\\\w+)?|time\s+\d+\s*/\s*\d+|'
    r'bar\s+"[^"]*"|barNumberCheck\s+#\d+|partial\s+\S+|'
    r'autoBeamOff|autoBeamOn|language\s+"[^"]*"|unset[^\n]*|revert[^\n]*)\s*'
)

DURATION = r"(?:128\.*|64\.*|32\.*|16\.*|8\.*|4\.*|2\.*|1\.*|\\breve\b|\\longa\b|\\maxima\b)"


def _strip_comments(text):
    return re.sub(r'%\{.*?%\}|%[^\n]*', '', text, flags=re.S)


def _strip_markup(text):
    while True:
        match = re.search(r'\\markup\s*\{', text)
        if not match:
            return text
        start = text.find('{', match.start())
        depth = 0
        i = start
        while i < len(text):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            raise ValueError("Unbalanced markup braces in LilyPond source")
        text = text[:match.start()] + ' ' + text[i + 1:]


def strip_scheme(text):
    """Remove balanced Scheme expressions and literal Scheme tokens."""
    out = []
    i = 0
    while i < len(text):
        if text.startswith('#(', i):
            depth = 1
            i += 2
            while i < len(text) and depth > 0:
                if text[i] == '(':
                    depth += 1
                elif text[i] == ')':
                    depth -= 1
                i += 1
            out.append(' ')
        else:
            out.append(text[i])
            i += 1
    text = ''.join(out)
    text = re.sub(r"#'[^\s{}<>()]+", ' ', text)
    text = re.sub(r"##[tf]\b|#[tf]\b", ' ', text)
    return text


def _expand_repeats(text):
    """Unfold literal repeat blocks, including tremolo repetitions."""
    while True:
        match = re.search(r'\\repeat\s+(volta|unfold|tremolo)\s+(\d+)\s*\{', text)
        if not match:
            return text
        start = match.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
            i += 1
        if depth != 0:
            raise ValueError("Unbalanced repeat braces")
        body = text[start:i - 1]
        if '\\alternative' in body:
            raise ValueError("\\alternative blocks require an edition-specific proof")
        count = int(match.group(2))
        if match.group(1) == 'volta':
            repeated = (body + ' |\n') * count
        else:
            repeated = (body + '\n') * count
        text = text[:match.start()] + repeated + text[i:]


def clean_voice_text(text):
    """Remove comments, markups, Scheme, directives and formatting while keeping durations."""
    text = _strip_comments(text)
    text = _strip_markup(text)
    text = strip_scheme(text)
    text = re.sub(r"\\grace\s+(?:[a-h](?:es|is|s)?[!?]?[',]*" + DURATION + r"?)", ' ', text)
    text = re.sub(r'\\appoggiatura\s*\{[^{}]*\}', ' ', text, flags=re.S)
    text = re.sub(r"\\acciaccatura\s+[a-g](?:es|is)?[',]*" + DURATION + "?", ' ', text)
    text = re.sub(r'\\grace\b', ' ', text)
    text = re.sub(r'"[^"]*"', ' ', text)
    text = re.sub(r'\\(?:[<>!()\[\]~.,;:|^_\-])', ' ', text)
    value = r"#(?:\((?:[^()]|\([^()]*\))*\)|'?\([^)]*\)|'?[^\s]+)"
    text = re.sub(r'\\once\s*\\override\s+[A-Za-z.]+\s+#' + r"'?[A-Za-z-]+(?:\s*=\s*" + value + r")?", ' ', text)
    text = re.sub(r'\\override\s+[A-Za-z.]+\s+#' + r"'?[A-Za-z-]+(?:\s*=\s*" + value + r")?", ' ', text)
    text = re.sub(r'\\set\s+[A-Za-z.]+\s*=\s*' + value, ' ', text)
    text = re.sub(r'\\(?:set|revert|unset)\b[^\n]*', ' ', text)
    text = re.sub(r'\\tempo\s+(?:"[^"\n]*"\s+)?(?:2|4|8|1|16)\s*\.?\s*=\s*\d+', ' ', text)
    text = re.sub(r'\\tempo\s+"[^"]*"', ' ', text)
    lines = []
    skip_property = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith('\\overrideProperty'):
            skip_property = True
            continue
        if skip_property:
            if stripped.startswith('#'):
                continue
            skip_property = False
        if stripped.startswith('#') and ('extra-space' in stripped or 'line-break' in stripped):
            continue
        if PURE_DIRECTIVE.fullmatch(stripped):
            continue
        stripped = re.sub(r'\\clef\s+\S+', ' ', stripped)
        stripped = re.sub(r'\\key\s+\S+\s+\\\w+', ' ', stripped)
        stripped = re.sub(r'\\bar\s+"[^"]*"', ' ', stripped)
        stripped = re.sub(r'\\stem(?:Up|Down|Neutral)', ' ', stripped)
        stripped = re.sub(r'\\mbreak|\\break|\\pageBreak|\\noPageBreak', ' ', stripped)
        stripped = re.sub(r'\\(?!times\b|tuplet\b|breve\b|longa\b|maxima\b)[A-Za-z]+\b', ' ', stripped)
        lines.append(stripped)
    return '\n'.join(lines)


def _dur_value(token):
    if token in ('\\breve', '\\longa', '\\maxima'):
        return {'\\breve': Fraction(8), '\\longa': Fraction(16), '\\maxima': Fraction(32)}[token]
    dots = token.count('.')
    base = token.rstrip('.')
    value = Fraction(4, int(base))
    step = value / 2
    for _ in range(dots):
        value += step
        step /= 2
    return value


def measure_voice(text, *, strip_outer_declaration=True):
    """Measure playback time of a LilyPond voice expression in quarter notes."""
    if strip_outer_declaration:
        first_line = text.split('\n', 1)[0]
        brace = text.find('{')
        if brace < 0:
            raise ValueError("Voice text has no opening brace")
        if '=' in first_line.split('{', 1)[0]:
            text = text[brace + 1:]
    text = _strip_comments(text)
    text = _expand_repeats(text)
    cleaned = clean_voice_text(text)
    tokens = [match for match in TOKEN.finditer(cleaned)]
    index = 0

    def parse_sequence(stop, carry=None):
        nonlocal index
        total = Fraction(0)
        bars = []
        while index < len(tokens):
            match = tokens[index]
            token = match.group(0)
            if token in stop:
                return total, carry, bars
            if token == '|':
                bars.append(total)
                index += 1
                continue
            if token == '<<':
                before = total
                index += 1
                branches = []
                while index < len(tokens):
                    if tokens[index].group(0) in ('\\\\', '>>'):
                        if tokens[index].group(0) == '\\\\':
                            index += 1
                            continue
                        index += 1
                        break
                    if tokens[index].group(0) == '{':
                        index += 1
                        sub_total, sub_carry, sub_bars = parse_sequence({'}'}, carry)
                        if index >= len(tokens) or tokens[index].group(0) != '}':
                            raise ValueError("Unbalanced simultaneous branch")
                        index += 1
                        branches.append((sub_total, sub_carry, sub_bars))
                    else:
                        sub_total, sub_carry, sub_bars = parse_sequence({'\\\\', '>>'}, carry)
                        branches.append((sub_total, sub_carry, sub_bars))
                if branches:
                    total += branches[0][0]
                    if branches[0][1] is not None:
                        carry = branches[0][1]
                    for position in branches[0][2]:
                        bars.append(before + position)
                continue
            command = match.group('cmd')
            if command:
                if command in ('\\times', '\\tuplet'):
                    index += 1
                    numerator = tokens[index].group(0)
                    index += 1
                    if tokens[index].group(0) != '/':
                        raise ValueError("Malformed \\times/\\tuplet ratio")
                    index += 1
                    denominator = tokens[index].group(0)
                    index += 1
                    while index < len(tokens) and tokens[index].group(0) != '{':
                        index += 1
                    if index >= len(tokens):
                        raise ValueError("Unterminated \\times/\\tuplet group")
                    index += 1
                    before = total
                    sub_total, sub_carry, sub_bars = parse_sequence({'}'}, carry)
                    if index >= len(tokens) or tokens[index].group(0) != '}':
                        raise ValueError("Unbalanced \\times/\\tuplet braces")
                    index += 1
                    ratio = (Fraction(int(numerator), int(denominator)) if command == '\\times'
                             else Fraction(int(denominator), int(numerator)))
                    total += sub_total * ratio
                    if sub_carry is not None:
                        carry = sub_carry
                    for position in sub_bars:
                        bars.append(before + position * ratio)
                    continue
            if token == '{':
                before = total
                index += 1
                sub_total, sub_carry, sub_bars = parse_sequence({'}'}, carry)
                if index >= len(tokens) or tokens[index].group(0) != '}':
                    raise ValueError("Unbalanced braces in LilyPond voice")
                index += 1
                total += sub_total
                if sub_carry is not None:
                    carry = sub_carry
                for position in sub_bars:
                    bars.append(before + position)
                continue
            if match.group('chord') or match.group('note'):
                duration = match.group('cdur') or match.group('ndur')
                if duration:
                    carry = _dur_value(duration)
                if carry is None:
                    excerpt = cleaned[max(0, match.start() - 40):match.start() + 40].replace('\n', ' ')
                    raise ValueError(f"Note/rest without duration carry near: {excerpt}")
                total += carry
                index += 1
                while index < len(tokens) and tokens[index].group(0) == '*':
                    index += 1
                    numerator = tokens[index].group(0)
                    index += 1
                    if index < len(tokens) and tokens[index].group(0) == '/':
                        index += 1
                        denominator = tokens[index].group(0)
                        index += 1
                        total += carry * (Fraction(int(numerator), int(denominator)) - 1)
                    else:
                        total += carry * (Fraction(int(numerator)) - 1)
                continue
            index += 1
        return total, carry, bars

    quarters, _, bars = parse_sequence({'\0'})
    return {"quarters": quarters, "bar_positions": bars, "tokens": len(tokens)}
