//! Strict parser for AnimaEngine's legacy Python-literal config files.
//!
//! The original tools used `eval(open('new.Mintera').read())` and
//! `eval(line)` for every `actions.mddo` line.  Those calls execute arbitrary
//! Python when a crafted Workshop pack is opened, so this module implements a
//! small recursive-descent parser for *literal values only*:
//!
//! * `True`, `False`, `None`
//! * decimal / hex / octal / binary integers and floats
//! * single-, double- and triple-quoted strings (including `r"..."` raw strings)
//! * lists, tuples and dictionaries
//!
//! Anything else — calls, attribute access, operators, comprehensions,
//! lambdas, f-strings, imports, names other than the three constants above —
//! is rejected.  Input size, nesting depth and element count are capped so a
//! malformed file cannot exhaust memory.
//!
//! The parser intentionally mirrors Python's value semantics for the syntax it
//! accepts (for example `"temp\rat.gif"` becomes a string containing a carriage
//! return), without ever evaluating code.

use anyhow::{bail, Context, Result};

/// Longest accepted config file.  Real files are a few bytes.
pub const MAX_INPUT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum container nesting depth.
pub const MAX_DEPTH: usize = 64;
/// Maximum number of literal values in a single document.
pub const MAX_ELEMENTS: usize = 1_000_000;

/// A value parsed from a Python literal.
///
/// This is deliberately a closed set of inert data types.  There is no
/// variant that can represent a function, module or code object.
#[derive(Debug, Clone, PartialEq)]
pub enum PyValue {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<PyValue>),
    Tuple(Vec<PyValue>),
    Dict(Vec<(PyValue, PyValue)>),
}

impl PyValue {
    /// Return the boolean value of `True`/`False`/`None`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            Self::None => Some(false),
            _ => None,
        }
    }

    /// Human-readable type name used in error messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "str",
            Self::List(_) => "list",
            Self::Tuple(_) => "tuple",
            Self::Dict(_) => "dict",
        }
    }
}

/// Parse one Python literal document.
pub fn parse_python_literal(input: &str) -> Result<PyValue> {
    if input.len() > MAX_INPUT_BYTES {
        bail!(
            "config is too large ({} bytes, limit {MAX_INPUT_BYTES})",
            input.len()
        );
    }
    let mut parser = Parser {
        input,
        pos: 0,
        nodes: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != input.len() {
        bail!(
            "unexpected trailing input at byte {} (only literal values are allowed)",
            parser.pos
        );
    }
    Ok(value)
}

/// Parse a `.Mintera` file.  The original expects a boolean-ish value.
pub fn parse_mintera(input: &str) -> Result<bool> {
    let value = parse_python_literal(input)?;
    value.as_bool().with_context(|| {
        format!(
            ".Mintera must be True, False or None, found {}",
            value.type_name()
        )
    })
}

/// Parse an `actions.mddo` file into one value per non-empty line.
///
/// Every line must be a list/tuple literal, matching the original monitor
/// (`if line.startswith('[') and line.endswith(']')`).
pub fn parse_mddo(input: &str) -> Result<Vec<PyValue>> {
    let mut out = Vec::new();
    for (line_no, line) in input.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let value = parse_python_literal(trimmed)
            .with_context(|| format!("actions.mddo line {}", line_no + 1))?;
        if !matches!(value, PyValue::List(_) | PyValue::Tuple(_)) {
            bail!(
                "actions.mddo line {}: expected a list or tuple, found {}",
                line_no + 1,
                value.type_name()
            );
        }
        out.push(value);
    }
    Ok(out)
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
    nodes: usize,
}

impl<'a> Parser<'a> {
    fn rest(&self) -> &'a str {
        &self.input[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn peek_second(&self) -> Option<char> {
        let mut chars = self.rest().chars();
        chars.next()?;
        chars.next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn eat(&mut self, ch: char) -> bool {
        if self.peek() == Some(ch) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn skip_ws(&mut self) {
        loop {
            while self.peek().is_some_and(char::is_whitespace) {
                self.bump();
            }
            // Python comments are inert; skipping them keeps hand-edited files
            // readable without opening the door to expressions.
            if self.peek() == Some('#') {
                while let Some(ch) = self.bump() {
                    if ch == '\n' {
                        break;
                    }
                }
                continue;
            }
            break;
        }
    }

    fn count_node(&mut self) -> Result<()> {
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > MAX_ELEMENTS {
            bail!("config contains more than {MAX_ELEMENTS} values");
        }
        Ok(())
    }

    fn parse_value(&mut self, depth: usize) -> Result<PyValue> {
        if depth > MAX_DEPTH {
            bail!("config nesting exceeds {MAX_DEPTH} levels");
        }
        self.skip_ws();
        let Some(ch) = self.peek() else {
            bail!("unexpected end of config");
        };
        match ch {
            '[' => self.parse_list(depth),
            '(' => self.parse_paren(depth),
            '{' => self.parse_dict(depth),
            '\'' | '"' => self.parse_string(depth),
            'r' | 'R' if matches!(self.peek_second(), Some('\'') | Some('"')) => {
                self.parse_string(depth)
            }
            'T' => self.parse_keyword("True", PyValue::Bool(true)),
            'F' => self.parse_keyword("False", PyValue::Bool(false)),
            'N' => self.parse_keyword("None", PyValue::None),
            '+' | '-' | '0'..='9' | '.' => self.parse_number(),
            _ => bail!(
                "unsupported token {ch:?} at byte {} (only Python literal values are allowed)",
                self.pos
            ),
        }
    }

    fn parse_keyword(&mut self, keyword: &str, value: PyValue) -> Result<PyValue> {
        if !self.rest().starts_with(keyword) {
            bail!("unsupported name at byte {}", self.pos);
        }
        self.pos += keyword.len();
        if self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            bail!("unexpected identifier after {keyword}");
        }
        self.count_node()?;
        Ok(value)
    }

    fn parse_list(&mut self, depth: usize) -> Result<PyValue> {
        self.bump(); // [
        self.count_node()?;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.eat(']') {
                break;
            }
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws();
            if self.eat(',') {
                continue;
            }
            if self.eat(']') {
                break;
            }
            bail!("expected ',' or ']' in list at byte {}", self.pos);
        }
        Ok(PyValue::List(items))
    }

    fn parse_paren(&mut self, depth: usize) -> Result<PyValue> {
        self.bump(); // (
        self.count_node()?;
        self.skip_ws();
        if self.eat(')') {
            return Ok(PyValue::Tuple(Vec::new()));
        }
        let first = self.parse_value(depth + 1)?;
        self.skip_ws();
        if self.eat(')') {
            // `(value)` is ordinary grouping in Python, not a 1-tuple.
            return Ok(first);
        }
        if !self.eat(',') {
            bail!("expected ',' or ')' in tuple at byte {}", self.pos);
        }
        let mut items = vec![first];
        loop {
            self.skip_ws();
            if self.eat(')') {
                break;
            }
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws();
            if self.eat(',') {
                continue;
            }
            if self.eat(')') {
                break;
            }
            bail!("expected ',' or ')' in tuple at byte {}", self.pos);
        }
        Ok(PyValue::Tuple(items))
    }

    fn parse_dict(&mut self, depth: usize) -> Result<PyValue> {
        self.bump(); // {
        self.count_node()?;
        let mut pairs = Vec::new();
        loop {
            self.skip_ws();
            if self.eat('}') {
                break;
            }
            let key = self.parse_value(depth + 1)?;
            if matches!(key, PyValue::List(_) | PyValue::Dict(_)) {
                bail!("unhashable dict key ({})", key.type_name());
            }
            self.skip_ws();
            if !self.eat(':') {
                bail!("expected ':' in dict at byte {}", self.pos);
            }
            let value = self.parse_value(depth + 1)?;
            pairs.push((key, value));
            self.skip_ws();
            if self.eat(',') {
                continue;
            }
            if self.eat('}') {
                break;
            }
            bail!("expected ',' or '}}' in dict at byte {}", self.pos);
        }
        Ok(PyValue::Dict(pairs))
    }

    fn parse_string(&mut self, _depth: usize) -> Result<PyValue> {
        self.count_node()?;
        let raw = matches!(self.peek(), Some('r' | 'R'));
        if raw {
            self.bump();
        }
        let quote = self
            .peek()
            .filter(|c| *c == '\'' || *c == '"')
            .with_context(|| format!("expected quote at byte {}", self.pos))?;
        self.bump();

        let triple = self.peek() == Some(quote) && self.peek_second() == Some(quote);
        if triple {
            self.bump();
            self.bump();
        }

        let mut out = String::new();
        loop {
            let Some(ch) = self.peek() else {
                bail!("unterminated string at byte {}", self.pos);
            };

            if ch == quote {
                if triple {
                    if self.rest().starts_with(&quote.to_string().repeat(3)) {
                        self.pos += 3;
                        break;
                    }
                    out.push(ch);
                    self.bump();
                    continue;
                }
                self.bump();
                break;
            }

            if !triple && (ch == '\n' || ch == '\r') {
                bail!("newline inside single-line string at byte {}", self.pos);
            }

            if ch == '\\' {
                self.bump();
                if raw {
                    // Raw strings keep the backslash.  A backslash before the
                    // quote still prevents termination, matching Python.
                    out.push('\\');
                    if let Some(next) = self.bump() {
                        out.push(next);
                    }
                    continue;
                }
                let Some(escaped) = self.bump() else {
                    bail!("unterminated escape at byte {}", self.pos);
                };
                match escaped {
                    '\n' => {}
                    '\r' => {
                        // CRLF line continuation.
                        self.eat('\n');
                    }
                    '\\' => out.push('\\'),
                    '\'' => out.push('\''),
                    '"' => out.push('"'),
                    'a' => out.push('\u{7}'),
                    'b' => out.push('\u{8}'),
                    'f' => out.push('\u{c}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'v' => out.push('\u{b}'),
                    'x' => out.push(self.parse_hex_escape(2)?),
                    'u' => out.push(self.parse_hex_escape(4)?),
                    'U' => out.push(self.parse_hex_escape(8)?),
                    '0'..='7' => out.push(self.parse_octal_escape(escaped)?),
                    'N' => bail!("named unicode escapes are not supported"),
                    other => {
                        // Python leaves unknown escapes as a backslash + char.
                        out.push('\\');
                        out.push(other);
                    }
                }
                continue;
            }

            out.push(ch);
            self.bump();
        }

        Ok(PyValue::Str(out))
    }

    fn parse_hex_escape(&mut self, digits: usize) -> Result<char> {
        let start = self.pos;
        let mut end = self.pos;
        for _ in 0..digits {
            let Some(ch) = self.peek() else {
                bail!("truncated unicode escape at byte {start}");
            };
            if !ch.is_ascii_hexdigit() {
                bail!("invalid unicode escape at byte {start}");
            }
            end += 1;
            self.bump();
        }
        let raw = self
            .input
            .get(start..end)
            .with_context(|| format!("invalid escape at byte {start}"))?;
        let code = u32::from_str_radix(raw, 16)
            .with_context(|| format!("invalid unicode escape \\u{raw}"))?;
        char::from_u32(code).with_context(|| format!("invalid unicode scalar U+{code:04X}"))
    }

    fn parse_octal_escape(&mut self, first: char) -> Result<char> {
        let mut value = first.to_digit(8).unwrap_or(0);
        for _ in 0..2 {
            match self.peek() {
                Some(ch) if ch.is_digit(8) => {
                    value = value * 8 + ch.to_digit(8).unwrap_or(0);
                    self.bump();
                }
                _ => break,
            }
        }
        char::from_u32(value).with_context(|| format!("invalid octal escape \\{value:o}"))
    }

    fn parse_number(&mut self) -> Result<PyValue> {
        self.count_node()?;
        let start = self.pos;
        let negative = match self.peek() {
            Some('-') => {
                self.bump();
                true
            }
            Some('+') => {
                self.bump();
                false
            }
            _ => false,
        };
        let digits_start = self.pos;

        // Radix-prefixed integers.
        if self.rest().starts_with("0x") || self.rest().starts_with("0X") {
            self.pos += 2;
            let value = self.parse_radix_digits(16, digits_start)?;
            return self.signed_int(value, negative, start);
        }
        if self.rest().starts_with("0o") || self.rest().starts_with("0O") {
            self.pos += 2;
            let value = self.parse_radix_digits(8, digits_start)?;
            return self.signed_int(value, negative, start);
        }
        if self.rest().starts_with("0b") || self.rest().starts_with("0B") {
            self.pos += 2;
            let value = self.parse_radix_digits(2, digits_start)?;
            return self.signed_int(value, negative, start);
        }

        let mut is_float = false;
        self.consume_decimal_digits();
        if self.peek() == Some('.') {
            is_float = true;
            self.bump();
            self.consume_decimal_digits();
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            let exponent_start = self.pos;
            self.consume_decimal_digits();
            if self.pos == exponent_start {
                bail!("missing exponent digits at byte {start}");
            }
        }

        if self.pos == digits_start {
            bail!("invalid number at byte {start}");
        }
        if self
            .peek()
            .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.')
        {
            bail!("invalid number suffix at byte {}", self.pos);
        }

        let token = &self.input[digits_start..self.pos];
        let cleaned: String = token.chars().filter(|c| *c != '_').collect();
        if is_float {
            let value: f64 = cleaned
                .parse()
                .with_context(|| format!("invalid float at byte {start}"))?;
            if !value.is_finite() {
                bail!("non-finite float at byte {start}");
            }
            Ok(PyValue::Float(if negative { -value } else { value }))
        } else {
            let value: i64 = cleaned
                .parse()
                .with_context(|| format!("integer out of range at byte {start}"))?;
            self.signed_int(value, negative, start)
        }
    }

    fn parse_radix_digits(&mut self, radix: u32, start: usize) -> Result<i64> {
        let digits_start = self.pos;
        while let Some(ch) = self.peek() {
            if ch == '_' {
                self.bump();
            } else if ch.is_digit(radix) {
                self.bump();
            } else {
                break;
            }
        }
        if self.pos == digits_start {
            bail!("missing digits after radix prefix at byte {start}");
        }
        if self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            bail!("invalid digit at byte {}", self.pos);
        }
        let raw = &self.input[digits_start..self.pos];
        let cleaned: String = raw.chars().filter(|c| *c != '_').collect();
        i64::from_str_radix(&cleaned, radix)
            .with_context(|| format!("integer out of range at byte {start}"))
    }

    fn signed_int(&self, value: i64, negative: bool, start: usize) -> Result<PyValue> {
        if negative {
            value
                .checked_neg()
                .map(PyValue::Int)
                .with_context(|| format!("integer out of range at byte {start}"))
        } else {
            Ok(PyValue::Int(value))
        }
    }

    fn consume_decimal_digits(&mut self) {
        while let Some(ch) = self.peek() {
            if ch == '_' || ch.is_ascii_digit() {
                self.bump();
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mintera_boolean() {
        assert!(parse_mintera("True").unwrap());
        assert!(!parse_mintera("False").unwrap());
        assert!(!parse_mintera("None").unwrap());
    }

    #[test]
    fn parses_mddo_sample() {
        // The real file contains a Windows-style path with an escape.
        let actions = parse_mddo("[1,\"temp\\rat.gif\",\"0-(800,800)\"]").unwrap();
        assert_eq!(actions.len(), 1);
        let PyValue::List(items) = &actions[0] else {
            panic!("expected list");
        };
        assert_eq!(items[0], PyValue::Int(1));
        assert_eq!(items[1], PyValue::Str("temp\rat.gif".to_string()));
        assert_eq!(items[2], PyValue::Str("0-(800,800)".to_string()));
    }

    #[test]
    fn parses_all_supported_literals() {
        let value = parse_python_literal(
            r#"{'a': [1, -2, 0x10, 0o10, 0b10, 1.5, 2e3], 'b': (True, False, None), 'c': "x"}"#,
        )
        .unwrap();
        let PyValue::Dict(pairs) = value else {
            panic!("expected dict");
        };
        assert_eq!(pairs.len(), 3);
        assert_eq!(pairs[0].0, PyValue::Str("a".to_string()));
        assert!(matches!(pairs[0].1, PyValue::List(_)));
    }

    #[test]
    fn parses_trailing_commas_and_grouping() {
        assert_eq!(
            parse_python_literal("[1, 2,]").unwrap(),
            PyValue::List(vec![PyValue::Int(1), PyValue::Int(2)])
        );
        assert_eq!(
            parse_python_literal("(1,)").unwrap(),
            PyValue::Tuple(vec![PyValue::Int(1)])
        );
        assert_eq!(parse_python_literal("(1)").unwrap(), PyValue::Int(1));
        assert_eq!(parse_python_literal("{}").unwrap(), PyValue::Dict(vec![]));
    }

    #[test]
    fn rejects_code_and_expressions() {
        for input in [
            "__import__('os').system('id')",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "1 + 1",
            "lambda: 1",
            "[x for x in range(3)]",
            "f'{1}'",
            "True and False",
            "os.system",
            "globals()",
            "{**{}}",
            "{1, 2}",
            "not True",
            "'unterminated",
            "[1, 2",
            "(1, 2",
            "Nonexistent",
        ] {
            assert!(
                parse_python_literal(input).is_err(),
                "should reject {input:?}"
            );
        }
    }

    #[test]
    fn rejects_overdeep_and_oversized_input() {
        let deep = "[".repeat(MAX_DEPTH + 2);
        assert!(parse_python_literal(&deep).is_err());

        let huge = "1".repeat(MAX_INPUT_BYTES + 1);
        assert!(parse_python_literal(&huge).is_err());
    }

    #[test]
    fn rejects_invalid_mddo_lines() {
        assert!(parse_mddo("[1, 'x', '0-(1,1)']\n__import__('os')").is_err());
        assert!(parse_mddo("1\n").is_err());
    }
}
