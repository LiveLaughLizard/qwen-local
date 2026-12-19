// Inkling2 uses the GPT-4o split. Handle the trailing whitespace lookahead
// separately because Rust regex does not implement lookaround.
pub(super) fn inkling_pieces(mut s: &str) -> impl Iterator<Item = &str> {
    use std::sync::LazyLock;
    static PIECE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(concat!(
        r"^[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"|^[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"|^\p{N}{1,3}|^ ?[^\s\p{L}\p{N}]+[\r\n/]*|^\s*[\r\n]+|^\s+"
    )).unwrap()
    });
    std::iter::from_fn(move || {
        if s.is_empty() {
            return None;
        }
        let mut n = PIECE.find(s).unwrap().end();
        let piece = &s[..n];
        if n < s.len() && !piece.contains(['\r', '\n']) && piece.chars().all(char::is_whitespace) {
            let last = piece.char_indices().next_back().unwrap().0;
            if last > 0 {
                n = last;
            }
        }
        let (part, rest) = s.split_at(n);
        s = rest;
        Some(part)
    })
}

#[test]
fn inkling_splits() {
    assert_eq!(
        inkling_pieces("I'm  here1234!\n中文").collect::<Vec<_>>(),
        ["I'm", " ", " here", "123", "4", "!\n", "中文"]
    );
}
