//! Cutting a text into whole sentences.

/// Words that end in a full stop without ending a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "st", "mt", "vs", "etc", "no", "vol", "ch", "jr", "sr", "prof",
    "capt", "col", "gen", "rev", "hon", "e.g", "i.e",
];

/// Whether a full stop at byte `at` of `text` ends a sentence: not after an
/// abbreviation or a single initial, and not inside a number.
pub(crate) fn full_stop_ends(text: &str, at: usize) -> bool {
    let before: String = text[..at]
        .chars()
        .rev()
        .take_while(|c| c.is_alphanumeric() || *c == '.')
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let next = text[at + 1..].chars().next();
    if next.is_some_and(|c| c.is_alphanumeric()) {
        return false;
    }
    let word = before.to_lowercase();
    let initial = word.chars().count() == 1
        && word.chars().all(char::is_alphabetic)
        && word != "i"
        && word != "a";
    !(initial || ABBREVIATIONS.contains(&word.as_str()))
}

/// The sentences of a book or any long text, each whole.
///
/// Lines wrapped for the page are joined back together, a Project Gutenberg
/// header and licence are left out, and the text is cut only where a
/// sentence really ends: at `.`, `!` or `?` (with any closing quotation
/// marks), or at the end of a paragraph. Paragraphs of a few words with no
/// closing mark, such as chapter headings, are dropped.
pub fn passages(text: &str) -> Vec<String> {
    let body = match (text.find("*** START OF"), text.find("*** END OF")) {
        (Some(start), Some(end)) if start < end => {
            let from = text[start..].find('\n').map_or(start, |n| start + n);
            &text[from..end]
        }
        _ => text,
    };
    let mut out = Vec::new();
    for paragraph in body.replace("\r\n", "\n").split("\n\n") {
        let flat = paragraph.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut start = 0;
        let mut chars = flat.char_indices().peekable();
        while let Some((at, c)) = chars.next() {
            let ends = match c {
                '!' | '?' => true,
                '.' => full_stop_ends(&flat, at),
                _ => false,
            };
            if !ends {
                continue;
            }
            let mut stop = at + c.len_utf8();
            while let Some(&(next, c)) = chars.peek() {
                if matches!(
                    c,
                    '.' | '!' | '?' | '"' | '\'' | '\u{201D}' | '\u{2019}' | ')'
                ) {
                    stop = next + c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            keep(&mut out, &flat[start..stop], true);
            start = stop;
        }
        keep(&mut out, &flat[start..], false);
    }
    out
}

fn keep(out: &mut Vec<String>, piece: &str, closed: bool) {
    let piece = piece.trim();
    let words = piece
        .split_whitespace()
        .filter(|w| w.chars().any(char::is_alphanumeric))
        .count();
    if words >= if closed { 1 } else { 5 } {
        out.push(piece.to_owned());
    }
}

#[cfg(test)]
mod tests {
    use super::passages;

    #[test]
    fn wrapped_lines_are_rejoined_and_cut_only_at_sentence_ends() {
        let text = "*** START OF THE PROJECT GUTENBERG EBOOK 84 ***\n\nLetter 1\n\n\
                    I am already far north of London, and as I walk\nin the streets of Petersburgh, \
                    I feel a cold\nnorthern breeze. Do you understand this\nfeeling? \u{201C}It was \
                    dark,\u{201D} said Mr. Kirwin, \u{201C}at 3.15 exactly.\u{201D}\n\n\
                    *** END OF THE PROJECT GUTENBERG EBOOK 84 ***\nlicence text here.";
        assert_eq!(
            passages(text),
            [
                "I am already far north of London, and as I walk in the streets of Petersburgh, I feel a cold northern breeze.",
                "Do you understand this feeling?",
                "\u{201C}It was dark,\u{201D} said Mr. Kirwin, \u{201C}at 3.15 exactly.\u{201D}",
            ]
        );
    }
}
