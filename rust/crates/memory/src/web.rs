//! The word web: which words have been remembered together.

use std::collections::HashMap;

use clanker_vadugwi::{Raw, Vadugwi};

pub(crate) type WordId = u32;

#[derive(Default)]
pub(crate) struct Web {
    ids: HashMap<String, WordId>,
    words: Vec<String>,
    /// For each word, the episodes containing it, ascending.
    postings: Vec<Vec<u32>>,
    /// For each episode, its distinct words, ascending.
    episode_words: Vec<Vec<WordId>>,
    /// For each word, the summed endings of the episodes containing it.
    endings: Vec<Raw>,
}

/// Memories that must carry a word before it tips from heard into
/// understood, and its ties to other words start to be followed.
pub(crate) const TIP_WEIGHT: usize = 8;

/// Words that hold a sentence together without saying what it is about.
/// They are left out of the web: "the" has been in the room for every
/// memory, so it would tie every memory to every other. This list stands in
/// for the sentence engine's structural roles until that classifier is
/// ported.
const FUNCTION_WORDS: &[&str] = &[
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at",
    "back", "be", "because", "been", "before", "being", "but", "by", "can", "could", "did", "do",
    "does", "doing", "down", "for", "from", "had", "has", "have", "having", "he", "her", "here",
    "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "my",
    "no", "nor", "not", "of", "off", "on", "or", "our", "out", "over", "she", "so", "some", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "too",
    "up", "us", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "why", "will", "with", "would", "you", "your",
];

/// The content words of a text: lowercased runs of letters, digits and
/// apostrophes, minus function words.
pub(crate) fn tokenize(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '\u{2019}'))
        .map(|w| w.replace('\u{2019}', "'").trim_matches('\'').to_lowercase())
        .filter(|w| !w.is_empty() && FUNCTION_WORDS.binary_search(&w.as_str()).is_err())
}

impl Web {
    pub fn add_episode(&mut self, text: &str, after: Vadugwi) {
        let episode = self.episode_words.len() as u32;
        let mut words: Vec<WordId> = tokenize(text).map(|w| self.intern(w)).collect();
        words.sort_unstable();
        words.dedup();
        for &w in &words {
            self.postings[w as usize].push(episode);
            for (sum, x) in self.endings[w as usize].iter_mut().zip(after.to_raw()) {
                *sum += x;
            }
        }
        self.episode_words.push(words);
    }

    /// Whether a word has tipped into something understood: enough
    /// memories carry it that what it keeps company with is a pattern and
    /// not an accident.
    pub fn understood(&self, word: WordId) -> bool {
        self.postings[word as usize].len() >= TIP_WEIGHT
    }

    /// Every word that has tipped, heaviest first.
    pub fn concepts(&self) -> Vec<(WordId, usize)> {
        let mut out: Vec<(WordId, usize)> = (0..self.postings.len())
            .map(|w| (w as WordId, self.postings[w].len()))
            .filter(|&(_, weight)| weight >= TIP_WEIGHT)
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    fn intern(&mut self, word: String) -> WordId {
        if let Some(&id) = self.ids.get(&word) {
            return id;
        }
        let id = self.words.len() as WordId;
        self.ids.insert(word.clone(), id);
        self.words.push(word);
        self.postings.push(Vec::new());
        self.endings.push([0.0; 7]);
        id
    }

    /// Distinct content words of a text that the web already knows.
    pub fn known_words(&self, text: &str) -> Vec<WordId> {
        let mut words: Vec<WordId> = tokenize(text).filter_map(|w| self.id(&w)).collect();
        words.sort_unstable();
        words.dedup();
        words
    }

    /// Number of episodes in the web.
    pub fn episodes(&self) -> usize {
        self.episode_words.len()
    }

    pub fn id(&self, word: &str) -> Option<WordId> {
        self.ids.get(word).copied()
    }

    pub fn word(&self, id: WordId) -> &str {
        &self.words[id as usize]
    }

    /// How episodes containing this word have tended to end, and how many
    /// there were.
    pub fn feeling(&self, id: WordId) -> (Vadugwi, usize) {
        let count = self.postings[id as usize].len();
        let mean: Raw = std::array::from_fn(|k| self.endings[id as usize][k] / count as f64);
        (Vadugwi::from_raw(&mean), count)
    }

    pub fn episodes_with(&self, id: WordId) -> &[u32] {
        &self.postings[id as usize]
    }

    pub fn words_of(&self, episode: u32) -> &[WordId] {
        &self.episode_words[episode as usize]
    }

    /// How much a word tells you: rare words weigh more.
    pub fn information(&self, id: WordId) -> f64 {
        let total = self.episode_words.len() as f64;
        (1.0 + total / self.postings[id as usize].len() as f64).ln()
    }

    /// The episodes that carry both words, ascending.
    pub fn shared(&self, a: WordId, b: WordId) -> Vec<u32> {
        let (x, y) = (&self.postings[a as usize], &self.postings[b as usize]);
        let (mut i, mut j) = (0, 0);
        let mut out = Vec::new();
        while i < x.len() && j < y.len() {
            match x[i].cmp(&y[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    out.push(x[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        out
    }

    /// The words most strongly tied to `id`: the episodes the two share
    /// beyond what chance would give two unrelated words that common,
    /// over the geometric mean of their episode counts. Words that merely
    /// turn up everywhere score near zero. Strongest first, ties by word id.
    pub fn associates(&self, id: WordId, limit: usize) -> Vec<(WordId, f64)> {
        let own = &self.postings[id as usize];
        let mut shared: HashMap<WordId, u32> = HashMap::new();
        for &episode in own {
            for &other in &self.episode_words[episode as usize] {
                if other != id {
                    *shared.entry(other).or_default() += 1;
                }
            }
        }
        let mut out: Vec<(WordId, f64)> = shared
            .into_iter()
            .map(|(other, n)| {
                let pair = (own.len() * self.postings[other as usize].len()) as f64;
                let by_chance = pair / self.episode_words.len() as f64;
                (other, (f64::from(n) - by_chance) / pair.sqrt())
            })
            .filter(|&(_, strength)| strength > 0.0)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out.truncate(limit);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn function_words_are_sorted_for_binary_search() {
        assert!(FUNCTION_WORDS.windows(2).all(|p| p[0] < p[1]));
    }

    #[test]
    fn tokenize_keeps_content_words_only() {
        let words: Vec<String> =
            tokenize("The WOOD statue, in Grandpa's shop -- it's 木工!").collect();
        assert_eq!(
            words,
            ["wood", "statue", "grandpa's", "shop", "it's", "木工"]
        );
    }
}
