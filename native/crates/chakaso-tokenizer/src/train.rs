//! `train_subword_vocabulary`, ported: same rule, same tie-break, same merges.
//!
//! The most frequent adjacent pair with a count of at least `min_frequency` wins; ties go to the pair that
//! sorts first. Counts are over distinct pieces weighted by frequency, with an index from each pair to the
//! pieces that contain it so a merge touches only those. The heap holds `(count, Reverse(pair))` entries
//! that are invalidated lazily and re-armed with the current count when stale, exactly as the Python loop
//! does, so the selected pair is always the true maximum.
//!
//! What runs in parallel: pre-tokenizing and counting the input texts, the part that dominates on a large
//! corpus. The merge loop is sequential by nature: each merge depends on the counts the previous one left.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use rayon::prelude::*;

use crate::pretokenize::{pre_tokenize, PreTokenizer};
use crate::vocab::{TokenizerError, Vocabulary};
use crate::FIRST_MERGED_ID;

type Pair = (u32, u32);

fn pair_multiset(shape: &[u32]) -> HashMap<Pair, i64> {
    let mut out = HashMap::new();
    for w in shape.windows(2) {
        *out.entry((w[0], w[1])).or_insert(0) += 1;
    }
    out
}

fn apply(shape: &[u32], pair: Pair, merged: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(shape.len());
    let mut i = 0;
    while i < shape.len() {
        if i + 1 < shape.len() && shape[i] == pair.0 && shape[i + 1] == pair.1 {
            out.push(merged);
            i += 2;
        } else {
            out.push(shape[i]);
            i += 1;
        }
    }
    out
}

struct State {
    shapes: Vec<(Vec<u32>, i64)>,
    index: HashMap<Vec<u32>, usize>,
    pair_counts: HashMap<Pair, i64>,
    pair_to_shapes: HashMap<Pair, HashSet<usize>>,
}

impl State {
    fn add(&mut self, id: usize, heap: Option<&mut BinaryHeap<(i64, Reverse<Pair>)>>) {
        let (shape, freq) = (&self.shapes[id].0, self.shapes[id].1);
        let pairs = pair_multiset(shape);
        let mut heap = heap;
        for (pair, occ) in pairs {
            let count = self.pair_counts.entry(pair).or_insert(0);
            *count += occ * freq;
            self.pair_to_shapes.entry(pair).or_default().insert(id);
            if let Some(h) = heap.as_deref_mut() {
                h.push((*count, Reverse(pair)));
            }
        }
    }

    fn remove(&mut self, id: usize) {
        let (shape, freq) = (&self.shapes[id].0, self.shapes[id].1);
        for (pair, occ) in pair_multiset(shape) {
            let remaining = self.pair_counts.get(&pair).copied().unwrap_or(0) - occ * freq;
            if remaining > 0 {
                self.pair_counts.insert(pair, remaining);
            } else {
                self.pair_counts.remove(&pair);
            }
            if let Some(holders) = self.pair_to_shapes.get_mut(&pair) {
                holders.remove(&id);
                if holders.is_empty() {
                    self.pair_to_shapes.remove(&pair);
                }
            }
        }
    }
}

/// Learn merges from `texts` until the vocabulary holds `target_size` identifiers (or no pair qualifies).
pub fn train<S: AsRef<str> + Sync>(
    texts: &[S],
    target_size: usize,
    min_frequency: u32,
    rule: PreTokenizer,
) -> Result<Vocabulary, TokenizerError> {
    if target_size < FIRST_MERGED_ID as usize {
        return Err(TokenizerError::Invalid(format!("target_size must be >= {FIRST_MERGED_ID}, got {target_size}")));
    }
    if min_frequency < 1 {
        return Err(TokenizerError::Invalid("min_frequency must be >= 1".into()));
    }
    let counts: HashMap<String, i64> = texts
        .par_iter()
        .fold(HashMap::new, |mut acc: HashMap<String, i64>, text| {
            for piece in pre_tokenize(text.as_ref(), rule) {
                *acc.entry(piece.to_string()).or_insert(0) += 1;
            }
            acc
        })
        .reduce(HashMap::new, |mut a, b| {
            if a.len() < b.len() {
                return merge_into(b, a);
            }
            for (k, v) in b {
                *a.entry(k).or_insert(0) += v;
            }
            a
        });
    if counts.is_empty() {
        return Err(TokenizerError::Invalid("the texts produced no pieces".into()));
    }

    let mut state = State {
        shapes: Vec::new(),
        index: HashMap::new(),
        pair_counts: HashMap::new(),
        pair_to_shapes: HashMap::new(),
    };
    for (piece, freq) in counts {
        let shape: Vec<u32> = piece.as_bytes().iter().map(|&b| b as u32).collect();
        // Two distinct strings never share a byte shape, so every insert is new.
        let id = state.shapes.len();
        state.index.insert(shape.clone(), id);
        state.shapes.push((shape, freq));
        state.add(id, None);
    }
    let mut heap: BinaryHeap<(i64, Reverse<Pair>)> = state.pair_counts.iter().map(|(&p, &c)| (c, Reverse(p))).collect();
    let min = min_frequency as i64;
    let mut merges: Vec<Pair> = Vec::new();

    while FIRST_MERGED_ID as usize + merges.len() < target_size {
        let mut best = None;
        while let Some((count, Reverse(candidate))) = heap.pop() {
            let current = state.pair_counts.get(&candidate).copied().unwrap_or(0);
            if current == count {
                if current >= min {
                    best = Some(candidate);
                    break;
                }
            } else if current >= min {
                heap.push((current, Reverse(candidate)));
            }
        }
        let Some(best) = best else { break };
        let merged = FIRST_MERGED_ID + merges.len() as u32;
        merges.push(best);

        let mut affected: Vec<usize> =
            state.pair_to_shapes.remove(&best).map(|s| s.into_iter().collect()).unwrap_or_default();
        affected.sort_unstable();
        for id in affected {
            let freq = state.shapes[id].1;
            if freq == 0 {
                continue;
            }
            state.remove(id);
            let old = std::mem::take(&mut state.shapes[id].0);
            state.index.remove(&old);
            state.shapes[id].1 = 0;
            let new_shape = apply(&old, best, merged);
            let target = match state.index.get(&new_shape).copied() {
                Some(existing) => {
                    state.remove(existing);
                    state.shapes[existing].1 += freq;
                    existing
                }
                None => {
                    state.shapes[id] = (new_shape.clone(), freq);
                    state.index.insert(new_shape, id);
                    id
                }
            };
            state.add(target, Some(&mut heap));
        }
    }
    Vocabulary::new(merges, min_frequency, rule)
}

fn merge_into(mut big: HashMap<String, i64>, small: HashMap<String, i64>) -> HashMap<String, i64> {
    for (k, v) in small {
        *big.entry(k).or_insert(0) += v;
    }
    big
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_the_most_frequent_pair_first_and_round_trips() {
        let texts = ["the cat the hat the bat", "that thing there"];
        let v = train(&texts, 270, 2, PreTokenizer::SpacePrefixed).unwrap();
        // Python's train_subword_vocabulary on the same input yields exactly these merges and fingerprint.
        assert_eq!(v.merges(), &[(116, 104), (32, 257), (97, 116), (258, 101)]);
        assert_eq!(v.fingerprint(), "2651a62976057a24");
        for t in texts {
            assert_eq!(v.decode(&v.encode(t)).unwrap(), t);
        }
        let again = Vocabulary::from_json(&v.to_json()).unwrap();
        assert_eq!(again.fingerprint(), v.fingerprint());
    }
}
