//! Little-endian packing for the weights file.

use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct Pack(pub Vec<u8>);

impl Pack {
    pub fn u32(&mut self, x: u32) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    pub fn f32s(&mut self, xs: &[f32]) {
        for x in xs {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
    pub fn text(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.0.extend_from_slice(s.as_bytes());
    }
    /// A table in key order, so the same weights always make the same file.
    pub fn table<K: Ord + Copy + std::hash::Hash, V>(
        &mut self,
        table: &HashMap<K, V>,
        mut each: impl FnMut(&mut Self, K, &V),
    ) {
        let mut keys: Vec<K> = table.keys().copied().collect();
        keys.sort_unstable();
        self.u32(keys.len() as u32);
        for key in keys {
            each(self, key, &table[&key]);
        }
    }
}

/// Every read is checked: a damaged file gives `None`, never a panic.
pub(crate) struct Unpack<'a>(pub &'a [u8]);

impl<'a> Unpack<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.0.len() {
            return None;
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Some(head)
    }
    pub fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    pub fn f32s<const N: usize>(&mut self) -> Option<[f32; N]> {
        let mut out = [0.0; N];
        for x in &mut out {
            *x = f32::from_le_bytes(self.take(4)?.try_into().ok()?);
        }
        Some(out)
    }
    pub fn text(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        Some(std::str::from_utf8(self.take(n)?).ok()?.to_owned())
    }
}
