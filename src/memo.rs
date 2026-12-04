// answers from past turns, a file per prompt hash in ~/.cache/gall/memo
// (the newest KEEP). at temperature 0 an answer is a function of its
// prompt, so the last answer to the same prompt is offered again as a
// draft; all of them are a source of copies for the calls of a new answer.
// drafts are verified like any other, so the answer cannot change
use std::hash::{DefaultHasher, Hash, Hasher};
use std::{fs, path::PathBuf};

const KEEP: usize = 256;

fn hash(p: &[u32], salt: u8) -> u64 {
    let mut h = DefaultHasher::new();
    (salt, p).hash(&mut h);
    h.finish()
}

fn dir() -> PathBuf {
    crate::up::cache().join("memo")
}

fn path(p: &[u32]) -> PathBuf {
    dir().join(format!("{:016x}", hash(p, 0)))
}

// a file: a second hash of the prompt, against a collision, then the answer
fn toks(b: &[u8]) -> Vec<u32> {
    let le = |c: &[u8]| u32::from_le_bytes(c.try_into().unwrap());
    b.get(8..).unwrap_or_default().chunks_exact(4).map(le).collect()
}

// the answer last generated after prompt p, if any
pub fn get(p: &[u32]) -> Vec<u32> {
    let b = fs::read(path(p)).unwrap_or_default();
    match b.get(..8) {
        Some(h) if h == hash(p, 1).to_le_bytes() => toks(&b),
        _ => vec![],
    }
}

// the files, oldest first
fn ls() -> Vec<PathBuf> {
    let age = |p: &PathBuf| p.metadata().and_then(|m| m.modified()).ok();
    let mut v: Vec<_> = fs::read_dir(dir()).into_iter().flatten().flatten()
        .map(|e| e.path()).collect();
    v.sort_by_key(age);
    v
}

// every answer kept, oldest first
pub fn past() -> Vec<Vec<u32>> {
    ls().iter().map(|f| toks(&fs::read(f).unwrap_or_default())).collect()
}

pub fn put(p: &[u32], a: &[u32]) {
    let f = path(p);
    _ = fs::create_dir_all(dir());
    let mut b = hash(p, 1).to_le_bytes().to_vec();
    b.extend(a.iter().flat_map(|t| t.to_le_bytes()));
    let t = f.with_extension("tmp");
    if fs::write(&t, b).is_ok() {
        _ = fs::rename(t, &f);
    }
    let old = ls();
    old.iter().take(old.len().saturating_sub(KEEP))
        .for_each(|p| _ = fs::remove_file(p));
}
