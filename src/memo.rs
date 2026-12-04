// answers from past turns: at temperature 0 an answer is a function of
// its prompt, so the tokens generated after a prompt are kept, a file per
// prompt hash in ~/.cache/gall/memo (the newest KEEP), and offered again
// as a draft: verified like any other, so the answer cannot change
use std::hash::{DefaultHasher, Hash, Hasher};
use std::{fs, path::PathBuf};

const KEEP: usize = 256;

fn hash(p: &[u32], salt: u8) -> u64 {
    let mut h = DefaultHasher::new();
    (salt, p).hash(&mut h);
    h.finish()
}

fn path(p: &[u32]) -> PathBuf {
    let d = crate::up::cache().join("memo");
    d.join(format!("{:016x}", hash(p, 0)))
}

// the answer last generated after prompt p, if any. a file starts with a
// second hash of the prompt, against a collision
pub fn get(p: &[u32]) -> Vec<u32> {
    let b = fs::read(path(p)).unwrap_or_default();
    if b.len() < 8 || b[..8] != hash(p, 1).to_le_bytes() {
        return vec![];
    }
    let le = |c: &[u8]| u32::from_le_bytes(c.try_into().unwrap());
    b[8..].chunks_exact(4).map(le).collect()
}

pub fn put(p: &[u32], a: &[u32]) {
    let f = path(p);
    let d = f.parent().unwrap();
    _ = fs::create_dir_all(d);
    let mut b = hash(p, 1).to_le_bytes().to_vec();
    b.extend(a.iter().flat_map(|t| t.to_le_bytes()));
    let t = f.with_extension("tmp");
    if fs::write(&t, b).is_ok() {
        _ = fs::rename(t, &f);
    }
    let age = |p: &PathBuf| p.metadata().and_then(|m| m.modified()).ok();
    let mut old: Vec<_> = fs::read_dir(d).into_iter().flatten().flatten()
        .map(|e| e.path()).collect();
    if old.len() > KEEP {
        old.sort_by_key(|p| std::cmp::Reverse(age(p)));
        old.iter().skip(KEEP).for_each(|p| _ = fs::remove_file(p));
    }
}
