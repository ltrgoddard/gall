// batched prefill (pf.metal, pfm.metal): up to ub tokens per pass.
//   let rest = m.prefill(&toks, 256);   // then step the rest; feed() does
// the math is sched() of model.rs with a token per threadgroup and a
// mat-mat for every weight, the small matrices included. kv, conv ring and
// pos end as after stepping. one cpu sync per visit sorts the (token, k)
// expert pairs by expert; their rows live in pe, in that order.
use super::{visits, Model, CS, N};
use crate::gguf::{blk, Tensor};
use crate::gpu::*;
use crate::mv::name;
use std::collections::HashMap;

pub const MM: &str = concat!(
    "#include <metal_stdlib>\n",
    include_str!("grids.metal"),
    include_str!("mv.metal"),
    include_str!("pfm.metal")
);
const OPS: &str = include_str!("pf.metal");
// regions of a token, in floats. 0 means "none" in params.
const PRE: usize = N; // prelude output
const H: usize = 2 * N; // residual stream
const X: usize = 3 * N; // q, k, v inputs
const XF: usize = 6 * N; // ffn input
const F: usize = 7 * N; // ffn_inp
const AO: usize = 8 * N; // attention output after wo
const D: usize = 9 * N; // expert output
const BK: usize = 10 * N; // normalized block stack, 5 deep
const VT: usize = 15 * N; // mixed inputs, 3
const CAT: usize = 18 * N; // control inputs, 3 x 2N
const GF: usize = 24 * N; // control gain and forget, 3 x 2N
const Q: usize = 30 * N; // q, gate, attention out: 3072 each
const G: usize = Q + 3072;
const O: usize = G + 3072;
const K: usize = O + 3072;
const V: usize = K + 1024;
const R: usize = V + 1024;
const SK: usize = R + 384; // the small mat-mats write 64 rows
const DK: usize = SK + 64;
const DV: usize = DK + 64;
const GC: usize = DV + 64; // control low rank, 3 x 64
const RT: usize = GC + 192; // router logits
const WT: usize = RT + 128;
const MSG: usize = WT + 8; // 12 layers x 4 messages
const STR: usize = MSG + 48 * N;

pub struct Pf {
    tb: usize, // tokens per pass, a multiple of 32; token tb is padding
    np: usize, // rows of pe: 8 per token, an expert padded to 8
    a: Buf,
    pe: Buf,  // per pair: gate_up N, situ 1152, down N
    id: Buf,  // 8 expert ids per token, then the pair of each
    col: Buf, // token | k << 16 of each pair
    tl: Buf,  // tiles of the mat-mats: (expert, first column, columns)
    ind: Buf, // grids of the expert dispatches, from sort
    rt: Buf,  // relative bias by token, q head, distance
    k: HashMap<&'static str, Pipe>,
    mm: HashMap<u32, Pipe>,
    dt: HashMap<u32, Pipe>, // dots, for the experts of few rows
    // PROF=1: by kind, gpu seconds, weight bytes, tile and real macs
    pt: std::cell::RefCell<std::collections::BTreeMap<String, [f64; 4]>>,
}

impl Pf {
    // ht: the tile type of the mat-mats (pfm.metal HT), half or float
    fn new(g: &Gpu, tb: usize, ht: &str) -> Pf {
        let d = format!("#define STR {STR}\n#define HT {ht}\n\
            #define HM simdgroup_{ht}8x8\n");
        let ks = ["prep", "ctl", "post", "relb", "attn", "mid", "top", "act", "dsum",
            "fin", "end", "msg", "sort", "cvs"];
        let ty = [1, 8, 12, 13, 14, 16, 17, 18, 20, 22, 40];
        let f = |t| if t == 1 { "mm_f16".into() } else { format!("mm_{}", name(t)) };
        let np = 8 * tb + 128 * 7;
        Pf {
            tb,
            np,
            a: g.buf(4 * (tb + 1) * STR),
            pe: g.buf(4 * (np * (2 * N + 1152) + N)), // and a zero place
            id: g.buf(4 * (16 * tb + 8)),
            col: g.buf(4 * np),
            tl: g.buf(12 * (tb / 32 + np / 8 + 128 + tb / 4 + 1)),
            ind: g.buf(48),
            rt: g.buf(4 * tb * 24 * 1024),
            k: ks.map(|k| (k, g.pipe(OPS, &d, k))).into(),
            mm: ty.map(|t| (t, g.pipe(MM, &d, &f(t)))).into(),
            dt: ty.map(|t| (t, g.pipe(MM, &d, &f(t).replace("mm", "dt")))).into(),
            pt: Default::default(),
        }
    }
}

impl Model {
    // evaluate toks but for a tail for step(): passes of ub tokens, then
    // one of the rest less the last token, if that is 16 or more.
    // self.t is the gpu seconds
    pub fn prefill<'a>(&mut self, toks: &'a [u32], ub: usize) -> &'a [u32] {
        self.prefill_tap(toks, ub, None)
    }

    // prefill(); tap(model, f) after each pass, before pos moves: f is the
    // drafter's 4 features of each token of the pass (DRAFT.md), 4 N each
    pub fn prefill_tap<'a>(&mut self, mut toks: &'a [u32], ub: usize,
                           mut tap: Option<&mut dyn FnMut(&Model, &[f32])>) -> &'a [u32] {
        self.t = 0.;
        self.stale(self.pos);
        while toks.len() > 16 {
            let (n, tb) = (ub.min(toks.len() - 1), ub.div_ceil(32) * 32);
            let pf = self.pf.take().filter(|p| p.tb >= tb);
            let pf = pf.unwrap_or_else(|| Pf::new(&self.gpu, tb, "half"));
            let mut ft = vec![0.; if tap.is_some() { 4 * N * n } else { 0 }];
            self.stage(&toks[..n]);
            self.t += self.pass(&pf, &toks[..n], &mut ft, None);
            if let Some(f) = &mut tap {
                f(self, &ft);
            }
            (self.pf, self.pos, toks) = (Some(pf), self.pos + n, &toks[n..]);
        }
        if let Some(p) = self.pf.as_ref().filter(|_| prof()) {
            for (k, [s, b, m, r]) in p.pt.take() {
                let [s, b, m, r] = [1e3 * s, b / 1e9, m / 1e9, r / 1e9];
                eprintln!("{k:8} {s:8.1} ms {b:6.2} GB {m:7.0} {r:7.0} GMAC");
            }
        }
        toks
    }

    // one pass over all of toks for dr.rs's long drafts, at f32 tiles, in
    // pf (its own buffers): ft as prefill_tap's, and the conv inputs of
    // token i of each slot k at row k nr + r0 + i of cv, CH floats a row.
    // pos stays; gpu seconds
    pub fn verify(&mut self, pf: &mut Option<Pf>, toks: &[u32], ft: &mut [f32],
                  cv: (&Buf, usize, usize)) -> f64 {
        self.stale(self.pos);
        let tb = toks.len().div_ceil(32) * 32;
        let p = pf.take().filter(|p| p.tb >= tb);
        let p = p.unwrap_or_else(|| Pf::new(&self.gpu, tb, "float"));
        self.stage(toks);
        let t = self.pass(&p, toks, ft, Some(cv));
        *pf = Some(p);
        t
    }

    // one pass over 16 <= t <= tb tokens; gpu seconds. ft, if not empty,
    // takes the residual entering visits 5, 23, 41 and the normed output;
    // cv as verify's
    fn pass(&self, pf: &Pf, toks: &[u32], ft: &mut [f32],
            cv: Option<(&Buf, usize, usize)>) -> f64 {
        let (t, pos, tb) = (toks.len(), self.pos, pf.tb);
        assert!(pos + t <= self.n_ctx, "context full");
        let (tl, ind) = (slice::<u32>(&pf.tl), slice::<u32>(&pf.ind));
        // tiles of the dense mat-mats: all tokens, to a multiple of 8; the
        // dot tiles after room for those of the experts
        let (nd, db) = (t.div_ceil(32), t.div_ceil(32) + pf.np / 8);
        // DT=n: experts of n rows or fewer by dots; SD=n: the small matrices
        // by dots up to n tokens; SKIM=lo,hi,k (lossy): rows lo..hi take k
        // experts. all off by default (IDEAS.md)
        let env = |k: &str, d: &str| -> Vec<usize> {
            let v = std::env::var(k).unwrap_or(d.into());
            v.split(',').map(|x| x.parse().unwrap()).collect()
        };
        let (dt, sd, sk) = (env("DT", "0")[0], env("SD", "0")[0], env("SKIM", "0,0,8"));
        // dense dot tiles of 4 tokens, from ds
        let ds = db + 128;
        for i in 0..t.div_ceil(4) {
            let d = [0, 4 * i, (t - 4 * i).min(4)].map(|v| v as u32);
            tl[3 * (ds + i)..][..3].copy_from_slice(&d);
        }
        for i in 0..nd {
            let n = (t.div_ceil(8) * 8 - 32 * i).min(32);
            tl[3 * i..3 * i + 3].copy_from_slice(&[0, 32 * i as u32, n as u32]);
        }
        let bufs = [&pf.a, &self.s, &self.kv, &self.cs, &pf.id, &pf.pe, &pf.col,
            &pf.rt, &pf.tl, &pf.ind];
        // PROF: each dispatch in a command buffer of its own
        let go = |e: &Enc, k: String, w: [usize; 3], f: &dyn Fn(&Enc)| {
            if !prof() {
                return f(e);
            }
            let s = self.gpu.run(f);
            let mut pt = pf.pt.borrow_mut();
            let a = pt.entry(k).or_default();
            a[0] += s;
            (0..3).for_each(|i| a[i + 1] += w[i] as f64);
        };
        macro_rules! k {
            ($e:expr, $n:expr, $g:expr, $th:expr, $($p:expr),*) => {{
                let mut p = [0u32; 24];
                let v = [$($p as u32),*];
                p[..v.len()].copy_from_slice(&v);
                go($e, $n.into(), [0; 3],
                    &|e| call(e, &pf.k[$n], &p, &bufs.map(|b| (b, 0)), $g, $th))
            }};
        }
        // y = W x over the tiles tl[t0..][..nt], those of sort past nd;
        // o = [ls, xo, xs, yo, ys]
        #[allow(clippy::too_many_arguments)]
        let mm = |e: &Enc, ty: u32, w: B, x: &Buf, y: &Buf, (t0, nt): (usize, usize),
                  o: [usize; 5], ni: usize, no: usize| {
            let rb = if ty == 1 { 2 * ni } else { ni / blk(ty).0 * blk(ty).1 };
            let p = [ni, no, rb, o[0], o[1], o[2], o[3], o[4]].map(|v| v as u32);
            let b = [w, (x, 0), (y, 0), (&pf.col, 0), (&pf.tl, 12 * t0)];
            let xp = t0 >= nd;
            let g = [no.div_ceil(64), if xp { ind[1] as usize } else { nt }, 1];
            // PROF: bytes of the distinct slabs, tile and real macs
            let mut wk = [0; 3];
            if prof() {
                let nt = g[1];
                let tl = &slice::<u32>(&pf.tl)[3 * t0..][..3 * nt];
                let (col, tl) = (slice::<u32>(&pf.col), tl.chunks(3));
                let tb = tb as u32;
                let mut ex: Vec<_> = tl.clone().map(|c| c[0]).collect();
                ex.dedup();
                let cs = tl.flat_map(|c| c[1] as usize..(c[1] + c[2]) as usize);
                let real = |&i: &usize| [i < t, col[i] != tb][xp as usize];
                let rc = cs.clone().filter(real).count();
                wk = [ex.len() * no * rb, g[0] * 64 * ni * cs.count(),
                    no * ni * rc];
            }
            let f = if ty == 1 { "f16" } else { name(ty) };
            let k = [["", "x "][xp as usize], f].concat();
            go(e, k, wk, &|e| match xp {
                true => calli(e, &pf.mm[&ty], &p, &b, (&pf.ind, 0), 128),
                _ => call(e, &pf.mm[&ty], &p, &b, g, 128),
            })
        };
        let dense = |e: &Enc, w: &Tensor, x: usize, y: usize, ni, no| {
            let o = [0, x, STR, y, STR];
            mm(e, w.ty, self.gpu.w(w), &pf.a, &pf.a, (0, nd), o, ni, no)
        };
        // a small f16 matrix at sh[w..]
        let small = |e: &Enc, w: usize, x: usize, y: usize, ni, no| {
            let (o, w) = ([0, x, STR, y, STR], (&self.sh, 2 * w));
            if t > sd {
                return mm(e, 1, w, &pf.a, &pf.a, (0, nd), o, ni, no);
            }
            let p = [ni, no, 2 * ni, 0, x, STR, y, STR].map(|v| v as u32);
            let b = [w, (&pf.a, 0), (&pf.a, 0), (&pf.col, 0), (&pf.tl, 12 * ds)];
            let g = [no / 8, t.div_ceil(4), 1];
            go(e, "d f16".into(), [no * ni * 2, no * ni * t, no * ni * t], &|e| {
                call(e, &pf.dt[&1], &p, &b, g, 128)
            })
        };
        // controls c0.. of the nx inputs in VT of a looped layer, to x
        let ctl = |e: &Enc, w: u32, c0: usize, nx: usize, msg: usize, x: usize,
                   nw: [u32; 3]| {
            for j in 0..nx {
                let c = w as usize + (c0 + j) * 256 * N;
                small(e, c, CAT + j * 2 * N, GC + j * 64, 2 * N, 64);
                small(e, c + 128 * N, GC + j * 64, GF + j * 2 * N, 64, 2 * N);
            }
            k!(e, "ctl", [t, 1, 1], 32, 0, 0, 0, 0, 0, x, nx, msg, 0, c0, nw[0],
                nw[1], nw[2], VT, 0, GF);
        };
        let g1 = [t, 1, 1];
        let vs = visits();
        // blocks on the stack at prep and at mid of each visit
        let mut nb = 0;
        let nbs: Vec<_> = vs
            .iter()
            .map(|&(i, ..)| {
                nb = if i == 6 { 1 } else { nb };
                let a = nb;
                nb += (i % 6 == 0) as usize;
                (a, nb)
            })
            .collect();
        // a visit up to the router
        let head = |e: &Enc, v: usize| {
            let ((i, slot, pass), l) = (vs[v], &self.l[vs[v].0]);
            let h = if i == 6 { PRE } else { H };
            let msg = if pass > 0 { MSG + (i - 6) * 4 * N } else { 0 };
            let nx = if pass > 0 || !l.swa { 3 } else { 1 };
            let x = |j: usize| X + (nx / 3) * j * N;
            k!(e, "prep", g1, 32, h, BK, nbs[v].0, l.nq, l.aq, X, nx, msg, 0, 0,
                l.nw[0], l.nw[1], l.nw[2], VT, CAT);
            if msg > 0 {
                ctl(e, l.ctl, 0, 3, msg, X, l.nw);
            }
            dense(e, l.q, x(0), Q, N, 3072);
            dense(e, l.k, x(1), K, N, 1024);
            dense(e, l.v, x(2), V, N, 1024);
            dense(e, l.rel, x(0), R, N, 384);
            dense(e, l.gate, x(0), G, N, 3072);
            small(e, l.sink as usize, x(0), SK, N, 24);
            if !l.swa {
                small(e, l.kd as usize, x(1), DK, N, 32);
                small(e, l.vd as usize, x(2), DV, N, 32);
            }
            let (cs, kv, dk) = (slot * CS, self.kvo[slot], if l.swa { 0 } else { DK });
            k!(e, "post", g1, 32, Q, K, V, R, l.qc, l.rc, l.kc, l.vc, dk, DV, cs, pos,
                l.swa, self.hp[0].to_bits(), self.hp[1].to_bits(),
                self.hp[2].to_bits(), self.hp[3].to_bits(), kv);
            k!(e, "relb", [32, 24, t], 32, R, l.rb);
            // bound the keys of one dispatch
            let tq = ((1 << 22) / if l.swa { 1024 } else { pos + t }).max(8) / 8 * 8;
            for t0 in (0..t).step_by(tq) {
                let n = (t - t0).min(tq);
                k!(e, "attn", [8, n.div_ceil(8), 1], 96, Q, 0, SK, kv, G, pos, l.swa,
                    0, O, t0, t);
            }
            dense(e, l.o, O, AO, 3072, N);
            k!(e, "mid", g1, 32, F, BK, nbs[v].1, 1, l.fq, XF, 1, msg, 0, 3, l.fnw,
                0, 0, VT, CAT, 0, AO, if i % 6 == 0 { 0 } else { h }, cs + 2048,
                l.apc, pos);
            if msg > 0 {
                ctl(e, l.ctl, 3, 1, msg, XF, [l.fnw, 0, 0]);
            }
            small(e, l.gi as usize, XF, RT, N, 128);
            k!(e, "top", g1, 32, RT, l.pb, WT, sk[0], sk[1], sk[2], pos);
            k!(e, "sort", [1, 1, 1], 1024, t, tb, nd, dt, rows(l.gu.ty), db,
                rows(l.dn.ty), pf.np);
        };
        // dots over the dot tiles, grid i of ind; as mm
        let dots = |e: &Enc, ty: u32, w: B, x: &Buf, i: usize, o: [usize; 5],
                    ni: usize, no: usize| {
            let rb = ni / blk(ty).0 * blk(ty).1;
            let p = [ni, no, rb, o[0], o[1], o[2], o[3], o[4]].map(|v| v as u32);
            let b = [w, (x, 0), (&pf.pe, 0), (&pf.col, 0), (&pf.tl, 12 * db)];
            let nk = ind[3 * i + 1] as usize;
            let c: usize = (0..nk).map(|k| tl[3 * (db + k) + 2] as usize).sum();
            let wk = [nk * no * rb, c * no * ni, c * no * ni];
            go(e, ["d ", name(ty)].concat(), wk, &|e| {
                calli(e, &pf.dt[&ty], &p, &b, (&pf.ind, 12 * i), 128)
            })
        };
        // the rest: np pairs in the tiles tl[nd..][..ne], dots after
        let (gu, hh, dn) = (0, pf.np * N, pf.np * (N + 1152));
        let tail = |e: &Enc, v: usize| {
            let ((i, slot, pass), l) = (vs[v], &self.l[vs[v].0]);
            let (w, o) = (self.gpu.w(l.gu), [1, XF, STR, gu, N]);
            mm(e, l.gu.ty, w, &pf.a, &pf.pe, (nd, 0), o, N, N);
            dots(e, l.gu.ty, w, &pf.a, 1, o, N, N);
            let p = [gu, hh, WT, l.us as usize, l.ds as usize].map(|v| v as u32);
            go(e, "act".into(), [0; 3], &|e| {
                let b = bufs.map(|b| (b, 0));
                calli(e, &pf.k["act"], &p, &b, (&pf.ind, 36), 32)
            });
            let (w, o) = (self.gpu.w(l.dn), [0, hh, 1152, dn, N]);
            mm(e, l.dn.ty, w, &pf.pe, &pf.pe, (nd, 0), o, 1152, N);
            dots(e, l.dn.ty, w, &pf.pe, 2, o, 1152, N);
            k!(e, "dsum", g1, 32, dn, D, 8 * (tb + 1));
            let cs = slot * CS;
            k!(e, "fin", g1, 32, D, F, if i == 5 { PRE } else { H }, cs + 4352,
                l.fpc, pos);
            k!(e, "end", g1, 32, pos, t, K, V, AO, D, cs);
            if let Some((b, r0, nr)) = cv {
                let p = [slot * nr + r0, K, V, AO, D].map(|v| v as u32);
                go(e, "cvs".into(), [0; 3], &|e| {
                    call(e, &pf.k["cvs"], &p, &[(&pf.a, 0), (b, 0)], g1, 32)
                });
            }
            if i == 17 && pass < 2 {
                k!(e, "msg", g1, 32, BK + 2 * N, H, self.mq, MSG);
            }
        };
        let em = |e: &Enc, x, y| go(e, "embd".into(), [0; 3], &|e| {
            self.embd(e, x, y)
        });
        // one command buffer, or one up to each visit the drafter taps
        let (mut gpu, mut oc, mut v0) = (0., [0; 3], 0);
        let cut: &[usize] = if ft.is_empty() { &[48] } else { &[5, 23, 41, 48] };
        for (i, &v1) in cut.iter().enumerate() {
            gpu += self.gpu.run(|e| for v in v0..=v1 {
                if v == 0 {
                    for (i, &x) in toks.iter().enumerate() {
                        em(e, x, (&pf.a, 4 * (i * STR + H)));
                    }
                    k!(e, "prep", g1, 32, H, BK, 0, 0, 0, H, 1, 0, 0, 0, self.tn, 0,
                        0, VT);
                    // an image row is the stream as it is: no norm
                    for (i, &x) in toks.iter().enumerate() {
                        if x >= super::IMG {
                            em(e, x, (&pf.a, 4 * (i * STR + H)));
                        }
                    }
                } else {
                    tail(e, v - 1);
                }
                if v < vs.len() {
                    head(e, v);
                    // PROF: each dispatch has run, so the sort is there
                    if prof() {
                        let k = (0..ind[4] as usize).map(|k| tl[3 * (db + k) + 2]);
                        oc = [oc[0] + 32 * ind[1], oc[1] + ind[10], oc[2] + k.sum::<u32>()];
                    }
                } else if !ft.is_empty() {
                    k!(e, "prep", g1, 32, H, BK, nbs[v - 1].1, 1, self.oq, X, 1, 0, 0,
                        0, self.on, 0, 0, VT);
                }
            });
            v0 = v1 + 1;
            if !ft.is_empty() {
                let o = if i == 3 { X } else { H };
                for (k, f) in ft.chunks_mut(4 * N).enumerate() {
                    let a = &slice::<f32>(&pf.a)[k * STR + o..][..N];
                    f[i * N..][..N].copy_from_slice(a);
                }
            }
        }
        if prof() {
            let [q, p, k] = oc.map(|v| v as f64 / 48.);
            eprintln!("{t} rows, a visit: {p:.0} places, {q:.0} in tiles, \
                {k:.1} by dots");
        }
        gpu
    }
}

// rows of a dot threadgroup's simdgroup (mv.metal)
fn rows(ty: u32) -> usize {
    match ty {
        8 => 4,
        16 | 17 | 18 | 22 => 8,
        _ => 2,
    }
}

fn prof() -> bool {
    std::env::var("PROF").is_ok()
}

// gall tails MODEL TOKENS [--draft FILE] [-p 3000] [-r 3] [--n 1,2,..]:
// median ms to feed n tokens after a held prefix of p, the last stepped
pub fn tails(a: &[String]) {
    let opt = |k: &str| a.iter().position(|x| x == k).map(|i| &*a[i + 1]);
    let v = |s: &str| s.split(',').map(|x| x.parse().unwrap()).collect();
    let toks = crate::ids(&a[1]);
    let p: usize = opt("-p").map_or(3000, |x| x.parse().unwrap());
    let r: usize = opt("-r").map_or(3, |x| x.parse().unwrap());
    let ns: Vec<usize> = v(opt("--n").unwrap_or("1,2,4,8,16,32,64,128,256,512"));
    let mut m = Model::open(&a[0], p + 1024);
    m.reset();
    let d = opt("--draft").map(|f| crate::dr::Dr::open(&mut m, f, p + 1024));
    let feed = |m: &mut Model, t: &[u32]| match &d {
        Some(d) => {
            let (l, h) = t.split_last().unwrap();
            if !h.is_empty() {
                d.feed(m, h);
            }
            d.step(m, *l)
        }
        None => m.feed(t),
    };
    feed(&mut m, &toks[..p]);
    m.save();
    let (mut ms, mut nx) = (vec![vec![]; ns.len()], vec![0; ns.len()]);
    for _ in 0..r {
        for (i, &n) in ns.iter().enumerate() {
            assert!(m.truncate(p));
            let t0 = std::time::Instant::now();
            nx[i] = feed(&mut m, &toks[p..p + n]);
            ms[i].push(1e3 * t0.elapsed().as_secs_f64());
        }
    }
    for ((n, mut t), x) in ns.into_iter().zip(ms).zip(nx) {
        t.sort_by(f64::total_cmp);
        let t = t[t.len() / 2];
        println!("{n:4} {t:8.1} ms {:6.1} a row, next {x}", t / n as f64);
    }
}

// time the mat-mat on random bytes: no model
pub fn bench() {
    let g = Gpu::new();
    let d = format!("#define STR {STR}\n");
    let (ni, no, t) = (N, 3072, 256);
    let (w, a, col, tl) = (g.buf(no * ni * 2), g.buf(4 * 257 * STR), g.buf(4096), g.buf(4096));
    let mut s = 1u32;
    for b in slice::<u8>(&w) {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (s >> 24) as u8 & 0x3f;
    }
    slice::<f32>(&a).fill(0.01);
    for i in 0..t / 32 {
        slice::<u32>(&tl)[3 * i..3 * i + 3].copy_from_slice(&[0, 32 * i as u32, 32]);
    }
    for ty in [8u32, 14, 18, 40] {
        let p = g.pipe(MM, &d, &format!("mm_{}", name(ty)));
        let rb = ni / blk(ty).0 * blk(ty).1;
        let pm = [ni, no, rb, 0, X, STR, Q, STR].map(|v| v as u32);
        for _ in 0..2 {
            let s = g.run(|e| {
                for _ in 0..10 {
                    let b = [(&w, 0), (&a, 0), (&a, 0), (&col, 0), (&tl, 0)];
                    call(e, &p, &pm, &b, [no / 64, t / 32, 1], 128);
                }
            });
            let mac = (10 * ni * no * t) as f64;
            println!("{}: {:.2} ms, {:.0} GMAC/s", name(ty), 100. * s, mac / s / 1e9);
        }
    }
}
