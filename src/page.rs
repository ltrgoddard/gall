// text as pages for the vision encoder: a fixed grid of Menlo glyphs
// (CoreText), gray, the same pixels on every run. a page url is
// "text:SPEC\nTEXT", SPEC "size,cell width,line height,columns,lines,ink"
// in pixels (ink 0: dark on light); vis::decode is skipped for it.
//   let (w, h, rgb) = page::draw(url_after_text_colon);
use std::ffi::c_void;
type P = *const c_void;
#[repr(C)]
struct Rect(f64, f64, f64, f64);

#[link(name = "CoreText", kind = "framework")]
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CFStringCreateWithCString(a: P, s: *const u8, e: u32) -> P;
    fn CFRelease(p: P);
    fn CTFontCreateWithName(n: P, s: f64, m: P) -> P;
    fn CTFontGetDescent(f: P) -> f64;
    fn CTFontGetAscent(f: P) -> f64;
    fn CTFontGetGlyphsForCharacters(f: P, c: *const u16, g: *mut u16,
                                    n: isize) -> bool;
    fn CTFontDrawGlyphs(f: P, g: *const u16, p: *const [f64; 2], n: usize,
                        c: P);
    fn CGColorSpaceCreateDeviceGray() -> P;
    fn CGBitmapContextCreate(d: *mut u8, w: usize, h: usize, bits: usize,
                             row: usize, cs: P, info: u32) -> P;
    fn CGContextSetGrayFillColor(c: P, g: f64, a: f64);
    fn CGContextSetShouldSmoothFonts(c: P, b: bool);
    fn CGContextFillRect(c: P, r: Rect);
}

// SPEC as numbers
fn spec(s: &str) -> [usize; 6] {
    let v: Vec<usize> = s.split(',').map(|v| v.trim().parse().unwrap_or(0))
        .collect();
    std::array::from_fn(|i| v.get(i).map_or(0, |&v| v).max((i < 5) as _))
}

// lines of at most c columns: tabs to 8, long lines wrapped
fn lines(t: &str, c: usize) -> Vec<String> {
    let mut o = vec![];
    for l in t.trim_end().split('\n') {
        let mut s = String::new();
        for ch in l.trim_end().chars() {
            match ch {
                '\t' => s += &" ".repeat(8 - s.chars().count() % 8),
                '\r' => {}
                c => s.push(c),
            }
        }
        let v: Vec<char> = s.chars().collect();
        o.extend(v.chunks(c).map(String::from_iter));
        if v.is_empty() {
            o.push(s);
        }
    }
    o
}

// the text in pages of l lines, each a page url
fn pages(t: &str, sp: &str) -> Vec<String> {
    let [.., c, l, _] = spec(sp);
    let v = lines(t, c);
    v.chunks(l).map(|p| format!("text:{sp}\n{}", p.join("\n"))).collect()
}

// "SPEC\nTEXT" (one page, cropped to its text, to 40 pixels) as rgb
pub fn draw(u: &str) -> (usize, usize, Vec<u8>) {
    let (sp, t) = u.split_once('\n').unwrap_or((u, ""));
    let [fs, cw, lh, c, l, ink] = spec(sp);
    let v = lines(t, c);
    let v = &v[..v.len().min(l)];
    let cols = v.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let (w, h) = ((cols * cw + 4).div_ceil(40) * 40,
        (v.len() * lh + 4).div_ceil(40) * 40);
    let mut x = vec![0u8; w * h];
    unsafe {
        let n = CFStringCreateWithCString(0 as _, c"Menlo".as_ptr() as _,
                                          0x08000100);
        let f = CTFontCreateWithName(n, fs as f64, 0 as _);
        let cs = CGColorSpaceCreateDeviceGray();
        let cx = CGBitmapContextCreate(x.as_mut_ptr(), w, h, 8, w, cs, 0);
        CGContextSetShouldSmoothFonts(cx, false);
        let (bg, fg) = if ink == 1 { (0., 1.) } else { (1., 0.) };
        CGContextSetGrayFillColor(cx, bg, 1.);
        CGContextFillRect(cx, Rect(0., 0., w as f64, h as f64));
        CGContextSetGrayFillColor(cx, fg, 1.);
        let (a, d) = (CTFontGetAscent(f), CTFontGetDescent(f));
        let base = ((lh as f64 - a - d) / 2. + d).round();
        let q = [b'?' as u16];
        let mut qg = [0u16];
        CTFontGetGlyphsForCharacters(f, q.as_ptr(), qg.as_mut_ptr(), 1);
        for (i, s) in v.iter().enumerate() {
            let y = (h - 2 - (i + 1) * lh) as f64 + base;
            let u: Vec<u16> = s.chars()
                .map(|c| u16::try_from(c as u32).unwrap_or(b'?' as u16))
                .collect();
            let mut g = vec![0u16; u.len()];
            CTFontGetGlyphsForCharacters(f, u.as_ptr(), g.as_mut_ptr(),
                                         u.len() as isize);
            let (mut g2, mut p) = (vec![], vec![]);
            for (j, (&g, &c)) in g.iter().zip(&u).enumerate() {
                if c != b' ' as u16 {
                    g2.push(if g == 0 { qg[0] } else { g });
                    p.push([(2 + j * cw) as f64, y]);
                }
            }
            CTFontDrawGlyphs(f, g2.as_ptr(), p.as_ptr(), g2.len(), cx);
        }
        [cx, cs, f, n].into_iter().for_each(|p| CFRelease(p));
    }
    (w, h, x.iter().flat_map(|&g| [g; 3]).collect())
}

// gall page SPEC FILE OUT.pgm: the pages of FILE, OUT with -1, -2 ...
pub fn main(a: &[String]) {
    let t = std::fs::read_to_string(&a[1]).unwrap();
    for (i, u) in pages(&t, &a[0]).iter().enumerate() {
        let (w, h, rgb) = draw(&u[5..]);
        let mut b = format!("P5\n{w} {h}\n255\n").into_bytes();
        b.extend(rgb.iter().step_by(3));
        let o = a[2].replace(".pgm", &format!("-{}.pgm", i + 1));
        std::fs::write(&o, b).unwrap();
        println!("{o}: {w} x {h}, {} rows", w / 40 * h / 40);
    }
}
