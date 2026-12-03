// gall up [ctx] [serve flags] | down | log | model | test: the server as a background
// process (port 9940; log and pid in ~/.cache/gall), the model path, and a
// greedy self-test against 64 reference tokens from llama.cpp
use std::os::{fd::IntoRawFd, unix::process::CommandExt};
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
use std::process::{exit, Command, Stdio};
use std::{env, fs, net::TcpStream, path::PathBuf, thread, time::Duration};

const REPO: &str = "unsloth/Inkling-2-Mini-GGUF";
const REV: &str = "8078d149286eec7193795413b9e0643da6d11fa1";
const FILE: &str = "Inkling-2-Mini-UD-IQ3_XXS.gguf";
pub const MMPROJ: &str = "mmproj-F16.gguf"; // the vision encoder
pub const DRAFT: &str = "dspark-Inkling-2-Mini-Q8_0.gguf"; // the drafter

pub fn cache() -> PathBuf {
    let d = PathBuf::from(env::var("HOME").unwrap()).join(".cache/gall");
    fs::create_dir_all(&d).unwrap();
    d
}

// $GALL_MODEL, the hugging face cache, ~/.cache/gall, else a download
pub fn model() -> String {
    if let Ok(m) = env::var("GALL_MODEL") {
        return m;
    }
    let hub = format!("huggingface/hub/models--{}/snapshots",
                      REPO.replace('/', "--"));
    let hub = cache().parent().unwrap().join(hub);
    let hit = fs::read_dir(hub).ok().into_iter().flatten()
        .flatten().map(|d| d.path().join(FILE)).find(|p| p.exists());
    let p = hit.unwrap_or(cache().join(FILE));
    // one fetch at a time: two curls on a .part make a file of both
    let l = fs::File::create(cache().join("fetch.lock")).unwrap();
    unsafe { libc::flock(l.into_raw_fd(), libc::LOCK_EX) };
    // the head table (104 MB) that the drafter before mainline's needed
    for f in fs::read_dir(cache()).unwrap().flatten().map(|f| f.path()) {
        if f.extension().is_some_and(|e| e == "dr") {
            fs::remove_file(f).ok();
        }
    }
    for (f, gb) in [(FILE, 11.7), (MMPROJ, 0.6), (DRAFT, 0.5)] {
        let p = p.with_file_name(f);
        // a drafter of the layout before mainline's is fetched again
        if p.exists() && (f != DRAFT || crate::dr::usable(&p)) {
            continue;
        }
        eprintln!("gall: fetching {f} ({gb}GB) to {}", p.display());
        let part = p.with_extension("part");
        let url = format!("https://huggingface.co/{REPO}/resolve/{REV}/{f}");
        let c = Command::new("curl").args(["-fL", "-C", "-", "-o"])
            .arg(&part).arg(url).status();
        // the server runs without the encoder or the drafter
        if !c.is_ok_and(|s| s.success()) {
            eprintln!("gall: download of {f} failed; run again to resume");
            if f == FILE {
                exit(1)
            }
            continue;
        }
        fs::rename(part, &p).unwrap();
    }
    p.to_str().unwrap().into()
}

fn sys(k: &str) -> i32 {
    let (mut v, mut n) = (0i32, 4usize);
    let k = std::ffi::CString::new(k).unwrap();
    let p = &mut v as *mut i32 as *mut libc::c_void;
    unsafe { libc::sysctlbyname(k.as_ptr(), p, &mut n, 0 as _, 0) };
    v
}

// one model fits on the gpu: open the machine lock, park at memory
// pressure (warn) that lasts 30 s (a load raises it for a moment), and
// leave at 3 s of critical pressure. the free level is no sign: the
// weights and a long context hold it near 5 at normal pressure
static FD: AtomicI32 = AtomicI32::new(-1);
pub fn guard(park: impl Fn() + Send + 'static) {
    let f = fs::File::create("/tmp/gall.lock").unwrap();
    FD.store(f.into_raw_fd(), Relaxed);
    thread::spawn(move || (0..).fold((0, 0), |(n, s), _| {
        let l = sys("kern.memorystatus_vm_pressure_level");
        let free = sys("kern.memorystatus_level");
        if s >= 3 {
            eprintln!("gall: memory is short ({l}, {free}% free), leaving");
            exit(1)
        } else if n >= 30 {
            park()
        }
        thread::sleep(Duration::from_secs(1));
        let f = |c, k| if c { k + 1 } else { 0 };
        (f(l >= 2, n), f(l >= 4, s))
    }));
}

// take the lock while a model is loaded, waiting for it; false gives it back
pub fn lock(on: bool) {
    let f = FD.load(Relaxed);
    let op = |o| f >= 0 && unsafe { libc::flock(f, o) } != 0;
    if !on {
        op(libc::LOCK_UN);
    } else if op(libc::LOCK_EX | libc::LOCK_NB) {
        eprintln!("gall: /tmp/gall.lock is held, waiting");
        op(libc::LOCK_EX);
    }
}

pub fn main(a: &[String]) {
    let (log, pid) = (cache().join("serve.log"), cache().join("serve.pid"));
    let up = || TcpStream::connect(("127.0.0.1", 9940)).is_ok();
    match a[0].as_str() {
        "model" => println!("{}", model()),
        "log" => panic!("{}", Command::new("tail").arg("-f").arg(log).exec()),
        // the server parks, then exits: wait for it, so an up can follow
        "down" => {
            // the pid of a server that died (a restart of the mac) may be
            // another program's by now: only a gall is told to stop
            let p = fs::read_to_string(&pid).unwrap_or_default();
            let (p, mut n) = (p.trim().parse().unwrap_or(0), [0u8; 32]);
            let l = unsafe { libc::proc_name(p, n.as_mut_ptr() as _, 32) };
            if p > 0 && &n[..l as usize] == b"gall" {
                unsafe { libc::kill(p, libc::SIGTERM) };
                while unsafe { libc::kill(p, 0) } == 0 {
                    thread::sleep(Duration::from_millis(100));
                }
            }
            fs::remove_file(pid).ok();
        }
        _ if up() => {}
        _ => {
            fs::rename(&log, log.with_extension("old")).ok();
            let (m, f) = (model(), fs::File::create(&log).unwrap());
            let ctx = a.get(1).map_or("102400", |s| s);
            let mut c = Command::new(env::current_exe().unwrap())
                .args(["serve", &m, "--ctx", ctx]).args(a.iter().skip(2))
                .stdin(Stdio::null()).stdout(f.try_clone().unwrap())
                .stderr(f).process_group(0).spawn().unwrap();
            fs::write(pid, c.id().to_string()).unwrap();
            while !up() {
                if c.try_wait().unwrap().is_some() {
                    eprint!("{}", fs::read_to_string(&log).unwrap());
                    exit(1)
                }
                thread::sleep(Duration::from_millis(100));
            }
            println!("gall: http://127.0.0.1:9940/v1, context {ctx}");
        }
    }
}
