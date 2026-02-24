mod ai;
use ai::*;
use std::{
    io::{self, Write},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};
fn main() {
    if std::env::args().any(|a| a == "--minutes") {
        let mins: u64 = std::env::args()
            .skip_while(|a| a != "--minutes")
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(60);
        let dur = Duration::from_secs(mins * 60);
        let t0 = Instant::now();
        let mut r = 42u64;
        let net = Arc::new(Sn::new(if std::path::Path::new("out/net.bin").exists() {
            load("out/net.bin")
        } else {
            nn(&mut r)
        }));
        let gc = Arc::new(AtomicUsize::new(0));
        let threads: usize = std::env::args()
            .skip_while(|a| a != "--threads")
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(THREADS);

        let log = Arc::new(Mutex::new({
            let exists = std::path::Path::new("out/log.csv").exists();
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("out/log.csv")
                .unwrap();
            if !exists {
                writeln!(f, "ploss,vloss").unwrap()
            }
            f
        }));
        let hs: Vec<_> = (0..threads)
            .map(|tid| {
                let (net, gc, log) = (Arc::clone(&net), Arc::clone(&gc), Arc::clone(&log));
                std::thread::Builder::new()
                    .stack_size(8 << 20)
                    .spawn(move || {
                        let (mut r, mut rp) =
                            (((tid as u64 + 1) * 6364136223846793005) | 1, Rp::new());
                        let (mut lp, mut lv, mut lc, mut ll) = (0f64, 0f64, 0usize, Instant::now());
                        loop {
                            if t0.elapsed() >= dur {
                                break;
                            }
                            let temp = if t0.elapsed() < dur / 2 { 1. } else { 0.1 };
                            let snap = net.snap();
                            for e in game(&snap, &mut r, temp, N_SIM) {
                                rp.push(e)
                            }
                            if rp.buf.len() >= BATCH {
                                for _ in 0..GRADS_PER_GAME {
                                    let snap = net.snap();
                                    let (s, pi, z) = *rp.sample(&mut r);
                                    let (g, pl, vl) = grads(&snap, &s, &pi, z);
                                    net.apply(&g);
                                    lp += pl;
                                    lv += vl;
                                    lc += 1
                                }
                            }
                            gc.fetch_add(1, Ordering::Relaxed);
                            if tid == 0 && ll.elapsed().as_secs() >= 10 && lc > 0 {
                                writeln!(
                                    log.lock().unwrap(),
                                    "{:.4},{:.4}",
                                    lp / lc as f64,
                                    lv / lc as f64
                                )
                                .unwrap();
                                lp = 0.;
                                lv = 0.;
                                lc = 0;
                                ll = Instant::now()
                            }
                        }
                    })
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let ck = {
            let (net, t0) = (Arc::clone(&net), t0);
            std::thread::Builder::new()
                .stack_size(8 << 20)
                .spawn(move || {
                    let (iv, mut nx) = (Duration::from_secs(30 * 60), Duration::from_secs(30 * 60));
                    loop {
                        std::thread::sleep(Duration::from_secs(10));
                        if t0.elapsed() >= dur {
                            break;
                        }
                        if t0.elapsed() >= nx {
                            save(&net.snap(), "out/net.bin");
                            println!("\ncheckpoint {:.0}s", t0.elapsed().as_secs_f64());
                            nx += iv
                        }
                    }
                })
                .unwrap()
        };
        let bar = {
            let gc = Arc::clone(&gc);
            std::thread::spawn(move || loop {
                let e = t0.elapsed();
                let pct = (e.as_secs_f64() / dur.as_secs_f64()).min(1.);
                let f = (pct * 30.) as usize;
                let s = e.as_secs();
                let tot = dur.as_secs();
                print!(
                    "\r  [{}{}>{}] {:3.0}%  {:02}:{:02}/{:02}:{:02}  games {}  ",
                    "=".repeat(f.saturating_sub(1)),
                    if f > 0 && pct < 1. { ">" } else { "=" },
                    " ".repeat(30 - f),
                    pct * 100.,
                    s / 60,
                    s % 60,
                    tot / 60,
                    tot % 60,
                    gc.load(Ordering::Relaxed)
                );
                io::stdout().flush().unwrap();
                if e >= dur {
                    break;
                }
                std::thread::sleep(Duration::from_millis(500))
            })
        };
        for h in hs {
            h.join().unwrap()
        }
        ck.join().unwrap();
        bar.join().unwrap();
        save(&net.snap(), "out/net.bin");
        println!("\ndone. saved net.bin")
    } else {
        let sims: usize = std::env::args()
            .skip_while(|a| a != "--sims")
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(1 << 12);
        let mut line = String::new();
        io::stdin().read_line(&mut line).unwrap();
        let mut it = line.split_whitespace();
        let mut b: Board = [[0; 7]; 6];
        for r in 0..6 {
            for c in 0..7 {
                b[r][c] = it.next().unwrap().parse().unwrap()
            }
        }
        let pl: i8 = it.next().unwrap().parse().unwrap();
        let net = load("out/net.bin");
        let v = vcols(&b);
        let mut t = T::new(b, pl);
        for _ in 0..sims {
            t.sim(&net)
        }
        let vc = t.vc(&v);
        println!(
            "{}",
            v.iter().max_by(|&&a, &&b| vc[a].total_cmp(&vc[b])).unwrap()
        )
    }
}
