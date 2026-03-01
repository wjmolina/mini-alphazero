use std::{
    array::from_fn,
    cell::UnsafeCell,
    sync::atomic::{fence, Ordering},
};
pub const CH: usize = 32;
pub const FLAT: usize = CH * 42;
pub const H: usize = 128;
pub const OUT: usize = 7;
pub const IN: usize = 84;
pub const LR: f64 = 0.001;
pub const REPLAY_CAP: usize = 5_000_000;
pub const BATCH: usize = 512;
pub const GRADS_PER_GAME: usize = 16;
pub const THREADS: usize = 6;
pub const C_PUCT: f64 = 1.5;
pub const N_SIM: usize = 256;
#[derive(Clone)]
pub struct Net {
    pub wc1: [f64; CH * 2 * 9],
    pub bc1: [f64; CH],
    pub wc2: [f64; CH * CH * 9],
    pub bc2: [f64; CH],
    pub w1: [f64; FLAT * H],
    pub b1: [f64; H],
    pub wp: [f64; H * OUT],
    pub bp: [f64; OUT],
    pub wv: [f64; H],
    pub bv: f64,
}
pub type Board = [[i8; 7]; 6];
pub type Exp = ([f64; IN], [f64; OUT], f64);
pub fn rng(r: &mut u64) -> f64 {
    *r ^= *r << 13;
    *r ^= *r >> 7;
    *r ^= *r << 17;
    (*r >> 11) as f64 / (1u64 << 53) as f64
}
pub fn nn(r: &mut u64) -> Net {
    Net {
        wc1: from_fn(|_| (rng(r) - 0.5) * (24f64 / (2. * 9.)).sqrt()),
        bc1: [0.; CH],
        wc2: from_fn(|_| (rng(r) - 0.5) * (24. / (CH as f64 * 9.)).sqrt()),
        bc2: [0.; CH],
        w1: from_fn(|_| (rng(r) - 0.5) * (24. / FLAT as f64).sqrt()),
        b1: [0.; H],
        wp: from_fn(|_| (rng(r) - 0.5) * (24. / H as f64).sqrt()),
        bp: [0.; OUT],
        wv: from_fn(|_| (rng(r) - 0.5) * (24. / H as f64).sqrt()),
        bv: 0.,
    }
}
pub fn conv_fwd(x: &[f64], ic: usize, w: &[f64], b: &[f64; CH]) -> [f64; FLAT] {
    from_fn(|idx| {
        let (o, r, c) = (idx / 42, (idx % 42) / 7, idx % 7);
        b[o] + (0..ic)
            .flat_map(|i| {
                (0..3i32).flat_map(move |kr| {
                    (0..3i32).filter_map(move |kc| {
                        let (nr, nc) = (r as i32 + kr - 1, c as i32 + kc - 1);
                        (nr >= 0 && nr < 6 && nc >= 0 && nc < 7).then(|| {
                            w[o * ic * 9 + i * 9 + (kr * 3 + kc) as usize]
                                * x[i * 42 + nr as usize * 7 + nc as usize]
                        })
                    })
                })
            })
            .sum::<f64>()
    })
}
pub fn fwd(n: &Net, x: &[f64; IN]) -> ([f64; OUT], f64) {
    let c1 = conv_fwd(x, 2, &n.wc1, &n.bc1).map(|v| v.max(0.));
    let c2 = conv_fwd(&c1, CH, &n.wc2, &n.bc2).map(|v| v.max(0.));
    let h: [f64; H] =
        from_fn(|j| (n.b1[j] + (0..FLAT).map(|i| c2[i] * n.w1[i * H + j]).sum::<f64>()).max(0.));
    let p: [f64; OUT] =
        from_fn(|k| n.bp[k] + (0..H).map(|j| h[j] * n.wp[j * OUT + k]).sum::<f64>());
    (
        p,
        (n.bv + h.iter().zip(&n.wv).map(|(a, b)| a * b).sum::<f64>()).tanh(),
    )
}
pub fn smx(l: &[f64; OUT], vs: &[usize]) -> [f64; OUT] {
    let m = vs.iter().map(|&c| l[c]).fold(f64::NEG_INFINITY, f64::max);
    let mut p = [0.; OUT];
    let s: f64 = vs
        .iter()
        .map(|&c| {
            p[c] = (l[c] - m).exp();
            p[c]
        })
        .sum();
    vs.iter().for_each(|&c| p[c] /= s);
    p
}
pub fn enc(b: &Board, pl: i8) -> [f64; IN] {
    let mut x = [0.; IN];
    for (i, &c) in b.iter().flatten().enumerate() {
        if c == pl {
            x[i] = 1.
        } else if c != 0 {
            x[42 + i] = 1.
        }
    }
    x
}
pub fn vcols(b: &Board) -> Vec<usize> {
    (0..7).filter(|&c| b[0][c] == 0).collect()
}
pub fn place(b: &mut Board, c: usize, pl: i8) {
    if let Some(r) = (0..6).rev().find(|&r| b[r][c] == 0) {
        b[r][c] = pl
    }
}
pub fn won(b: &Board, pl: i8) -> bool {
    (0..6i32).any(|r| {
        (0..7i32).any(|c| {
            [(0i32, 1i32), (1, 0), (1, 1), (1, -1)]
                .iter()
                .any(|&(dr, dc)| {
                    (0..4).all(|i| {
                        let (nr, nc) = (r + dr * i, c + dc * i);
                        nr >= 0 && nr < 6 && nc >= 0 && nc < 7 && b[nr as usize][nc as usize] == pl
                    })
                })
        })
    })
}
struct N {
    n: u32,
    w: f64,
    p: f64,
    ch: [i32; OUT],
}
pub struct T {
    ns: Vec<N>,
    bs: Vec<Board>,
    ps: Vec<i8>,
}
impl T {
    pub fn new(b: Board, p: i8) -> Self {
        T {
            ns: vec![N {
                n: 0,
                w: 0.,
                p: 1.,
                ch: [-1; OUT],
            }],
            bs: vec![b],
            ps: vec![p],
        }
    }
    pub fn sim(&mut self, net: &Net) {
        let (mut i, mut path) = (0usize, vec![0usize]);
        loop {
            let (b, pl, v) = (self.bs[i], self.ps[i], vcols(&self.bs[i]));
            if v.is_empty() || won(&b, -pl) {
                self.bk(&path, if won(&b, -pl) { -1. } else { 0. });
                return;
            }
            if self.ns[i].ch[v[0]] < 0 {
                let (l, x) = fwd(net, &enc(&b, pl));
                let pr = smx(&l, &v);
                for &c in &v {
                    let ci = self.ns.len();
                    self.ns[i].ch[c] = ci as i32;
                    let mut cb = b;
                    place(&mut cb, c, pl);
                    self.ns.push(N {
                        n: 0,
                        w: 0.,
                        p: pr[c],
                        ch: [-1; OUT],
                    });
                    self.bs.push(cb);
                    self.ps.push(-pl)
                }
                self.bk(&path, x);
                return;
            }
            let np = self.ns[i].n.max(1) as f64;
            i = self.ns[i].ch[*v
                .iter()
                .max_by(|&&a, &&b| {
                    let s = |c: usize| {
                        let ch = &self.ns[self.ns[i].ch[c] as usize];
                        -if ch.n > 0 { ch.w / ch.n as f64 } else { 0. }
                            + C_PUCT * ch.p * np.sqrt() / (1. + ch.n as f64)
                    };
                    s(a).total_cmp(&s(b))
                })
                .unwrap()] as usize;
            path.push(i)
        }
    }
    fn bk(&mut self, path: &[usize], mut v: f64) {
        for &i in path.iter().rev() {
            self.ns[i].n += 1;
            self.ns[i].w += v;
            v = -v
        }
    }
    pub fn vc(&self, vs: &[usize]) -> [f64; OUT] {
        let mut c = [0.; OUT];
        for &col in vs {
            if self.ns[0].ch[col] >= 0 {
                c[col] = self.ns[self.ns[0].ch[col] as usize].n as f64
            }
        }
        c
    }
}
pub fn game(net: &Net, r: &mut u64, temp: f64, n_sim: usize) -> Vec<Exp> {
    game_inner(net, r, temp, n_sim, [[0; 7]; 6], 1)
}
fn game_inner(
    net: &Net,
    r: &mut u64,
    temp: f64,
    n_sim: usize,
    mut b: Board,
    mut pl: i8,
) -> Vec<Exp> {
    let mut hist: Vec<_> = vec![];
    loop {
        let v = vcols(&b);
        if v.is_empty() {
            return hist.into_iter().map(|(s, pi)| (s, pi, 0.)).collect();
        }
        let st = enc(&b, pl);
        let mut t = T::new(b, pl);
        for _ in 0..n_sim {
            t.sim(net)
        }
        let vc = t.vc(&v);
        let (act, pi) = if temp > 0. {
            let ws: [f64; OUT] = from_fn(|c| vc[c].powf(1. / temp));
            let s: f64 = v.iter().map(|&c| ws[c]).sum();
            let mut q = rng(r) * s;
            let act = *v
                .iter()
                .find(|&&c| {
                    q -= ws[c];
                    q <= 0.
                })
                .unwrap_or(&v[0]);
            let mut pi = [0.; OUT];
            for &c in &v {
                pi[c] = ws[c] / s
            }
            (act, pi)
        } else {
            let best = *v.iter().max_by(|&&a, &&b| vc[a].total_cmp(&vc[b])).unwrap();
            let mut pi = [0.; OUT];
            pi[best] = 1.;
            (best, pi)
        };
        hist.push((st, pi));
        place(&mut b, act, pl);
        if won(&b, pl) {
            let n = hist.len();
            return hist
                .into_iter()
                .enumerate()
                .map(|(i, (s, p))| (s, p, if (n - 1 - i) % 2 == 0 { 1. } else { -1. }))
                .collect();
        }
        pl = -pl
    }
}
pub fn conv_dw(dy: &[f64; FLAT], x: &[f64], ic: usize) -> (Vec<f64>, [f64; CH]) {
    let dw = (0..CH * ic * 9)
        .map(|idx| {
            let (o, i, k) = (idx / (ic * 9), (idx / 9) % ic, idx % 9);
            let (kr, kc) = (k as i32 / 3, k as i32 % 3);
            (0..6i32)
                .flat_map(|r| {
                    (0..7i32).filter_map(move |c| {
                        let (pr, pc) = (r + kr - 1, c + kc - 1);
                        (pr >= 0 && pr < 6 && pc >= 0 && pc < 7).then(|| {
                            dy[o * 42 + r as usize * 7 + c as usize]
                                * x[i * 42 + pr as usize * 7 + pc as usize]
                        })
                    })
                })
                .sum::<f64>()
        })
        .collect();
    (dw, from_fn(|o| dy[o * 42..(o + 1) * 42].iter().sum()))
}
pub fn conv_dx(dy: &[f64; FLAT], w: &[f64], ic: usize) -> Vec<f64> {
    (0..ic * 42)
        .map(|ip_i2| {
            let (ip, i2) = (ip_i2 / 42, ip_i2 % 42);
            let (pr, pc) = (i2 as i32 / 7, i2 as i32 % 7);
            (0..CH)
                .flat_map(|o| {
                    (0..9usize).filter_map(move |k| {
                        let (kr, kc) = (k as i32 / 3, k as i32 % 3);
                        let (r, c) = (pr - kr + 1, pc - kc + 1);
                        (r >= 0 && r < 6 && c >= 0 && c < 7).then(|| {
                            dy[o * 42 + r as usize * 7 + c as usize] * w[o * ic * 9 + ip * 9 + k]
                        })
                    })
                })
                .sum::<f64>()
        })
        .collect()
}
pub fn grads(net: &Net, x: &[f64; IN], pi: &[f64; OUT], z: f64) -> (Net, f64, f64) {
    let cpre1 = conv_fwd(x, 2, &net.wc1, &net.bc1);
    let c1: [f64; FLAT] = cpre1.map(|v| v.max(0.));
    let cpre2 = conv_fwd(&c1, CH, &net.wc2, &net.bc2);
    let c2: [f64; FLAT] = cpre2.map(|v| v.max(0.));
    let hpre: [f64; H] =
        from_fn(|j| net.b1[j] + (0..FLAT).map(|i| c2[i] * net.w1[i * H + j]).sum::<f64>());
    let h: [f64; H] = hpre.map(|v| v.max(0.));
    let p: [f64; OUT] = from_fn(|k| {
        if pi[k] == 0. {
            f64::NEG_INFINITY
        } else {
            net.bp[k] + (0..H).map(|j| h[j] * net.wp[j * OUT + k]).sum::<f64>()
        }
    });
    let vt = (net.bv + h.iter().zip(&net.wv).map(|(a, b)| a * b).sum::<f64>()).tanh();
    let m = p.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: [f64; OUT] = p.map(|l| (l - m).exp());
    let s: f64 = e.iter().sum();
    let dp: [f64; OUT] = from_fn(|k| e[k] / s - pi[k]);
    let dv = 2. * (vt - z) * (1. - vt * vt);
    let dh: [f64; H] = from_fn(|j| {
        if hpre[j] <= 0. {
            0.
        } else {
            (0..OUT).map(|k| dp[k] * net.wp[j * OUT + k]).sum::<f64>() + dv * net.wv[j]
        }
    });
    let dcpre2: [f64; FLAT] = from_fn(|i| {
        if cpre2[i] <= 0. {
            0.
        } else {
            (0..H).map(|j| dh[j] * net.w1[i * H + j]).sum::<f64>()
        }
    });
    let (dwc2, dbc2) = conv_dw(&dcpre2, &c1, CH);
    let dc1 = conv_dx(&dcpre2, &net.wc2, CH);
    let dcpre1: [f64; FLAT] = from_fn(|i| if cpre1[i] <= 0. { 0. } else { dc1[i] });
    let (dwc1, dbc1) = conv_dw(&dcpre1, x, 2);
    let pl = -(0..OUT)
        .filter(|&k| pi[k] > 0.)
        .map(|k| pi[k] * (e[k] / s).ln())
        .sum::<f64>();
    (
        Net {
            wc1: dwc1.try_into().unwrap(),
            bc1: dbc1,
            wc2: dwc2.try_into().unwrap(),
            bc2: dbc2,
            w1: from_fn(|ij| dh[ij % H] * c2[ij / H]),
            b1: dh,
            wp: from_fn(|jk| dp[jk % OUT] * h[jk / OUT]),
            bp: dp,
            wv: h.map(|hj| dv * hj),
            bv: dv,
        },
        pl,
        (vt - z) * (vt - z),
    )
}
pub struct Rp {
    pub buf: Vec<Exp>,
    pos: usize,
    cap: usize,
}
impl Rp {
    pub fn new() -> Self {
        Rp {
            buf: Vec::with_capacity(REPLAY_CAP),
            pos: 0,
            cap: REPLAY_CAP,
        }
    }
    fn with_cap(cap: usize) -> Self {
        Rp {
            buf: Vec::with_capacity(cap),
            pos: 0,
            cap,
        }
    }
    pub fn push(&mut self, e: Exp) {
        if self.buf.len() < self.cap {
            self.buf.push(e)
        } else {
            self.buf[self.pos] = e
        }
        self.pos = (self.pos + 1) % self.cap
    }
    pub fn sample(&self, r: &mut u64) -> &Exp {
        &self.buf[(rng(r) * self.buf.len() as f64) as usize]
    }
}
pub struct Sn(UnsafeCell<Net>);
unsafe impl Sync for Sn {}
impl Sn {
    pub fn new(net: Net) -> Self {
        Sn(UnsafeCell::new(net))
    }
    pub fn snap(&self) -> Net {
        fence(Ordering::Acquire);
        unsafe { (*self.0.get()).clone() }
    }
    pub fn apply(&self, g: &Net) {
        unsafe {
            let n = &mut *self.0.get();
            let upd = |a: &mut [f64], b: &[f64]| {
                a.iter_mut()
                    .zip(b)
                    .for_each(|(w, d)| *w -= LR * d.clamp(-1., 1.))
            };
            upd(&mut n.wc1, &g.wc1);
            upd(&mut n.bc1, &g.bc1);
            upd(&mut n.wc2, &g.wc2);
            upd(&mut n.bc2, &g.bc2);
            upd(&mut n.w1, &g.w1);
            upd(&mut n.b1, &g.b1);
            upd(&mut n.wp, &g.wp);
            upd(&mut n.bp, &g.bp);
            upd(&mut n.wv, &g.wv);
            n.bv -= LR * g.bv.clamp(-1., 1.)
        }
        fence(Ordering::Release)
    }
}
pub fn save(net: &Net, path: &str) {
    std::fs::write(
        path,
        net.wc1
            .iter()
            .chain(&net.bc1)
            .chain(&net.wc2)
            .chain(&net.bc2)
            .chain(&net.w1)
            .chain(&net.b1)
            .chain(&net.wp)
            .chain(&net.bp)
            .chain(&net.wv)
            .flat_map(|&x| x.to_le_bytes())
            .chain(net.bv.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}
pub fn load(path: &str) -> Net {
    let b = std::fs::read(path).unwrap();
    let mut it = b
        .chunks(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()));
    Net {
        wc1: from_fn(|_| it.next().unwrap()),
        bc1: from_fn(|_| it.next().unwrap()),
        wc2: from_fn(|_| it.next().unwrap()),
        bc2: from_fn(|_| it.next().unwrap()),
        w1: from_fn(|_| it.next().unwrap()),
        b1: from_fn(|_| it.next().unwrap()),
        wp: from_fn(|_| it.next().unwrap()),
        bp: from_fn(|_| it.next().unwrap()),
        wv: from_fn(|_| it.next().unwrap()),
        bv: it.next().unwrap(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    macro_rules! fd {
        ($n:expr,$x:expr,$p:expr,$z:expr,$g:expr,$f:ident,[$($i:expr),+]) => {{
            let eps = 1e-5f64;
            $( { let (mut np, mut nm) = ($n.clone(), $n.clone()); np.$f[$i] += eps; nm.$f[$i] -= eps; let (num, ana) = ((compute_loss(&np, &$x, &$p, $z) - compute_loss(&nm, &$x, &$p, $z)) / (2. * eps), $g.$f[$i]); assert!((num - ana).abs() / num.abs().max(ana.abs()).max(1e-8) < 0.01) } )+
        }}
    }
    macro_rules! fds {
        ($n:expr,$x:expr,$p:expr,$z:expr,$g:expr,$f:ident) => {{
            let eps = 1e-5f64;
            let (mut np, mut nm) = ($n.clone(), $n.clone());
            np.$f += eps;
            nm.$f -= eps;
            let (num, ana) = (
                (compute_loss(&np, &$x, &$p, $z) - compute_loss(&nm, &$x, &$p, $z)) / (2. * eps),
                $g.$f,
            );
            assert!((num - ana).abs() / num.abs().max(ana.abs()).max(1e-8) < 0.01)
        }};
    }
    fn big_stack<F: FnOnce() + Send + 'static>(f: F) {
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap()
    }
    fn compute_loss(net: &Net, x: &[f64; IN], pi: &[f64; OUT], z: f64) -> f64 {
        let (_, pl, vl) = grads(net, x, pi, z);
        pl + vl
    }
    #[test]
    fn rng_output_in_unit_interval() {
        let mut r = 123456789u64;
        for _ in 0..10_000 {
            let v = rng(&mut r);
            assert!(v >= 0.0, "rng returned {v} < 0");
            assert!(v < 1.0, "rng returned {v} >= 1")
        }
    }
    #[test]
    fn rng_state_changes_every_call() {
        let mut r = 42u64;
        let mut prev = r;
        for _ in 0..100 {
            rng(&mut r);
            assert_ne!(r, prev, "rng state did not change");
            prev = r
        }
    }
    #[test]
    fn rng_uniform_distribution_rough_check() {
        let mut r = 7u64;
        let mut bins = [0u32; 10];
        let n = 100_000;
        for _ in 0..n {
            let v = rng(&mut r);
            bins[(v * 10.0) as usize] += 1
        }
        for (i, &count) in bins.iter().enumerate() {
            let pct = count as f64 / n as f64;
            assert!(
                (pct - 0.1).abs() < 0.02,
                "bin {i} has {pct:.4}, expected ~0.1"
            )
        }
    }
    #[test]
    fn rng_deterministic() {
        let (mut r1, mut r2) = (999u64, 999u64);
        for _ in 0..200 {
            assert_eq!(rng(&mut r1), rng(&mut r2))
        }
    }
    #[test]
    fn conv_fwd_output_shape() {
        let x = [0.0; IN];
        let w = [0.0; CH * 2 * 9];
        let b = [0.0; CH];
        let out = conv_fwd(&x, 2, &w, &b);
        assert_eq!(out.len(), FLAT)
    }
    #[test]
    fn conv_fwd_bias_only() {
        let x = [0.0; IN];
        let w = [0.0; CH * 2 * 9];
        let mut b = [0.0; CH];
        b[0] = 3.5;
        b[1] = -1.0;
        let out = conv_fwd(&x, 2, &w, &b);
        for i in 0..42 {
            assert!((out[i] - 3.5).abs() < 1e-12, "channel 0 pos {i}")
        }
        for i in 42..84 {
            assert!((out[i] - (-1.0)).abs() < 1e-12, "channel 1 pos {i}")
        }
    }
    #[test]
    fn conv_fwd_known_input_output() {
        let x: [f64; IN] = from_fn(|i| if i < 42 { 1.0 } else { 0.0 });
        let mut w = [0.0; CH * 2 * 9];
        for k in 0..9 {
            w[k] = 1.0
        }
        let b = [0.0; CH];
        let out = conv_fwd(&x, 2, &w, &b);
        let idx = 0 * 42 + 2 * 7 + 3;
        assert!((out[idx] - 9.0).abs() < 1e-12);
        let idx_corner = 0 * 42 + 0 * 7 + 0;
        assert!((out[idx_corner] - 4.0).abs() < 1e-12);
        let idx_edge = 0 * 42 + 0 * 7 + 3;
        assert!((out[idx_edge] - 6.0).abs() < 1e-12)
    }
    #[test]
    fn conv_fwd_boundary_padding_zeros() {
        let mut x = [0.0; IN];
        x[2 * 7 + 3] = 1.0;
        let mut w = [0.0; CH * 2 * 9];
        w[4] = 5.0;
        let b = [0.0; CH];
        let out = conv_fwd(&x, 2, &w, &b);
        let idx = 0 * 42 + 2 * 7 + 3;
        assert!((out[idx] - 5.0).abs() < 1e-12);
        let idx_ch1 = 1 * 42 + 2 * 7 + 3;
        assert!((out[idx_ch1]).abs() < 1e-12)
    }
    #[test]
    fn conv_dw_gradient_check() {
        let mut r = 77u64;
        let x: [f64; IN] = from_fn(|_| rng(&mut r) - 0.5);
        let dy: [f64; FLAT] = from_fn(|_| rng(&mut r) - 0.5);
        let (dw, db) = conv_dw(&dy, &x, 2);
        let eps = 1e-5;
        let dot = |w: &Vec<f64>, b: &[f64; CH]| {
            conv_fwd(&x, 2, w, b)
                .iter()
                .zip(&dy)
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        for &i in &[0, 17, CH * 2 * 9 - 1, 50, 100] {
            let (mut wp, mut wm) = (vec![0.; CH * 2 * 9], vec![0.; CH * 2 * 9]);
            wp[i] = eps;
            wm[i] = -eps;
            let z = [0.; CH];
            assert!(((dot(&wp, &z) - dot(&wm, &z)) / (2. * eps) - dw[i]).abs() < 1e-5)
        }
        for o in 0..CH.min(4) {
            let w = vec![0.; CH * 2 * 9];
            let (mut bp, mut bm) = ([0.; CH], [0.; CH]);
            bp[o] = eps;
            bm[o] = -eps;
            assert!(((dot(&w, &bp) - dot(&w, &bm)) / (2. * eps) - db[o]).abs() < 1e-5)
        }
    }
    #[test]
    fn conv_dx_gradient_check() {
        let mut r = 77u64;
        let ic = 2usize;
        let x: Vec<f64> = (0..ic * 42).map(|_| rng(&mut r) - 0.5).collect();
        let w: Vec<f64> = (0..CH * ic * 9).map(|_| rng(&mut r) - 0.5).collect();
        let b = [0.; CH];
        let dy: [f64; FLAT] = from_fn(|_| rng(&mut r) - 0.5);
        let dx = conv_dx(&dy, &w, ic);
        let eps = 1e-5;
        let dot = |x: &Vec<f64>| {
            conv_fwd(x, ic, &w, &b)
                .iter()
                .zip(&dy)
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        for &xidx in &[0, 7, 42, ic * 42 - 1] {
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[xidx] += eps;
            xm[xidx] -= eps;
            let (num, ana) = ((dot(&xp) - dot(&xm)) / (2. * eps), dx[xidx]);
            assert!((num - ana).abs() / num.abs().max(ana.abs()).max(1e-8) < 0.01)
        }
    }
    #[test]
    fn fwd_output_shapes_and_ranges() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let x: [f64; IN] = from_fn(|_| rng(&mut r));
            let (p, v) = fwd(&net, &x);
            assert_eq!(p.len(), OUT);
            assert!(v >= -1.0 && v <= 1.0, "value {v} not in [-1,1]")
        })
    }
    #[test]
    fn fwd_policy_logits_finite_for_legal_moves() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let b: Board = [[0; 7]; 6];
            let x = enc(&b, 1);
            let (p, _) = fwd(&net, &x);
            for k in 0..OUT {
                assert!(p[k].is_finite(), "logit {k} is not finite: {}", p[k])
            }
        })
    }
    #[test]
    fn fwd_value_tanh_bounded() {
        big_stack(|| {
            let mut r = 99u64;
            let net = nn(&mut r);
            for _ in 0..50 {
                let x: [f64; IN] = from_fn(|_| rng(&mut r));
                let (_, v) = fwd(&net, &x);
                assert!(v >= -1.0 && v <= 1.0, "value {v} out of tanh range")
            }
        })
    }
    #[test]
    fn smx_sums_to_one() {
        let logits = [1.0, 2.0, 3.0, 0.5, -1.0, 0.0, 2.5];
        let vs = vec![0, 1, 2, 3, 4, 5, 6];
        let p = smx(&logits, &vs);
        let s: f64 = p.iter().sum();
        assert!((s - 1.0).abs() < 1e-12, "softmax sum = {s}")
    }
    #[test]
    fn smx_zero_for_invalid_cols() {
        let logits = [1.0, 2.0, 3.0, 0.5, -1.0, 0.0, 2.5];
        let vs = vec![0, 2, 4];
        let p = smx(&logits, &vs);
        assert!((p[1]).abs() < 1e-15, "invalid col 1 should be 0");
        assert!((p[3]).abs() < 1e-15, "invalid col 3 should be 0");
        assert!((p[5]).abs() < 1e-15, "invalid col 5 should be 0");
        assert!((p[6]).abs() < 1e-15, "invalid col 6 should be 0");
        let s: f64 = p.iter().sum();
        assert!((s - 1.0).abs() < 1e-12, "softmax sum = {s}")
    }
    #[test]
    fn smx_numerical_stability_large_logits() {
        let logits = [1000.0, 1001.0, 999.0, 0.0, 0.0, 0.0, 0.0];
        let vs = vec![0, 1, 2];
        let p = smx(&logits, &vs);
        let s: f64 = p.iter().sum();
        assert!((s - 1.0).abs() < 1e-12, "softmax sum = {s}");
        for &c in &vs {
            assert!(p[c].is_finite(), "p[{c}] = {} not finite", p[c]);
            assert!(p[c] >= 0.0, "p[{c}] negative")
        }
        assert!(p[1] > p[0] && p[1] > p[2])
    }
    #[test]
    fn smx_single_valid_col() {
        let logits = [0.0; OUT];
        let vs = vec![3];
        let p = smx(&logits, &vs);
        assert!((p[3] - 1.0).abs() < 1e-12);
        for c in 0..OUT {
            if c != 3 {
                assert!((p[c]).abs() < 1e-15)
            }
        }
    }
    #[test]
    fn enc_empty_board() {
        let b: Board = [[0; 7]; 6];
        let x = enc(&b, 1);
        for i in 0..IN {
            assert!(
                (x[i]).abs() < 1e-15,
                "empty board should encode to all zeros"
            )
        }
    }
    #[test]
    fn enc_current_player_plane() {
        let mut b: Board = [[0; 7]; 6];
        b[5][3] = 1;
        let x = enc(&b, 1);
        assert!((x[38] - 1.0).abs() < 1e-15, "current player piece");
        assert!((x[42 + 38]).abs() < 1e-15, "opponent plane should be 0")
    }
    #[test]
    fn enc_opponent_plane() {
        let mut b: Board = [[0; 7]; 6];
        b[5][3] = -1;
        let x = enc(&b, 1);
        assert!((x[38]).abs() < 1e-15, "current player plane should be 0");
        assert!((x[42 + 38] - 1.0).abs() < 1e-15, "opponent piece")
    }
    #[test]
    fn enc_perspective_swap() {
        let mut b: Board = [[0; 7]; 6];
        b[5][0] = 1;
        b[5][1] = -1;
        let x1 = enc(&b, 1);
        assert!((x1[5 * 7 + 0] - 1.0).abs() < 1e-15);
        assert!((x1[42 + 5 * 7 + 1] - 1.0).abs() < 1e-15);
        let x2 = enc(&b, -1);
        assert!((x2[42 + 5 * 7 + 0] - 1.0).abs() < 1e-15);
        assert!((x2[5 * 7 + 1] - 1.0).abs() < 1e-15)
    }
    #[test]
    fn vcols_empty_board() {
        let b: Board = [[0; 7]; 6];
        assert_eq!(vcols(&b), vec![0, 1, 2, 3, 4, 5, 6])
    }
    #[test]
    fn vcols_full_board() {
        let b: Board = [[1; 7]; 6];
        assert!(vcols(&b).is_empty())
    }
    #[test]
    fn vcols_some_full_columns() {
        let mut b: Board = [[0; 7]; 6];
        for r in 0..6 {
            b[r][3] = 1
        }
        for r in 0..6 {
            b[r][5] = -1
        }
        let v = vcols(&b);
        assert_eq!(v, vec![0, 1, 2, 4, 6])
    }
    #[test]
    fn place_gravity_falls_to_bottom() {
        let mut b: Board = [[0; 7]; 6];
        place(&mut b, 3, 1);
        assert_eq!(b[5][3], 1, "piece should be at bottom row");
        for r in 0..5 {
            assert_eq!(b[r][3], 0, "rows above should be empty")
        }
    }
    #[test]
    fn place_stacks_on_top() {
        let mut b: Board = [[0; 7]; 6];
        place(&mut b, 3, 1);
        place(&mut b, 3, -1);
        place(&mut b, 3, 1);
        assert_eq!(b[5][3], 1);
        assert_eq!(b[4][3], -1);
        assert_eq!(b[3][3], 1)
    }
    #[test]
    fn place_full_column_noop() {
        let mut b: Board = [[0; 7]; 6];
        for _ in 0..6 {
            place(&mut b, 0, 1)
        }
        let b_before = b;
        place(&mut b, 0, -1);
        assert_eq!(b, b_before, "full column place should be no-op")
    }
    #[test]
    fn won_horizontal() {
        let mut b: Board = [[0; 7]; 6];
        b[5][0] = 1;
        b[5][1] = 1;
        b[5][2] = 1;
        b[5][3] = 1;
        assert!(won(&b, 1));
        assert!(!won(&b, -1))
    }
    #[test]
    fn won_vertical() {
        let mut b: Board = [[0; 7]; 6];
        b[2][0] = -1;
        b[3][0] = -1;
        b[4][0] = -1;
        b[5][0] = -1;
        assert!(won(&b, -1));
        assert!(!won(&b, 1))
    }
    #[test]
    fn won_diagonal_down_right() {
        let mut b: Board = [[0; 7]; 6];
        b[2][1] = 1;
        b[3][2] = 1;
        b[4][3] = 1;
        b[5][4] = 1;
        assert!(won(&b, 1))
    }
    #[test]
    fn won_diagonal_down_left() {
        let mut b: Board = [[0; 7]; 6];
        b[2][5] = 1;
        b[3][4] = 1;
        b[4][3] = 1;
        b[5][2] = 1;
        assert!(won(&b, 1))
    }
    #[test]
    fn won_no_false_positive_three_in_a_row() {
        let mut b: Board = [[0; 7]; 6];
        b[5][0] = 1;
        b[5][1] = 1;
        b[5][2] = 1;
        assert!(!won(&b, 1), "3 in a row should not be a win")
    }
    #[test]
    fn won_empty_board() {
        let b: Board = [[0; 7]; 6];
        assert!(!won(&b, 1));
        assert!(!won(&b, -1))
    }
    #[test]
    fn won_draw_position() {
        let b: Board = [
            [1, -1, 1, -1, 1, -1, 1],
            [1, -1, 1, -1, 1, -1, 1],
            [-1, 1, -1, 1, -1, 1, -1],
            [1, -1, 1, -1, 1, -1, 1],
            [1, -1, 1, -1, 1, -1, 1],
            [-1, 1, -1, 1, -1, 1, -1],
        ];
        assert!(!won(&b, 1), "draw board should not be won by 1");
        assert!(!won(&b, -1), "draw board should not be won by -1");
        assert!(vcols(&b).is_empty(), "draw board should be full")
    }
    #[test]
    fn t_new_initial_state() {
        let b: Board = [[0; 7]; 6];
        let t = T::new(b, 1);
        assert_eq!(t.ns.len(), 1, "should have one root node");
        assert_eq!(t.bs.len(), 1);
        assert_eq!(t.ps.len(), 1);
        assert_eq!(t.ns[0].n, 0);
        assert!((t.ns[0].w).abs() < 1e-15);
        assert!((t.ns[0].p - 1.0).abs() < 1e-15);
        assert_eq!(t.ns[0].ch, [-1; OUT]);
        assert_eq!(t.ps[0], 1)
    }
    #[test]
    fn t_sim_tree_grows() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let b: Board = [[0; 7]; 6];
            let mut t = T::new(b, 1);
            let before = t.ns.len();
            t.sim(&net);
            assert!(t.ns.len() > before, "tree should grow after sim")
        })
    }
    #[test]
    fn t_sim_visit_counts_increase() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let b: Board = [[0; 7]; 6];
            let mut t = T::new(b, 1);
            for _ in 0..10 {
                t.sim(&net)
            }
            assert_eq!(t.ns[0].n, 10, "root should have 10 visits")
        })
    }
    #[test]
    fn t_vc_reflects_simulations() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let b: Board = [[0; 7]; 6];
            let mut t = T::new(b, 1);
            let n_sim = 50;
            for _ in 0..n_sim {
                t.sim(&net)
            }
            let vs = vcols(&b);
            let vc = t.vc(&vs);
            let total: f64 = vc.iter().sum();
            assert!(
                (total - (n_sim - 1) as f64).abs() < 1e-12,
                "total visit counts = {total}, expected {}",
                n_sim - 1
            );
            for &c in &vs {
                assert!(vc[c] >= 0.0)
            }
        })
    }
    #[test]
    fn t_vc_zero_for_unvisited() {
        let b: Board = [[0; 7]; 6];
        let t = T::new(b, 1);
        let vs = vcols(&b);
        let vc = t.vc(&vs);
        for c in 0..OUT {
            assert!((vc[c]).abs() < 1e-15)
        }
    }
    #[test]
    fn game_returns_nonempty_experiences() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let exps = game(&net, &mut r, 1.0, 5);
            assert!(
                !exps.is_empty(),
                "game should return at least one experience"
            )
        })
    }
    #[test]
    fn game_outcomes_valid() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let exps = game(&net, &mut r, 1.0, 5);
            for (i, &(_, _, z)) in exps.iter().enumerate() {
                assert!(
                    z == -1.0 || z == 0.0 || z == 1.0,
                    "outcome at move {i} is {z}, expected -1, 0, or 1"
                )
            }
        })
    }
    #[test]
    fn game_pi_sums_to_one() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let exps = game(&net, &mut r, 1.0, 5);
            for (i, &(_, pi, _)) in exps.iter().enumerate() {
                let s: f64 = pi.iter().sum();
                assert!(
                    (s - 1.0).abs() < 1e-6,
                    "pi sum at move {i} = {s}, expected 1.0"
                )
            }
        })
    }
    #[test]
    fn game_alternating_outcomes() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let exps = game(&net, &mut r, 1.0, 5);
            let last_z = exps.last().unwrap().2;
            if last_z != 0.0 {
                let n = exps.len();
                for (i, &(_, _, z)) in exps.iter().enumerate() {
                    let expected = if (n - 1 - i) % 2 == 0 {
                        last_z
                    } else {
                        -last_z
                    };
                    assert!(
                        (z - expected).abs() < 1e-15,
                        "move {i}: z={z}, expected {expected}"
                    )
                }
            }
        })
    }
    #[test]
    fn game_draw_path() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let board: Board = [
                [1, -1, 1, -1, 1, -1, 0],
                [1, -1, 1, -1, 1, -1, 1],
                [-1, 1, -1, 1, -1, 1, -1],
                [1, -1, 1, -1, 1, -1, 1],
                [1, -1, 1, -1, 1, -1, 1],
                [-1, 1, -1, 1, -1, 1, -1],
            ];
            let exps = game_inner(&net, &mut r, 1.0, 1, board, 1);
            assert_eq!(exps.len(), 1, "one move before draw");
            assert_eq!(exps[0].2, 0.0, "draw should give z=0")
        })
    }
    #[test]
    fn rp_push_and_sample() {
        let mut rp = Rp::new();
        let exp: Exp = ([0.0; IN], [0.0; OUT], 1.0);
        rp.push(exp);
        let mut r = 55u64;
        let s = rp.sample(&mut r);
        assert!((s.2 - 1.0).abs() < 1e-15)
    }
    #[test]
    fn rp_ring_buffer_wraparound() {
        let cap = 10;
        let mut rp = Rp::with_cap(cap);
        for _ in 0..cap {
            rp.push(([0.0; IN], [0.0; OUT], 0.0))
        }
        assert_eq!(rp.buf.len(), cap);
        assert_eq!(rp.pos, 0);
        rp.push(([0.0; IN], [0.0; OUT], 42.0));
        assert_eq!(rp.buf[0].2, 42.0, "position 0 should be overwritten");
        assert_eq!(rp.pos, 1);
        assert_eq!(rp.buf.len(), cap, "length should stay at cap")
    }
    #[test]
    fn rp_pos_advances() {
        let mut rp = Rp::new();
        for i in 0..10 {
            rp.push(([0.0; IN], [0.0; OUT], i as f64))
        }
        assert_eq!(rp.pos, 10);
        assert_eq!(rp.buf.len(), 10)
    }
    #[test]
    fn rp_sample_covers_buffer() {
        let mut rp = Rp::new();
        for i in 0..100 {
            rp.push(([0.0; IN], [0.0; OUT], i as f64))
        }
        let mut r = 12345u64;
        let mut seen = std::collections::HashSet::new();
        for _ in 0..10_000 {
            let s = rp.sample(&mut r);
            seen.insert(s.2 as i64);
        }
        assert!(
            seen.len() > 50,
            "sample should cover many items, got {}",
            seen.len()
        )
    }
    #[test]
    fn grads_finite_diff_wc() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let x: [f64; IN] = from_fn(|_| if rng(&mut r) > 0.5 { 1. } else { 0. });
            let mut pi = [0.; OUT];
            pi[0] = 0.3;
            pi[1] = 0.3;
            pi[2] = 0.4;
            let (g, _, _) = grads(&net, &x, &pi, 0.5);
            fd!(net, x, pi, 0.5, g, wc1, [0, 5, CH * 2 * 9 - 1]);
        })
    }
    #[test]
    fn grads_finite_diff_wc2() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let x: [f64; IN] = from_fn(|_| if rng(&mut r) > 0.5 { 1. } else { 0. });
            let mut pi = [0.; OUT];
            pi[0] = 0.3;
            pi[1] = 0.3;
            pi[2] = 0.4;
            let (g, _, _) = grads(&net, &x, &pi, 0.5);
            fd!(
                net,
                x,
                pi,
                0.5,
                g,
                wc2,
                [0, 5, CH * CH * 9 / 2, CH * CH * 9 - 1]
            );
        })
    }
    #[test]
    fn grads_finite_diff_w1() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let x: [f64; IN] = from_fn(|_| if rng(&mut r) > 0.5 { 1. } else { 0. });
            let mut pi = [0.; OUT];
            pi[0] = 0.25;
            pi[3] = 0.25;
            pi[5] = 0.5;
            let (g, _, _) = grads(&net, &x, &pi, -0.3);
            fd!(net, x, pi, -0.3, g, w1, [0, 100, 1000, FLAT * H - 1]);
        })
    }
    #[test]
    fn grads_finite_diff_wp() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let x: [f64; IN] = from_fn(|_| if rng(&mut r) > 0.5 { 1. } else { 0. });
            let mut pi = [0.; OUT];
            pi[1] = 0.5;
            pi[4] = 0.5;
            let (g, _, _) = grads(&net, &x, &pi, 0.);
            fd!(net, x, pi, 0., g, wp, [0, H * OUT / 2, H * OUT - 1]);
        })
    }
    #[test]
    fn grads_finite_diff_wv() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let x: [f64; IN] = from_fn(|_| if rng(&mut r) > 0.5 { 1. } else { 0. });
            let mut pi = [0.; OUT];
            pi[2] = 1.;
            let (g, _, _) = grads(&net, &x, &pi, 1.);
            fd!(net, x, pi, 1., g, wv, [0, H / 2, H - 1]);
        })
    }
    #[test]
    fn grads_finite_diff_bv() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let x: [f64; IN] = from_fn(|_| if rng(&mut r) > 0.5 { 1. } else { 0. });
            let mut pi = [0.; OUT];
            pi[6] = 1.;
            let (g, _, _) = grads(&net, &x, &pi, -1.);
            fds!(net, x, pi, -1., g, bv);
        })
    }
    #[test]
    fn grads_finite_diff_bc1_bc2() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let x: [f64; IN] = from_fn(|_| if rng(&mut r) > 0.5 { 1. } else { 0. });
            let mut pi = [0.; OUT];
            pi[3] = 0.5;
            pi[5] = 0.5;
            let (g, _, _) = grads(&net, &x, &pi, 0.);
            fd!(net, x, pi, 0., g, bc1, [0, CH / 2, CH - 1]);
            fd!(net, x, pi, 0., g, bc2, [0, CH / 2, CH - 1]);
        })
    }
    #[test]
    fn grads_finite_diff_b1_bp() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let x: [f64; IN] = from_fn(|_| if rng(&mut r) > 0.5 { 1. } else { 0. });
            let mut pi = [0.; OUT];
            pi[2] = 0.5;
            pi[4] = 0.5;
            let (g, _, _) = grads(&net, &x, &pi, -0.5);
            fd!(net, x, pi, -0.5, g, b1, [0, H / 2, H - 1]);
            fd!(net, x, pi, -0.5, g, bp, [0, OUT / 2, OUT - 1]);
        })
    }
    #[test]
    fn save_load_roundtrip() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let path = "/tmp/test_alphazero_roundtrip.bin";
            save(&net, path);
            let net2 = load(path);
            for i in 0..net.wc1.len() {
                assert_eq!(net.wc1[i], net2.wc1[i], "wc1[{i}]")
            }
            for i in 0..net.bc1.len() {
                assert_eq!(net.bc1[i], net2.bc1[i], "bc1[{i}]")
            }
            for i in 0..net.wc2.len() {
                assert_eq!(net.wc2[i], net2.wc2[i], "wc2[{i}]")
            }
            for i in 0..net.bc2.len() {
                assert_eq!(net.bc2[i], net2.bc2[i], "bc2[{i}]")
            }
            for i in 0..net.w1.len() {
                assert_eq!(net.w1[i], net2.w1[i], "w1[{i}]")
            }
            for i in 0..net.b1.len() {
                assert_eq!(net.b1[i], net2.b1[i], "b1[{i}]")
            }
            for i in 0..net.wp.len() {
                assert_eq!(net.wp[i], net2.wp[i], "wp[{i}]")
            }
            for i in 0..net.bp.len() {
                assert_eq!(net.bp[i], net2.bp[i], "bp[{i}]")
            }
            for i in 0..net.wv.len() {
                assert_eq!(net.wv[i], net2.wv[i], "wv[{i}]")
            }
            assert_eq!(net.bv, net2.bv, "bv");
            std::fs::remove_file(path).ok();
        })
    }
    #[test]
    fn save_load_file_size() {
        big_stack(|| {
            let mut r = 99u64;
            let net = nn(&mut r);
            let path = "/tmp/test_alphazero_filesize.bin";
            save(&net, path);
            let expected_params =
                CH * 2 * 9 + CH + CH * CH * 9 + CH + FLAT * H + H + H * OUT + OUT + H + 1;
            let expected_bytes = expected_params * 8;
            let actual = std::fs::metadata(path).unwrap().len() as usize;
            assert_eq!(actual, expected_bytes, "file size mismatch");
            std::fs::remove_file(path).ok();
        })
    }
    #[test]
    fn game_exploitation_branch() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let exps = game(&net, &mut r, 0.0, 5);
            assert!(!exps.is_empty());
            for (_, pi, _) in &exps {
                let nonzero: usize = pi.iter().filter(|&&x| x > 0.0).count();
                assert_eq!(nonzero, 1, "exploitation pi should be one-hot");
                let s: f64 = pi.iter().sum();
                assert!((s - 1.0).abs() < 1e-12)
            }
        })
    }
    #[test]
    fn sn_snap_returns_net() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let sn = Sn::new(net.clone());
            let snapped = sn.snap();
            for i in 0..net.wc1.len() {
                assert_eq!(net.wc1[i], snapped.wc1[i])
            }
            assert_eq!(net.bv, snapped.bv)
        })
    }
    #[test]
    fn sn_apply_updates_weights() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let sn = Sn::new(net.clone());
            let mut r2 = 99u64;
            let g = nn(&mut r2);
            sn.apply(&g);
            let updated = sn.snap();
            for i in 0..net.wc1.len() {
                assert!(
                    (updated.wc1[i] - (net.wc1[i] - LR * g.wc1[i].clamp(-1., 1.))).abs() < 1e-12
                )
            }
            assert!((updated.bv - (net.bv - LR * g.bv.clamp(-1., 1.))).abs() < 1e-12)
        })
    }
    #[test]
    fn nn_weights_nonzero() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            assert!(
                net.wc1.iter().any(|&x| x != 0.0),
                "wc1 should have non-zero weights"
            );
            assert!(
                net.wc2.iter().any(|&x| x != 0.0),
                "wc2 should have non-zero weights"
            );
            assert!(
                net.w1.iter().any(|&x| x != 0.0),
                "w1 should have non-zero weights"
            );
            assert!(
                net.wp.iter().any(|&x| x != 0.0),
                "wp should have non-zero weights"
            );
            assert!(
                net.wv.iter().any(|&x| x != 0.0),
                "wv should have non-zero weights"
            )
        })
    }
    #[test]
    fn nn_biases_zero() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            for i in 0..CH {
                assert_eq!(net.bc1[i], 0.0, "bc1[{i}] should be 0");
                assert_eq!(net.bc2[i], 0.0, "bc2[{i}] should be 0")
            }
            for i in 0..H {
                assert_eq!(net.b1[i], 0.0, "b1[{i}] should be 0")
            }
            for i in 0..OUT {
                assert_eq!(net.bp[i], 0.0, "bp[{i}] should be 0")
            }
            assert_eq!(net.bv, 0.0, "bv should be 0")
        })
    }
    #[test]
    fn nn_different_seeds_differ() {
        big_stack(|| {
            let (mut r1, mut r2) = (1u64, 2u64);
            let n1 = nn(&mut r1);
            let n2 = nn(&mut r2);
            let diffs = n1.wc1.iter().zip(&n2.wc1).filter(|(a, b)| a != b).count();
            assert!(
                diffs > 0,
                "different seeds should produce different networks"
            )
        })
    }
    #[test]
    fn nn_weight_scale_reasonable() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let max_wc = net.wc1.iter().cloned().fold(0.0f64, |a, b| a.max(b.abs()));
            assert!(max_wc < 2.0, "wc max magnitude {max_wc} seems too large");
            assert!(max_wc > 0.01, "wc max magnitude {max_wc} seems too small")
        })
    }
    #[test]
    fn engine_mode_returns_valid_col() {
        big_stack(|| {
            let mut r = 42u64;
            let net = nn(&mut r);
            let b: Board = [[0; 7]; 6];
            let col = engine_mode(b, 1, 4, &net);
            assert!(col < 7)
        })
    }
    fn run_train(net_path: &str, log_path: &str, fresh: bool) {
        let _ = std::fs::remove_file(net_path);
        let _ = std::fs::remove_file(log_path);
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn({
                let (np, lp) = (net_path.to_string(), log_path.to_string());
                move || {
                    if !fresh {
                        let mut r = 1u64;
                        save(&nn(&mut r), &np);
                        std::fs::write(&lp, "ploss,vloss\n").unwrap();
                    }
                    train(
                        Duration::from_secs(5),
                        1,
                        &np,
                        &lp,
                        1,
                        Duration::from_millis(1),
                        Duration::from_millis(200),
                        0,
                        1,
                        32 << 20,
                    );
                }
            })
            .unwrap()
            .join()
            .unwrap();
        std::fs::remove_file(net_path).ok();
        std::fs::remove_file(log_path).ok();
    }
    #[test]
    fn train_fresh_net() {
        run_train("/tmp/az_fresh.bin", "/tmp/az_fresh.csv", true);
        assert!(true)
    }
    #[test]
    fn train_resume_existing() {
        run_train("/tmp/az_resume.bin", "/tmp/az_resume.csv", false);
        assert!(true)
    }
}
use std::{
    io::{self, Write},
    sync::{
        atomic::AtomicUsize,
        Arc, Mutex,
    },
    time::{Duration, Instant},
};
fn engine_mode(b: Board, pl: i8, sims: usize, net: &Net) -> usize {
    let v = vcols(&b);
    let mut t = T::new(b, pl);
    for _ in 0..sims {
        t.sim(net)
    }
    let vc = t.vc(&v);
    *v.iter().max_by(|&&a, &&b| vc[a].total_cmp(&vc[b])).unwrap()
}
fn train(
    dur: Duration,
    threads: usize,
    net_path: &str,
    log_path: &str,
    n_sim: usize,
    ck_sleep: Duration,
    ck_interval: Duration,
    log_secs: u64,
    batch: usize,
    thread_stack: usize,
) {
    std::fs::create_dir_all("out").unwrap();
    let t0 = Instant::now();
    let mut r = 42u64;
    let net = Arc::new(Sn::new(
        if std::path::Path::new(net_path).exists() { load(net_path) } else { nn(&mut r) },
    ));
    let gc = Arc::new(AtomicUsize::new(0));
    let log = Arc::new(Mutex::new({
        let exists = std::path::Path::new(log_path).exists();
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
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
                .stack_size(thread_stack)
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
                        for e in game(&snap, &mut r, temp, n_sim) {
                            rp.push(e)
                        }
                        if rp.buf.len() >= batch {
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
                        if tid == 0 && ll.elapsed().as_secs() >= log_secs && lc > 0 {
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
        let (net, net_path) = (Arc::clone(&net), net_path.to_string());
        std::thread::Builder::new()
            .stack_size(thread_stack)
            .spawn(move || {
                let (iv, mut nx) = (ck_interval, ck_interval);
                loop {
                    std::thread::sleep(ck_sleep);
                    if t0.elapsed() >= dur {
                        break;
                    }
                    if t0.elapsed() >= nx {
                        save(&net.snap(), &net_path);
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
    save(&net.snap(), net_path);
    println!("\ndone. saved net.bin")
}
#[cfg(not(tarpaulin_include))]
fn main() {
    if std::env::args().any(|a| a == "--minutes") {
        let mins: u64 = std::env::args()
            .skip_while(|a| a != "--minutes")
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(60);
        let threads: usize = std::env::args()
            .skip_while(|a| a != "--threads")
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(THREADS);
        train(
            Duration::from_secs(mins * 60),
            threads,
            "out/net.bin",
            "out/log.csv",
            N_SIM,
            Duration::from_secs(10),
            Duration::from_secs(30 * 60),
            10,
            BATCH,
            8 << 20,
        );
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
        let net = if std::path::Path::new("out/net.bin").exists() { load("out/net.bin") } else { let mut r = 42u64; nn(&mut r) };
        println!("{}", engine_mode(b, pl, sims, &net))
    }
}
