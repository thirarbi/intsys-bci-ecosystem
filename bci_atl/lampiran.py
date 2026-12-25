"""Lampiran: model ATL berbasis agen (ringkas). ILUSTRATIF, TIDAK DIKALIBRASI.
Narasi video, bukan data lapangan. Tag [mm:ss] = waktu video. 1 langkah = 1 minggu."""
import numpy as np

# spesies: populasi, ukuran troop, preferensi elang, bisa mobbing, dekati manusia
SP = [(800, 20, 1.0, 1, 1), (400, 16, 1.0, 1, 0), (250, 20, .8, 0, 0),
      (200, 8, .15, 0, 0), (150, 5, .05, 0, 0)]                      # [13:39],[13:48]
P = dict(alpha=.25, beta=.06, lam=.01, w0=.02, th0=.45, delta=.03, th_min=.25, q=1.,
         hear=10., a_loss=1., a_att=.3, a_quiet=0., p_mix=.5, p_hum=.15, r=.0035,
         cap=1.05, cost=.3, n_ad=2, att=12, fl_wk=70, chick=.35, s0=.3, s_max=.85,
         gamma=.05, eps=.1, flush=1.4, refuge=2., vuln=(1., .25, .25, .08),
         k_star=np.inf, delay=0, share=True, learn=True, simple=False, weeks=260)
SC = dict(A={}, B=dict(share=False), C=dict(learn=False), D1=dict(q=0.),
          D2=dict(simple=True), D3=dict(q=0., simple=True),
          E=dict(k_star=10., delay=12), F=dict(k_star=10., delay=2), G=dict(n_ad=0))

def run(seed, **kw):
    p = {**P, **kw}; rng = np.random.default_rng(seed)
    sp, n = [], []
    for k, (pop, sz, *_) in enumerate(SP):          # troop = agen
        m = round(pop / sz); b, e = divmod(pop, m); n += [b + 1] * e + [b] * (m - e); sp += [k] * m
    n = np.array(n, float); n0 = n.copy(); T = len(n); cap = p['cap'] * n0
    pref, mob, hum = (np.array([SP[k][i] for k in sp], float) for i in (2, 3, 4))
    w = np.full(T, p['w0']); th = np.full(T, p['th0'])                # naif [07:27]
    skill, present, alarm, breach, V = p['s0'], p['n_ad'] > 0, 0., None, np.array(p['vuln'])
    N, K = [n.sum()], []
    for t in range(p['weeks']):
        # AMATI: alarm minggu lalu, spesies lain, manusia [07:45]
        heard = rng.random(T) < (1 - np.exp(-alarm / p['hear']) if p['share'] else 0.)
        mixed = rng.random(T) < p['p_mix']
        human = (rng.random(T) < p['p_hum']) & (hum > 0)
        w = np.where(heard, w + p['beta'] * (1 - w), w)                # R2 [08:15]
        alert = w >= th                                                # w >= theta
        act = np.zeros(T, int); act[alert] = 1                         # MAKAN / SEMBUNYI [08:22]
        if not p['simple']:
            mb = alert & (mob > 0) & (n >= 10) & mixed                 # MOBBING [20:19]
            act[alert & ~mb & human] = 2; act[mb] = 3                  # DEKATI_MANUSIA [15:47]
        # PREDATOR: target ~ preferensi * n/n_awal, peluang epsilon acak [10:41]
        ad = p['n_ad'] * p['att'] if present else 0
        fl = int(p['n_ad'] * p['att'] * p['chick']) if present and t >= p['fl_wk'] and p['n_ad'] else 0
        k = np.zeros(T, int); hit = np.zeros(T, bool); nn = n.copy()   # anak elang [20:11]
        for h in range(ad + fl):
            idx = np.flatnonzero(nn >= 1)
            if idx.size == 0: break
            if rng.random() < p['eps']: i = rng.choice(idx)
            else:
                wt = pref[idx] * nn[idx] / n0[idx]; i = rng.choice(idx, p=wt / wt.sum())
            f = p['flush'] if alert[i] and h < ad and p['n_ad'] >= 2 else 1.   # FLUSH_AMBUSH [15:04]
            ps = skill * V[act[i]] * f * (nn[i] / n0[i]) ** p['refuge']
            hit[i] = True
            if rng.random() < min(1., ps): k[i] += 1; nn[i] -= 1
        if p['learn'] and ad + fl > 0:                                 # R1 [06:07]
            skill += p['gamma'] * k.sum() / ((ad + fl) / p['att']) * (1 - skill / p['s_max']) * .5
        # SIARKAN_ALARM: hanya troop siaga; bobot penuh jika kehilangan
        alarm = float(np.where(k > 0, p['a_loss'], np.where(hit, p['a_att'], p['a_quiet']))[alert].sum())
        ob = (k > 0) & (rng.random(T) < p['q'])                        # kerugian teramati
        w = np.where(ob, w + p['alpha'] * (1 - w), (1 - p['lam']) * w)  # B1 [08:07] / habituasi
        th = np.where(ob, np.maximum(p['th_min'], th - p['delta']), th)
        n = np.maximum(n + p['r'] * n * (1 - n / cap) * np.where(alert, 1 - p['cost'], 1.) - k, 0.)
        if breach is None and k.sum() > p['k_star']: breach = t        # SUPERVISOR [22:55]
        if breach is not None and t >= breach + p['delay']: present = False  # tarik elang [13:00]
        N.append(n.sum()); K.append(k.sum())
    return np.array(N), np.array(K)

if __name__ == '__main__':
    for s, kw in SC.items():
        f = [run(i, **kw)[0][-1] / 18 for i in range(10)]
        print(f'{s:3s} populasi minggu 260 = {np.mean(f):5.1f}% N0 (10 seed)')
