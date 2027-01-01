"""Tỷ lệ vi phạm của RCAP chặt trên nhiều MDP độc lập (KB23): đọc r_tight.jsonl do e7_tighten.py ghi.

  python3 e7_rate.py ../output/KB23/r_tight.jsonl

Mỗi MDP là một phép thử độc lập, tính là hỏng nếu vi phạm ở ít nhất một mức ngưỡng. In số MDP hỏng và cận trên 95% (Clopper–Pearson, một phía) của tỷ lệ hỏng.
Chỉ cần Python, không cần librc.so.
"""
import json, math, sys

EPS = 1e-6; ALPHA = .05
RULES = [('root', '0.15', 'c = 0,15 (chính)'), ('grid', '0.1', 'κ = 0,1')] + [('root', c, f'c = {c}'.replace('.', ',')) for c in ('0.1', '0.125', '0.175', '0.2')]


def upper(x, n, alpha=ALPHA):
    """cận trên một phía của xác suất hỏng khi thấy x lần trong n phép thử độc lập"""
    if x >= n: return 1.
    lo, hi = x / n, 1.
    for _ in range(100):
        p = (lo + hi) / 2; c = sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p) + (n - j) * math.log1p(-p)) for j in range(x + 1))
        lo, hi = (p, hi) if c > alpha else (lo, p)
    return hi


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); mdp = {}
    for l in open(sys.argv[1], encoding='utf-8'):
        r = json.loads(l); mdp.setdefault((r['name'], r['i']), []).append(r)
    if any(len({(r['N'], r['k'], r['sigma']) for r in X}) > 1 for X in mdp.values()): raise SystemExit('Có MDP được dùng cho nhiều mẫu hoặc nhiều sigma: các phép thử không độc lập, cận dưới đây không còn đúng.')
    n = len(mdp); print(f'{n} MDP độc lập, {sum(map(len, mdp.values()))} lần chạy, mức ngưỡng mỗi MDP: {sorted({len(X) for X in mdp.values()})}')
    for f, c, lab in RULES:
        bad = [(r['tau'] - r[f][c][1], r) for X in mdp.values() for r in X if r['tau'] - r[f][c][1] > EPS]; x = len({(r['name'], r['i']) for _, r in bad})
        print(f'{lab:18s} MDP hỏng {x}, lần chạy vi phạm {len(bad)}, hụt nhiều nhất {max((d for d, _ in bad), default=0):.6f}, cận trên 95% {100 * upper(x, n):.4f}%')
        if (f, c) in (('root', '0.15'), ('grid', '0.1')):
            for d, r in sorted(bad, key=lambda q: -q[0]): print(f"    {r['name']} i={r['i']} N={r['N']} sigma={r['sigma']} mức={r['level']} hụt {d:.6f}")
