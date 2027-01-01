"""Vẽ kết quả của RCAP trên bộ chuẩn từ ../output: KB7/r_bench.jsonl, KB6/r_ref.jsonl (và KB6/r_bench_v1.jsonl, KB8/r_rnpg.jsonl nếu có).

  python3 plots_bench.py                          # sigma = 0,1, tau ở mức 50%, ghi bench_*.png vào ../output/KB7
  python3 plots_bench.py --sigma 0.05 --level 0.25 --out thu_muc

Chỉ đọc kết quả đã có, không cần librc.so nên chạy được cả trên Windows. Hình của dữ liệu đầu vào: ../data/visualize.py.
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(os.path.join(HERE, '..', 'data'))
from visualize import *                                         # kiểu dáng, màu, tên bộ và DATA (thư mục data) dùng chung với hình dữ liệu

METHODS = {'relaxed': ('RCAP nới lỏng', B, 'o'), 'nonrob': ('CAMDP không bền vững', O, 's'), 'strict': ('RCAP chặt (thực hành)', A, '^'),
           'strict-th': ('RCAP chặt (lý thuyết)', Y, 'D'), 'rob-unc': ('Bền vững, không ràng buộc', M, 'v'), 'rnpg': ('RNPG', '#6a4ce2', 'P')}     # thứ tự này giữ các màu kề nhau dễ phân biệt

# Chính sách đơn tốt nhất tìm bằng cách khác, khi tốt hơn mọi chính sách mà bộ lập kế hoạch tìm được: (bộ, sigma, level) -> thưởng.
# CRS: tiến hóa vi phân trên 6 xác suất hành động, 3 seed cho cùng kết quả.
SINGLE = {('crs', .1, .5): .02256}


def read(name):
    p = os.path.join(HERE, '..', 'output', name)
    if not os.path.exists(p): return []
    out = []
    for l in open(p):
        try: out.append(json.loads(l))
        except ValueError: pass                                 # dòng cuối bị cắt khi dừng giữa chừng
    return out


def envelope(gu, gr):
    """bao lõm trên của các điểm (g_u, g_r), từ điểm g_r lớn nhất tới điểm g_u lớn nhất; trả về g_u tăng dần"""
    H = []
    for i in np.lexsort((gr, gu)):
        while H and gr[H[-1]] <= gr[i]: H.pop()
        while len(H) > 1 and (gr[H[-1]] - gr[H[-2]]) * (gu[i] - gu[H[-2]]) <= (gr[i] - gr[H[-2]]) * (gu[H[-1]] - gu[H[-2]]): H.pop()
        H.append(i)
    return gu[H], gr[H]


class Result:
    def __init__(s, sg, lv):
        ok = lambda r: np.isclose(r['sigma'], sg) and np.isclose(r['level'], lv)
        s.rows, s.old, refs = [[r for r in read(f) if ok(r)] for f in ('KB7/r_bench.jsonl', 'KB6/r_bench_v1.jsonl')] + [[r for r in read('KB6/r_ref.jsonl') if np.isclose(r['sigma'], sg)]]
        key = lambda r: (r['name'], r['i'], r['N'], r['k']); D = {key(r): r['res'] for r in read('KB8/r_rnpg.jsonl') if ok(r)}
        for r in s.rows:
            if r['N']: r['res'].update(D.get(key(r), {}))
        s.rnpg = bool(D)
        if not s.rows: raise SystemExit(f'r_bench.jsonl chưa có kết quả cho sigma={sg}, level={lv}; hãy chạy e6_bench.py trước')
        P = defaultdict(list); one = {}
        for r in refs:
            k = r['name'], r['i']; P[k].append((r['gu'], r['gr']))
            if ok(r) and r['single'] is not None: one[k] = max(one.get(k, -9), r['single'])
        s.tau, s.opt, s.st, s.env = {}, {}, {}, {}
        for r in s.rows + s.old:                                # tham chiếu: tốt nhất trong mọi lần tính khi biết đúng P (như better_refs của e6_bench.py)
            if r['N']: continue
            k = r['name'], r['i']; s.tau[k] = r['tau']; s.st[k] = max(s.st.get(k, -9), r['OPTst'], one.get(k, -9)); s.opt[k] = max(s.opt.get(k, -9), r['OPT'], s.st[k])
        for k, p in P.items():
            if k not in s.tau: continue
            u, r = envelope(*[np.concatenate([q[j] for q in p]) for j in (0, 1)]); s.env[k] = u, r
            if u[-1] >= s.tau[k]: s.opt[k] = max(s.opt[k], float(np.interp(s.tau[k], u, r)))
        for (n, g, l), v in SINGLE.items():
            if (n, 0) in s.st and np.isclose(g, sg) and np.isclose(l, lv): s.st[n, 0] = max(s.st[n, 0], v)
        s.names = [n for n in NAMES if any(k[0] == n for k in s.opt)] + sorted({k[0] for k in s.opt} - set(NAMES))

    def curve(s, name, m, what, rows=None):
        """N, trung bình và sai số chuẩn giữa các lần chạy; với garnet lấy trung bình 5 seed trong từng MDP trước"""
        by = defaultdict(lambda: defaultdict(list))
        for r in s.rows if rows is None else rows:
            if r['N'] and r['name'] == name and m in r['res']:
                gr, gu, ok = r['res'][m]; k = name, r['i']
                by[r['N']][r['i']].append({'gap': s.opt[k] - gr, 'viol': max(0, r['tau'] - gu), 'inf': 100. * (not ok), 'over': 100. * (r['tau'] - gu > .005)}[what])
        N = np.array(sorted(by)); X = [np.array([np.mean(v) for v in by[n].values()]) if len(by[n]) > 1 else np.array(*by[n].values()) for n in N]
        return N, np.array([x.mean() for x in X]), np.array([x.std(ddof=1) / len(x)**.5 if len(x) > 1 else 0. for x in X])

    def mean(s, d, name): return float(np.mean([v for k, v in d.items() if k[0] == name]))


def key(m, **k): return plt.Line2D([], [], color=METHODS[m][1], marker=METHODS[m][2], ms=5.5, mec='white', mew=.8, label=METHODS[m][0], **k)


def fig_frontier(R, sg, lv, out):
    N = [n for n in R.names if (n, 0) in R.env]
    if not N: return
    f, ax, c = grid(len(N))
    for j, (a, n) in enumerate(zip(ax, N)):
        k = n, 0; u, r = R.env[k]; t = R.tau[k]; a.axvline(t, color=SEC, lw=1, ls=(0, (5, 3))); a.plot(u, r, color=B, marker='.', ms=3, lw=1.6)
        a.plot(t, R.st[k], 's', color=O, ms=6, mec='white', mew=1); a.plot(t, R.opt[k], 'o', color=B, ms=7, mec='white', mew=1.2)
        a.set_title(NAMES.get(n, n) + (' (MDP 0)' if n.startswith('garnet') else '')); a.margins(y=.12)
        for x in (a.xaxis, a.yaxis): x.set_major_formatter(FuncFormatter(vn)); x.set_major_locator(MaxNLocator(3))
        if j >= len(N) - c: a.set_xlabel('ràng buộc $g_u$')
        if j % c == 0: a.set_ylabel('thưởng $g_r$')
    finish(f, out + 'bench_1_bien_pareto.png', 'Biên thưởng – ràng buộc khi biết đúng mô hình', f'σ = {vn(sg)}. Đường nối là giá trị đạt được khi luân phiên hai chính sách. Biên là tốt nhất tìm được, chưa chứng minh tối ưu.', legend=[
        plt.Line2D([], [], color=B, label='bao lõm (luân phiên)'), plt.Line2D([], [], ls='', marker='o', ms=7, color=B, label='luân phiên tốt nhất tại τ'),
        plt.Line2D([], [], ls='', marker='s', ms=6, color=O, label='một chính sách tốt nhất'), plt.Line2D([], [], color=SEC, lw=1, ls=(0, (5, 3)), label='ngưỡng τ')])


def fig_learn(R, sg, lv, out, what, ms, path, title, note, ylabel):
    f, ax, c = grid(len(R.names))
    for j, (a, n) in enumerate(zip(ax, R.names)):
        if what == 'gap': a.axhline(0, color='#a5a5a5', lw=.8)
        for m in ms[::-1]:
            N, y, e = R.curve(n, m, what)
            if not len(N): continue
            inf = R.curve(n, m, 'inf')[1] > 50; _, cl, mk = METHODS[m]
            a.fill_between(N, y - e, y + e, color=cl, alpha=.15, lw=0); a.plot(N, y, color=cl); a.plot(N[~inf], y[~inf], ls='', marker=mk, color=cl, ms=5.5, mec='white', mew=.8)
            if what == 'gap': a.plot(N[inf], y[inf], ls='', marker=mk, color='white', ms=4.5, mec=cl, mew=1.1)
        logN(a); a.yaxis.set_major_locator(MaxNLocator(4)); a.yaxis.set_major_formatter(FuncFormatter(vn)); a.set_title(NAMES.get(n, n))
        if j >= len(R.names) - c: a.set_xlabel('số mẫu mỗi cặp $N$')
        if j % c == 0: a.set_ylabel(ylabel)
    H = [key(m) for m in ms]
    if what == 'gap': H.append(plt.Line2D([], [], ls='', marker='o', ms=4.5, color='white', mec=SEC, mew=1.1, label='đa số lần chạy vô nghiệm'))
    finish(f, out + path, title, note, legend=H)


def fig_feasible(R, sg, lv, out):
    NS = sorted({r['N'] for r in R.rows} - {0}); f, ax = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
    for a, m in zip(ax, ('strict', 'strict-th')):
        Z = np.full((len(R.names), len(NS)), np.nan)
        for i, n in enumerate(R.names):
            for N, y in zip(*R.curve(n, m, 'inf')[:2]): Z[i, NS.index(N)] = 100 - y
        a.pcolormesh(Z, cmap=BLUES, vmin=0, vmax=100, edgecolor='white', lw=2)
        for i, j in np.ndindex(Z.shape): a.text(j + .5, i + .5, '–' if np.isnan(Z[i, j]) else vn(round(Z[i, j])), ha='center', va='center', fontsize=7.5, color='white' if Z[i, j] > 60 else INK if Z[i, j] > 0 else SEC)
        a.set_xticks(np.arange(len(NS)) + .5, [f'{N:,}'.replace(',', '.') for N in NS]); a.set_yticks(np.arange(len(R.names)) + .5, [NAMES.get(n, n) for n in R.names]); a.set_ylim(len(R.names), 0)
        a.grid(False); a.tick_params(length=0); a.spines[:].set_visible(False); a.set_title(METHODS[m][0]); a.set_xlabel('số mẫu mỗi cặp $N$')
    finish(f, out + 'bench_4_kha_thi.png', 'Bản chặt cần bao nhiêu mẫu để có nghiệm', f'Phần trăm lần chạy tìm được chính sách thỏa ngưỡng đã siết. σ = {vn(sg)}; dấu – là không có dữ liệu ở mức N đó.')


def dumbbell(R, L, Rr, names, colors, out, path, title, note, xlabel):
    f, a = plt.subplots(figsize=(7.4, 3.7)); n = len(R.names)
    for y, (x0, x1) in enumerate(zip(L[::-1], Rr[::-1])):
        a.plot([x0, x1], [y, y], color='#c2c2c2', lw=2); a.plot(x0, y, 's', color=colors[0], ms=7, mec='white', mew=1.2); a.plot(x1, y, 'o', color=colors[1], ms=8, mec='white', mew=1.2)
        if abs(x0 - x1) > .02 * max(map(abs, L + Rr)):
            q = 1 if x0 > x1 else -1; a.annotate(vn(round(x0, 1)), (x0, y), (7 * q, 0), textcoords='offset points', va='center', ha='left' if q > 0 else 'right', fontsize=7.5)
            a.annotate(vn(round(x1, 1)), (x1, y), (-7 * q, 0), textcoords='offset points', va='center', ha='right' if q > 0 else 'left', fontsize=7.5)
        else: a.annotate(' → '.join(dict.fromkeys(vn(round(x, 1) + 0.) for x in (x0, x1))), (max(x0, x1), y), (8, 0), textcoords='offset points', va='center', fontsize=7.5)
    a.set_yticks(range(n), [NAMES.get(k, k) for k in R.names[::-1]]); a.set_ylim(-.6, n - .4); a.margins(x=.08); a.grid(axis='y', visible=False); a.xaxis.set_major_formatter(FuncFormatter(vn)); a.set_xlabel(xlabel)
    finish(f, out + path, title, note, legend=[plt.Line2D([], [], ls='', marker=m, ms=7, color=c, label=l) for m, c, l in zip('so', colors, names)])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--sigma', type=float, default=.1); ap.add_argument('--level', type=float, default=.5); ap.add_argument('--out', default=os.path.join(HERE, '..', 'output', 'KB7'))
    a = ap.parse_args(); sg, lv = a.sigma, a.level; os.makedirs(a.out, exist_ok=True); out = os.path.join(a.out, ''); R = Result(sg, lv); s = f'σ = {vn(sg)}, τ ở mức {vn(100 * lv)}%, 5 seed mỗi MDP. '
    fig_frontier(R, sg, lv, out)
    fig_learn(R, sg, lv, out, 'gap', ['relaxed', 'strict', 'strict-th'] + ['rnpg'] * R.rnpg, 'bench_2_khoang_cach.png', 'Khoảng cách tới lời giải tham chiếu theo số mẫu', s + 'Thấp hơn là tốt hơn. Dải mờ là một sai số chuẩn.', 'khoảng cách thưởng')
    fig_learn(R, sg, lv, out, 'viol', [m for m in METHODS if m != 'rnpg' or R.rnpg], 'bench_3_vi_pham.png', 'Vi phạm ràng buộc theo số mẫu', s + 'Hai bản chặt nằm trên trục 0 khi không vi phạm; ở CRS, đường cam trùng đường hồng. Dải mờ là một sai số chuẩn.', 'mức vi phạm')
    fig_feasible(R, sg, lv, out)
    pct = lambda d: [100 * R.mean(d, n) / R.mean(R.opt, n) for n in R.names]
    dumbbell(R, pct(R.st), [100.] * len(R.names), ['một chính sách tốt nhất', 'luân phiên hai chính sách'], [O, B], out, 'bench_5_luan_phien.png', 'Lợi ích của luân phiên hai chính sách',
             f'Khi biết đúng mô hình, σ = {vn(sg)}, τ ở mức {vn(100 * lv)}%.', 'thưởng đạt được, % so với luân phiên tốt nhất')
    if R.old:
        R.names = [n for n in R.names if any(r['name'] == n and r['N'] for r in R.old)]     # chỉ các bộ đã chạy với cả hai bộ lập kế hoạch
        N = {n: min(max(r['N'] for r in R.rows if r['name'] == n), max(r['N'] for r in R.old if r['name'] == n)) for n in R.names}
        g = lambda rows: [100 * dict(zip(*R.curve(n, 'relaxed', 'gap', rows)[:2]))[N[n]] / R.mean(R.opt, n) for n in R.names]
        if N: dumbbell(R, g(R.old), g(R.rows), ['bộ lập kế hoạch cũ', 'bộ lập kế hoạch mới'], [O, B], out, 'bench_6_truoc_sau.png', 'Sửa bộ lập kế hoạch: khoảng cách của RCAP nới lỏng',
                                     s + 'Ở N lớn nhất của mỗi bộ. Thấp hơn là tốt hơn.', 'khoảng cách, % so với thưởng tham chiếu')
