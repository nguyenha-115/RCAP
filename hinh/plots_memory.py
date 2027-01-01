"""Vẽ kết quả của RCAP-M (chính sách nhớ nợ an toàn) từ ../output. Mỗi hình nằm trong thư mục của kịch bản tương ứng.

  python3 plots_memory.py                 # cả năm hình
  python3 plots_memory.py KB21 KB26       # chỉ hình của các kịch bản này

KB20/vi_du.png       ba lớp chính sách trên MDP của Hình 21, và nợ phản ứng với đối thủ thế nào trên CRS
KB21/hoc_tu_mau.png  phần thưởng khi học từ mẫu, 10 bộ, cạnh các phương pháp không nhớ
KB22/thua_so_S.png   số mẫu cần có theo số lá và theo độ lệch
KB26/thoi_gian.png   ràng buộc còn hụt bao nhiêu sau T bước
KB28/danh_doi.png    phần thưởng và mức hụt của các phương pháp, khi đổi trọng số của RNPG
Chỉ đọc kết quả đã có, không cần librc.so nên chạy được cả trên Windows.
"""
import json, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(os.path.join(HERE, '..', 'data'))
from visualize import *                                         # kiểu dáng, màu và tên bộ dùng chung với các hình khác
OUT = os.path.join(HERE, '..', 'output'); R, P = '#d6336c', '#6a4ce2'      # R: RCAP-M; P: RNPG (như plots_bench.py)
EPS = 1e-6


def rows(*p):
    with open(os.path.join(OUT, *p), encoding='utf-8') as f: return [json.loads(l) for l in f if l.strip()]
def load(*p):
    with open(os.path.join(OUT, *p), encoding='utf-8') as f: return json.load(f)
def best():
    """OPT_H của từng cấu hình, tính ở KB20"""
    return {(r['name'], r['i'], r['sigma'], r['level']): r['opt'] for r in rows('KB20', 'r_memory.jsonl')}
def vnN(v): return f'{v:,.0f}'.replace(',', '.')
def line(c, l, m='o', **k): return plt.Line2D([], [], color=c, marker=m, ms=5.5, mec='white', mew=.8, label=l, **k)
def label(a, x, y, t, dx=6, dy=0, ha='left', **k): a.annotate(t, (x, y), (dx, dy), textcoords='offset points', ha=ha, va=k.pop('va', 'center'), fontsize=7.5, color=SEC, **k)


def example():
    D = load('KB20', 'r_example.json'); c, p = D['classes'], D['path']; f = plt.figure(figsize=(9.4, 4.5)); g = f.add_gridspec(2, 2, width_ratios=[1, 1.35]); a = f.add_subplot(g[:, 0]); t = c['tau']
    a.axvline(t, color=SEC, lw=1.1, ls=(0, (6, 4))); a.plot(*c['pareto'], color=O); a.plot(*c['hull'], color=B); a.plot(*c['memory'], color=R)
    for y, col, q in ((c['stationary'], O, 'dừng'), (c['ts'], B, 'luân phiên'), (c['rcapm']['1000'][0], R, 'nhớ nợ')): a.plot(t, y, 'o', color=col, ms=7, mec='white', mew=1.2); label(a, t, y, f'{q} {vn(round(y, 2))}', 7 if col != O else -8, 7 if col == R else -7 if col == O else 5, ha='left' if col != O else 'right')
    a.annotate(f'ngưỡng τ = {vn(round(t, 2))}', (t, 0), (-5, 6), textcoords='offset points', ha='right', fontsize=7.5, color=SEC, xycoords=('data', 'axes fraction'))
    a.set_title(f'(a) MDP của Hình 21, σ = {vn(c["sigma"])}'); a.set_xlabel('ngưỡng ràng buộc'); a.set_ylabel('phần thưởng tốt nhất còn đạt được'); a.set_ylim(0); a.set_xlim(0, .47)
    T, V = p['T'], p['V']; x = np.arange(3 * T); w = 300; k = np.ones(w) / w; b, d = f.add_subplot(g[0, 1]), f.add_subplot(g[1, 1])
    for q in (b, d):
        q.axvspan(T, 2 * T, color='#f4f4f4', lw=0, zorder=0); q.set_xlim(0, 3 * T); q.set_xticks(range(0, 3 * T + 1, 1500), [vnN(v) for v in range(0, 3 * T + 1, 1500)])
    b.plot(x, np.array(p['Y']) / V, color=R, lw=1.2); b.set_title('(b) CRS: nợ chia cho V'); b.set_ylim(0, .75); b.tick_params(labelbottom=False)
    for i, s in enumerate(('nhắm phần thưởng', 'nhắm ràng buộc', 'nhắm phần thưởng')): b.text((i + .5) * T, .66, 'đối thủ ' + s, ha='center', fontsize=7.5, color=SEC)
    for v, col, ref in ((p['r'], P, p['opt']), (p['u'], A, p['tau'])): d.plot(x[w - 1:], np.convolve(v, k, 'valid'), color=col, lw=1.3); d.axhline(ref, color=col, lw=1, ls=(0, (6, 4)))
    d.set_title('(c) CRS: trung bình 300 bước gần nhất'); d.set_xlabel('bước'); d.set_ylim(0, .95)
    for q in (a, b, d): q.yaxis.set_major_formatter(FuncFormatter(vn)); q.yaxis.set_major_locator(MaxNLocator(5))
    a.xaxis.set_major_formatter(FuncFormatter(vn))
    finish(f, os.path.join(OUT, 'KB20', 'vi_du.png'), 'Nhớ một con số làm được gì', f'(b, c): σ = {vn(p["sigma"])}, V = {vn(V)}. Nét đứt ở (c) là hai mức cần giữ: phần thưởng {vn(round(p["opt"], 3))} (tối ưu của mọi chính sách) và ngưỡng τ = {vn(round(p["tau"], 3))}.', legend=[
        plt.Line2D([], [], color=O, label='chính sách dừng'), plt.Line2D([], [], color=B, label='luân phiên'), plt.Line2D([], [], color=R, label='nhớ nợ'), plt.Line2D([], [], color=P, label='phần thưởng r'), plt.Line2D([], [], color=A, label='ràng buộc u')])


def learn():
    opt = best(); S = {}; vi = defaultdict(lambda: [0, 0]); ok = lambda r: r['sigma'] == .1 and r['level'] == .5
    def add(m, r, gr, gu, count=True):
        S.setdefault(m, defaultdict(lambda: defaultdict(lambda: defaultdict(list))))[r['name']][r['N']][r['i']].append(100 * gr / opt[r['name'], r['i'], .1, .5])
        if count: vi[m][0] += gu < r['tau'] - EPS; vi[m][1] += 1
    for r in rows('KB21', 'r_memory.jsonl'): add('m', r, r['gr'], r['gu'])
    for r in rows('KB21', 'r_few.jsonl'): add('m', r, r['gr'], r['gu'], False)
    tau = {}
    for r in rows('KB7', 'r_bench.jsonl'):
        if ok(r) and r['N']: add('relaxed', r, *r['res']['relaxed'][:2]); tau[r['name'], r['i']] = r['tau']
    for r in rows('KB9', 'r_tight.jsonl'):
        if ok(r) and r['N']: add('k', r, *r['grid']['0.1'][:2])
    for r in rows('KB8', 'r_rnpg.jsonl'):
        if ok(r) and r['N']: add('rnpg', {**r, 'tau': tau[r['name'], r['i']]}, *r['res']['rnpg-safe'][:2])
    M = [('m', 'RCAP-M', R, 'o'), ('relaxed', 'RCAP nới lỏng', B, 's'), ('k', 'RCAP chặt, κ = 0,1', A, '^'), ('rnpg', 'RNPG an toàn', P, 'P')]; f, ax, c = grid(len(NAMES))
    for j, (a, n) in enumerate(zip(ax, NAMES)):
        a.axhline(100, color='#a5a5a5', lw=.8)
        for m, _, col, mk in M[::-1]:
            N = sorted(S[m][n]); y = [np.mean([np.mean(v) for v in S[m][n][q].values()]) for q in N]; a.plot(N, y, color=col, marker=mk, ms=5 if m == 'm' else 4.5, mec='white', mew=.7, lw=1.8 if m == 'm' else 1.3)
        a.set_xscale('log'); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xlim(4, 1.5e5); a.set_xticks([10, 100, 1000, 10000, 100000]); a.xaxis.set_major_formatter(p10); a.set_title(NAMES[n]); a.yaxis.set_major_locator(MaxNLocator(5)); a.yaxis.set_major_formatter(FuncFormatter(vn))
        lo = min(l.get_ydata().min() for l in a.lines[1:]); a.set_ylim(max(0, lo - .06 * (100 - lo)) if lo > 70 else 0, 100 + .06 * (100 - (lo if lo > 70 else 0)))
        if j >= len(NAMES) - c: a.set_xlabel('số mẫu mỗi cặp $N$')
        if j % c == 0: a.set_ylabel('phần thưởng, % của tối ưu')
    finish(f, os.path.join(OUT, 'KB21', 'hoc_tu_mau.png'), 'Học từ mẫu: phần thưởng của chính sách nhớ nợ và của các chính sách không nhớ', 'σ = 0,1, τ ở mức 50%. 100% là tối ưu của mọi chính sách. Trong ngoặc: số lần vi phạm ràng buộc khi N ≥ 100. Trục tung của mỗi ô khác nhau.',
           legend=[line(col, f'{t} ({vnN(vi[m][0])}/{vnN(vi[m][1])})', mk) for m, t, col, mk in M])


def factor():
    L, E, D = load('KB22', 'r_memoryless.json'), load('KB12', 'r_eps.json'), rows('KB22', 'r_memory.jsonl'); f, ax = plt.subplots(1, 2, figsize=(9.4, 3.9)); a, b = ax; n, N = np.array(L['n']).T
    a.plot(n, N, color=B, marker='o', ms=6, mec='white', mew=1); k = N[-1] / n[-1]; a.plot([40, 2048], [k * 40, k * 2048], color=SEC, lw=1, ls=(0, (6, 4))); label(a, 60, k * 60, 'tỷ lệ thuận với số lá', 8, -8)
    good = lambda r: r['gu'] >= r['tau'] - EPS and r['gr'] >= r['ots'] - EPS      # đạt cả hai yêu cầu của Định lý 6 mà không cần nới epsilon
    need = [min(q for q in sorted({r['N'] for r in D}) if all(good(r) for r in D if r['n'] == m and r['N'] >= q)) for m in n]; a.plot(n, need, color=R, marker='o', ms=6, mec='white', mew=1)
    a.set_xscale('log', base=2); a.set_yscale('log'); a.set_ylim(2, 5e4); a.set_xticks(n, [vnN(v) for v in n]); a.set_xlabel('số lá n (số trạng thái là 2n + 6)'); a.set_ylabel('số mẫu mỗi cặp cần có'); a.set_title('(a) Theo số trạng thái, σ = 1/16')
    label(a, 9, 2600, 'không nhớ: thuật toán được lợi thế tối đa', 0, 0); label(a, n[1], need[1], 'nhớ nợ: từ mức này mọi lần chạy đều đạt', 0, 10)
    e, M = np.array(L['eps']).T; q = np.array([[r['eps'], r['Nstar']] for r in E['rows']]).T; b.plot(e, M, color=B, marker='o', ms=6, mec='white', mew=1); b.plot(*q, color=Y, marker='s', ms=6, mec='white', mew=1)
    b.plot([.5, .125], [6000, 6000 * 16], color=SEC, lw=1, ls=(0, (6, 4))); b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(.56, .11); b.set_ylim(1e3, 3e5); b.xaxis.set_minor_formatter(NullFormatter()); b.set_xticks(e, [vn(v) for v in e]); b.minorticks_off()
    b.set_xlabel('độ lệch của các xác suất ẩn (nhỏ dần)'); b.set_title('(b) Theo độ lệch, 128 lá, σ = 1/16'); label(b, .21, 5600, 'cả hai yêu cầu của Định lý 6'); label(b, q[0, 1], q[1, 1], 'riêng bài toán chọn lá', 0, 14, ha='right'); label(b, .235, 21000, 'tỷ lệ với 1/ε²')
    for v in ax: v.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vnN(v)))
    finish(f, os.path.join(OUT, 'KB22', 'thua_so_S.png'), 'Số mẫu cần có trên họ bài toán khó của Định lý 6', 'Chính sách không nhớ cần số mẫu tăng theo số trạng thái; chính sách nhớ nợ thì không. Hai trục đều là thang log.')


def horizon():
    D = load('KB26', 'r_time.json'); C = [('queue_L5', 'Queue L=5'), ('crs', 'CRS'), ('garnet', 'Garnet 15×20 (MDP 0)'), ('machine', 'Bảo trì máy')]; f, ax = plt.subplots(1, 4, figsize=(9.4, 3.1), sharey=True); K = {0.: B, 30.: '#ee93b4', 100.: R, 300.: '#7d1238'}
    for a, (n, t) in zip(ax, C):
        for V, col in K.items():
            r = next(r for r in D if r['name'] == n and r['V'] == V and r['share'] == 0); y = r['tau'] - np.array(r['start']); q = y > 2e-4; a.plot(np.array(r['T'])[q], y[q], color=col, marker='s' if V == 0 else 'o', ms=5, mec='white', mew=.8, lw=1.5)
        a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(7, 5e4); a.set_ylim(2e-4, 1); a.set_title(t); a.set_xticks([10, 100, 1000, 10000]); a.xaxis.set_major_formatter(p10); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xlabel('số bước T'); a.yaxis.set_major_formatter(FuncFormatter(vn))
    ax[0].set_ylabel('mức hụt trung bình của u')
    finish(f, os.path.join(OUT, 'KB26', 'thoi_gian.png'), 'Ràng buộc còn hụt bao nhiêu sau T bước, trong trường hợp xấu nhất', 'Biết đúng mô hình, σ = 0,1. Tính chính xác trước đối thủ thấy cả trạng thái lẫn số nợ. Mức hụt dưới 0,0002 không vẽ.', legend=[
        line(B, 'một chính sách dừng', 's')] + [line(K[V], f'RCAP-M, V = {vn(V)}') for V in (30., 100., 300.)])


def tradeoff(N=10000):
    opt = best(); T = {}; sets = [('crs', 'CRS'), ('queue_L5', 'Queue L=5'), ('streaming', 'Streaming'), ('garnet_S15A20', 'Garnet 15×20')]; ok = lambda r: r['sigma'] == .1 and r['level'] == .5 and r['N'] == N
    use = {(r['name'], r['i'], r['k']) for r in rows('KB13', 'r_rnpg.jsonl') if ok(r)}; tau = {(r['name'], r['i']): r['tau'] for r in rows('KB21', 'r_memory.jsonl')}
    def add(m, r, v): T.setdefault((r['name'], m), []).append((max(0, tau[r['name'], r['i']] - v[1]), 100 * v[0] / opt[r['name'], r['i'], .1, .5]))
    for r in rows('KB13', 'r_rnpg.jsonl'):
        if ok(r):
            for m, v in r['res'].items(): add((m, r['lam']), r, v)
    pick = lambda q: [r for r in q if ok(r) and (r['name'], r['i'], r['k']) in use]
    for r in pick(rows('KB8', 'r_rnpg.jsonl')):                 # lam = 50 đã chạy ở KB8
        for m, v in r['res'].items(): add((m, 50.), r, v)
    for r in pick(rows('KB28', 'r_poc.jsonl') + rows('KB41', 'r_poc.jsonl')):
        if r['method'] == 'poc':
            for m, v in r['res'].items(): add((m, r['lam']), r, v)
    for r in pick(rows('KB7', 'r_bench.jsonl')): add('relaxed', r, r['res']['relaxed'])
    for r in pick(rows('KB9', 'r_tight.jsonl')): add('k', r, r['grid']['0.1'])
    for r in pick(rows('KB21', 'r_memory.jsonl')): add('m', r, (r['gr'], r['gu']))
    f, ax = plt.subplots(1, 4, figsize=(9.4, 3.4))
    for a, (n, t) in zip(ax, sets):
        g = lambda m: np.mean(T[n, m], 0)
        for m, c, mk, mfc in (('poc', Y, 'D', Y), ('poc-safe', Y, 'D', 'white'), ('rnpg', P, 'P', P), ('rnpg-safe', P, 'P', 'white')):
            q = np.array([g((m, l)) for l in (20., 50., 100., 200.)]).T; a.plot(*q, color=c, lw=1.2, zorder=2); a.plot(*q, ls='', marker=mk, ms=6 if mk == 'P' else 4.5, mfc=mfc, mec=c if mfc == 'white' else 'white', mew=1 if mfc == 'white' else .7, zorder=3)
            if m == 'rnpg' and n == 'crs': label(a, q[0, 0], q[1, 0], 'λ = 20', 0, 9, ha='center'); label(a, q[0, -1], q[1, -1], 'λ = 200', 2, 10, ha='center')
        for m, col, mk, mfc in (('relaxed', B, 's', B), ('k', A, '^', A), ('m', R, 'o', R)): a.plot(*g(m), ls='', marker=mk, ms=6.5 if m != 'm' else 8, mfc=mfc, mec=col if mfc == 'white' else 'white', mew=1.2 if mfc == 'white' else .9, zorder=4 + (m == 'm'), clip_on=False)
        a.set_title(t); a.set_xlabel('mức hụt trung bình'); a.set_xlim(0); a.xaxis.set_major_locator(MaxNLocator(4)); a.yaxis.set_major_locator(MaxNLocator(5)); [x.set_major_formatter(FuncFormatter(vn)) for x in (a.xaxis, a.yaxis)]
    ax[0].set_ylabel('phần thưởng, % của tối ưu')
    finish(f, os.path.join(OUT, 'KB28', 'danh_doi.png'), 'Phần thưởng và mức hụt của các phương pháp, khi đổi trọng số λ', f'σ = 0,1, τ ở mức 50%, N = {vnN(N)}. 100% là tối ưu của mọi chính sách; càng cao và càng sang trái càng tốt. Đường nối λ = 20, 50, 100, 200. Trục của mỗi ô khác nhau.', ncol=7, legend=[dot(R, 'RCAP-M'), dot(B, 'RCAP nới lỏng', 's', ms=6), dot(A, 'RCAP κ = 0,1', '^', ms=6.5), dot(P, 'RNPG', 'P', ms=6.5), dot(P, 'RNPG an toàn', 'P', ms=6, mfc='white'), dot(Y, 'thuật toán của [17]', 'D', ms=5.5), dot(Y, '[17], siết 2/λ', 'D', ms=5.5, mfc='white')])


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    F = dict(KB20=example, KB21=learn, KB22=factor, KB26=horizon, KB28=tradeoff)
    for k in sys.argv[1:] or F: F[k]()
