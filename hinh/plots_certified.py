"""Vẽ kết quả của các kịch bản KB29, KB31 và KB39 (mục 8.16-8.18 của báo cáo). Mỗi hình nằm trong thư mục của kịch bản tương ứng.

  python3 plots_certified.py              # cả ba hình
  python3 plots_certified.py KB39

KB29/chung_chi.png   tỷ lệ lần chạy được chứng nhận theo số mẫu
KB31/khong_nho.png   chính sách không nhớ: có chứng nhận so với các cách siết khác
KB39/moi_quang.png   phần thưởng còn lại khi mọi quãng T bước phải đạt ngưỡng: lá chắn của Định lý 29 và Sauté RL (số liệu ở KB40)
Chỉ đọc kết quả đã có, không cần librc.so.
"""
from plots_memory import *

def pct(a): a.xaxis.set_minor_formatter(NullFormatter()); a.yaxis.set_major_formatter(FuncFormatter(vn))
def certificate():
    new = defaultdict(list)
    for r in rows('KB29', 'r_certified.jsonl'): new[r['name'], r['N']].append(r['cert'])
    f, ax, c = grid(len(NAMES), sharey=True)
    for j, (a, n) in enumerate(zip(ax, NAMES)):
        N = sorted(q for m, q in new if m == n); a.plot(N, [100 * np.mean(new[n, q]) for q in N], color=R, marker='o', ms=5, mec='white', mew=.8, clip_on=False, zorder=3)
        a.set_xscale('log'); a.set_xlim(80, 1.3e5); a.set_xticks([100, 1000, 10000, 100000]); a.xaxis.set_major_formatter(p10); a.set_ylim(0, 104); a.set_title(NAMES[n]); pct(a)
        if j >= len(NAMES) - c: a.set_xlabel('số mẫu mỗi cặp $N$')
        if j % c == 0: a.set_ylabel('% lần chạy')
    finish(f, os.path.join(OUT, 'KB29', 'chung_chi.png'), 'Bao nhiêu lần chạy được chứng nhận là an toàn', 'Bộ chuẩn, σ = 0,1, τ ở mức 50%, xác suất sai δ = 0,1. Không lần chứng nhận nào sai.', legend=[line(R, 'chứng chỉ bằng hàm thế (Định lý 18)')])
def memoryless():
    from collections import defaultdict as dd
    ref = {}; q = lambda r: (r['name'], r['i'], r['N'], r['k']); T = {m: dd(lambda: dd(list)) for m in 'cskr'}; X = rows('KB31', 'r_mix.jsonl'); keys = {q(r) for r in X}; opt = best(); o = lambda r: opt[r['name'], r['i'], .1, .5]; ok = lambda r: r['sigma'] == .1 and r['level'] == .5 and q(r) in keys
    for r in X: T['c'][r['name']][r['N']].append(100 * r['gr'] / o(r))
    for r in rows('KB7', 'r_bench.jsonl'):
        if r['N'] and ok(r): T['s'][r['name']][r['N']].append(100 * r['res']['strict'][0] / o(r))
    for r in rows('KB9', 'r_tight.jsonl'):
        if ok(r): T['k'][r['name']][r['N']].append(100 * r['grid']['0.1'][0] / o(r))
    for r in rows('KB8', 'r_rnpg.jsonl'):
        if r['N'] and ok(r): T['r'][r['name']][r['N']].append(100 * r['res']['rnpg-safe'][0] / o(r))
    f, ax, c = grid(len(NAMES)); M = [('c', 'có chứng nhận (Định lý 20)', R, 'o'), ('s', 'siết theo độ trải (RCAP chặt)', B, 's'), ('k', 'siết 10% (κ = 0,1)', A, '^'), ('r', 'RNPG an toàn', P, 'P')]
    for j, (a, n) in enumerate(zip(ax, NAMES)):
        for m, _, col, mk in M[::-1]: N = sorted(T[m][n]); a.plot(N, [np.mean(T[m][n][v]) for v in N], color=col, marker=mk, ms=5, mec='white', mew=.8, lw=1.8 if m == 'c' else 1.3)
        a.set_xscale('log'); a.set_xlim(80, 1.3e4); a.set_xticks([100, 1000, 10000]); a.xaxis.set_major_formatter(p10); a.set_title(NAMES[n]); a.yaxis.set_major_locator(MaxNLocator(5)); pct(a)
        if j >= len(NAMES) - c: a.set_xlabel('số mẫu mỗi cặp $N$')
        if j % c == 0: a.set_ylabel('phần thưởng, % tối ưu')
    finish(f, os.path.join(OUT, 'KB31', 'khong_nho.png'), 'Chính sách không nhớ: phần thưởng của các cách giữ an toàn', 'Bộ chuẩn, σ = 0,1, τ ở mức 50%. 100% là tối ưu của mọi chính sách. Trục tung của mỗi ô khác nhau.', legend=[line(col, t, mk) for _, t, col, mk in M])
def shield():
    E, Q = rows('KB39', 'r_shield.jsonl'), rows('KB40', 'r_saute.jsonl'); S = [n for n in NAMES if n != 'taxi']; f, ax, c = grid(len(S), sharey=True); opt = {r['name']: r['opt'] for r in E if r['k'] == 0}
    for j, (a, n) in enumerate(zip(ax, S)):
        o = opt[n]; Ts = sorted({r['T'] for r in E if r['name'] == n})
        for m, col, mk in (('nominal', A, '^'), ('robust', B, 's')):
            y = sorted((r['T'], 100 * r['best']['gr'] / o) for r in Q if r['name'] == n and r['mode'] == m and r['best'])
            if y: a.plot(*zip(*y), color=col, marker=mk, ms=5, mec='white', mew=.8, zorder=3, clip_on=False)
        z = [(T, 100 * max(r[m]['gr'] for r in E if r['name'] == n and r['T'] == T for m in ('theorem', 'tuned') if m in r) / o) for T in Ts]; a.plot(*zip(*z), color=R, marker='o', ms=5, mec='white', mew=.8, zorder=4, clip_on=False)
        a.set_xscale('log'); a.set_xlim(70, 4.5e3); a.set_xticks([100, 1000]); a.xaxis.set_major_formatter(p10); a.set_ylim(0, 104); a.set_title(NAMES[n]); pct(a)
        if j >= len(S) - c: a.set_xlabel('độ dài quãng $T$')
        if j % c == 0: a.set_ylabel('phần thưởng, % tối ưu')
    finish(f, os.path.join(OUT, 'KB39', 'moi_quang.png'), 'Giữ ràng buộc trên mọi quãng T bước: lá chắn và Sauté RL', 'Biết đúng mô hình, σ = 0,1, τ ở mức 50%. 100% là tối ưu khi chỉ cần giữ về lâu dài. Không có điểm: không cấu hình nào đạt. Sauté chạy tới T = 1.000.', legend=[line(R, 'lá chắn (Định lý 29)'), line(B, 'Sauté, bền vững hóa', 's'), line(A, 'Sauté, gốc', '^')])

if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    F = dict(KB29=certificate, KB31=memoryless, KB39=shield)
    for k in sys.argv[1:] or F: F[k]()
