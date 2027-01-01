"""Vẽ kết quả của KB36 và KB38 (mục 8.21 và 8.23 của báo cáo).   python3 plots_wider.py [KB36] [KB38]
KB36/bien_the.png    phần thưởng của các cách an toàn trên biến thể của tám bộ
KB38/lien_tuc.png    phần thưởng chứng minh được trên không gian liên tục, theo số nút và số mẫu
Chỉ đọc kết quả đã có, không cần librc.so."""
from plots_memory import *
def variants():
    D = rows('KB36', 'r_variants.jsonl'); S = [n for n in NAMES if any(r['name'] == n for r in D)][::-1]; f, a = plt.subplots(figsize=(8.2, 4.2)); M = [('m', 'RCAP-M', R, 'o'), ('poc-safe', 'POC an toàn', O, 's'), ('rnpg-safe', 'RNPG an toàn', P, 'P')]
    for j, n in enumerate(S):
        X = [r for r in D if r['name'] == n and r['gu'] >= r['tau'] - EPS and all(r['res'][m][1] >= r['tau'] - EPS for m in ('rnpg-safe', 'poc-safe'))]; o = sum(r['opt'] for r in X); v = {m: 100 * sum(r['gr'] if m == 'm' else r['res'][m][0] for r in X) / o for m, *_ in M}
        a.plot([min(v.values()), max(v.values())], [j, j], color='#d9d9d6', lw=2, zorder=1)
        for (m, _, col, mk), dy in zip(M, (0, .13, -.13)): a.plot(v[m], j + dy, mk, color=col, ms=7.5, mec='white', mew=1, zorder=3, clip_on=False)
        label(a, v['m'], j, vn(round(v['m'], 1)) + '%', 8)
    a.set_yticks(range(len(S)), [NAMES[n] for n in S]); a.set_xlim(0, 104); a.set_ylim(-.6, len(S) - .4); a.set_xlabel('phần thưởng, % tối ưu của mọi chính sách'); a.grid(axis='y', visible=False)
    finish(f, os.path.join(OUT, 'KB36', 'bien_the.png'), 'Biến thể ngẫu nhiên của tám bộ chỉ có một MDP', 'Mỗi điểm là tổng phần thưởng chia cho tổng tối ưu, trên các bài mà cả ba cách cùng giữ được ràng buộc.', legend=[line(c, t, k) for _, t, c, k in M])
def continuous():
    D = [r for r in rows('KB38', 'r_continuous.jsonl') if r['V'] == 300]; f, ax = plt.subplots(1, 2, figsize=(9, 3.9)); C = [(0, 'biết đúng mô hình', B, 'o'), (10000, 'N = 10.000', R, 's'), (1000, 'N = 1.000', O, '^')]
    for a, (n, t) in zip(ax, (('ho', 'Hồ chứa (1 chiều)'), ('may', 'Hai máy (2 chiều)'))):
        for N, _, col, mk in C:
            K = sorted({r['knots'] for r in D if r['name'] == n and r['N'] == N}); Y = [[100 * r['rho'] / r['ub'] for r in D if (r['name'], r['N'], r['knots']) == (n, N, k)] for k in K]; ok = [all(r['safe'] for r in D if (r['name'], r['N'], r['knots']) == (n, N, k)) for k in K]
            a.plot([k for k, o in zip(K, ok) if o], [np.mean(y) for y, o in zip(Y, ok) if o], color=col, marker=mk, ms=6, mec='white', mew=.8, zorder=3)
        a.set_xscale('log'); K = sorted({r['knots'] for r in D if r['name'] == n}); a.set_xticks(K, [vnN(k) for k in K]); a.xaxis.set_minor_formatter(NullFormatter()); a.set_ylim(60, 101); a.set_title(t); a.set_xlabel('số nút của hàm giá trị'); a.yaxis.set_major_formatter(FuncFormatter(vn))
    ax[0].set_ylabel('phần thưởng ít nhất, % cận trên')
    finish(f, os.path.join(OUT, 'KB38', 'lien_tuc.png'), 'Không gian trạng thái liên tục: phần thưởng chứng minh được', 'Cận dưới của phần thưởng xấu nhất chia cho cận trên của tối ưu, đúng cho mọi trạng thái. V = 300. Thiếu điểm: chưa chứng minh được ràng buộc ở mọi lần chạy.', legend=[line(c, t, k) for _, t, c, k in C])
if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    F = dict(KB36=variants, KB38=continuous)
    for k in sys.argv[1:] or F: F[k]()
