import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from gdnbench.model import Cache, Qwen35, rmsnorm_zc, rotate_half

USE_CUDA_GRAPH = True
MERGE_PROJ = "auto"
INT8_DECODE = True
W8_GROUP = 64
INT8_HEAD = True
HEAD_RECHECK = 16
STATE_BF16 = True


@triton.jit
def _lm_head_kernel(h_ptr, w_ptr, o_ptr, M, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    mm, nm = rm < M, rn < N
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(h_ptr + rm[:, None].to(tl.int64) * K + (k0 + rk)[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(w_ptr + rn[None, :].to(tl.int64) * K + (k0 + rk)[:, None], mask=nm[None, :], other=0.0)
        acc += tl.dot(a.to(tl.float32), b.to(tl.float32))
    tl.store(o_ptr + rm[:, None].to(tl.int64) * N + rn[None, :], acc, mask=mm[:, None] & nm[None, :])


def _lm_head(h, w):
    M, K = h.shape
    N = w.shape[0]
    out = torch.empty(M, N, device=h.device, dtype=torch.float32)
    BM = min(64, max(16, triton.next_power_of_2(M)))
    BN, BK = 128, 64
    _lm_head_kernel[(triton.cdiv(N, BN), triton.cdiv(M, BM))](h, w, out, M, N, K=K, BM=BM, BN=BN, BK=BK,
                                                              num_warps=4, num_stages=2)
    return out


@triton.jit
def _decode_attn_part(q_ptr, k_ptr, v_ptr, pos_ptr, m_ptr, l_ptr, acc_ptr, cap, split, n_split, scale,
                      NH: tl.constexpr, NKV: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, HD: tl.constexpr,
                      BN: tl.constexpr):
    bk = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1)
    b = bk // NKV
    kh = bk % NKV
    length = tl.load(pos_ptr) + 1
    g = tl.arange(0, GP)
    d = tl.arange(0, HD)
    gm = g < G
    q = tl.load(q_ptr + (b * NH + kh * G + g)[:, None] * HD + d[None, :], mask=gm[:, None], other=0.0)
    q = (q.to(tl.float32) * scale)
    m = tl.full([GP], float("-inf"), tl.float32)
    l = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, HD], tl.float32)
    start = sp * split
    end = tl.minimum(start + split, length)
    base = bk * cap * HD
    for n0 in range(start, end, BN):
        n = n0 + tl.arange(0, BN)
        nm = n < end
        k = tl.load(k_ptr + base + n[:, None] * HD + d[None, :], mask=nm[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base + n[:, None] * HD + d[None, :], mask=nm[:, None], other=0.0).to(tl.float32)
        s = tl.dot(q, tl.trans(k))
        s = tl.where(nm[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(s - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m = m_new
    out = (bk * n_split + sp) * GP + g
    tl.store(m_ptr + out, m)
    tl.store(l_ptr + out, l)
    tl.store(acc_ptr + out[:, None] * HD + d[None, :], acc)


@triton.jit
def _decode_attn_merge(m_ptr, l_ptr, acc_ptr, o_ptr, n_split, NH: tl.constexpr, NKV: tl.constexpr,
                       G: tl.constexpr, GP: tl.constexpr, HD: tl.constexpr, SP: tl.constexpr):
    bh = tl.program_id(0).to(tl.int64)
    b = bh // NH
    h = bh % NH
    bk = b * NKV + h // G
    g = h % G
    s = tl.arange(0, SP)
    sm = s < n_split
    idx = (bk * n_split + s) * GP + g
    m = tl.load(m_ptr + idx, mask=sm, other=float("-inf"))
    l = tl.load(l_ptr + idx, mask=sm, other=0.0)
    M = tl.max(m, axis=0)
    w = tl.where(sm & (m > float("-inf")), tl.exp(m - M), 0.0)
    d = tl.arange(0, HD)
    acc = tl.load(acc_ptr + idx[:, None] * HD + d[None, :], mask=sm[:, None], other=0.0)
    o = tl.sum(acc * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    tl.store(o_ptr + bh * HD + d, _to_bf16(o))


def _decode_attn(q, kc, vc, pos_i, scale, scratch):
    B, NH, HD = q.shape
    NKV, cap = kc.shape[1], kc.shape[2]
    G = NH // NKV
    GP = max(16, triton.next_power_of_2(G))
    BN = 32 if HD > 128 else 64
    key = (B, NH, NKV, cap, HD)
    if key not in scratch:
        n_split = max(1, min(triton.cdiv(128, B * NKV), triton.cdiv(cap, BN)))
        split = triton.cdiv(triton.cdiv(cap, n_split), BN) * BN
        n_split = triton.cdiv(cap, split)
        f32 = dict(device=q.device, dtype=torch.float32)
        scratch[key] = (split, n_split, torch.empty(B * NKV * n_split * GP, **f32),
                        torch.empty(B * NKV * n_split * GP, **f32), torch.empty(B * NKV * n_split * GP, HD, **f32))
    split, n_split, m, l, acc = scratch[key]
    _decode_attn_part[(B * NKV, n_split)](q, kc, vc, pos_i, m, l, acc, cap, split, n_split, scale,
                                          NH=NH, NKV=NKV, G=G, GP=GP, HD=HD, BN=BN, num_warps=4, num_stages=2)
    o = torch.empty(B, NH, HD, device=q.device, dtype=q.dtype)
    _decode_attn_merge[(B * NH,)](m, l, acc, o, n_split, NH=NH, NKV=NKV, G=G, GP=GP, HD=HD,
                                  SP=triton.next_power_of_2(n_split), num_warps=4)
    return o


@triton.jit
def _to_bf16(x):
    bits = x.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True).to(tl.bfloat16)


@triton.jit
def _add_rmsnorm_kernel(r_ptr, x_ptr, w_ptr, h_ptr, y_ptr, N, eps, D: tl.constexpr, BD: tl.constexpr,
                        BLOCK_N: tl.constexpr, HAS_ADD: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BD)
    mask = (rows < N)[:, None] & (cols < D)[None, :]
    offs = rows[:, None] * D + cols[None, :]
    h = tl.load(r_ptr + offs, mask=mask, other=0.0)
    if HAS_ADD:
        h = _to_bf16(h.to(tl.float32) + tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32))
        tl.store(h_ptr + offs, h, mask=mask)
    hf = h.to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(hf * hf, axis=1) / D + eps)
    w = tl.load(w_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, _to_bf16(hf * inv[:, None] * (1.0 + w[None, :])), mask=mask)


def _add_norm(r, x, w, eps):
    D = r.shape[-1]
    N = r.numel() // D
    BD = triton.next_power_of_2(D)
    BLOCK_N = max(1, 4096 // BD)
    h = torch.empty_like(r) if x is not None else r
    y = torch.empty_like(r)
    _add_rmsnorm_kernel[(triton.cdiv(N, BLOCK_N),)](r, x if x is not None else r, w, h, y, N, eps, D=D, BD=BD,
                                                    BLOCK_N=BLOCK_N, HAS_ADD=x is not None, num_warps=4)
    return h, y


@triton.jit
def _silu_mul_kernel(g_ptr, u_ptr, o_ptr, N, I, sg, su, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < I
    g = tl.load(g_ptr + row * sg + cols, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + row * su + cols, mask=m, other=0.0).to(tl.float32)
    s = _to_bf16(g / (1.0 + tl.exp(-g))).to(tl.float32)
    tl.store(o_ptr + row * I + cols, _to_bf16(s * u), mask=m)


def _silu_mul(g, u):
    I = g.shape[-1]
    g2, u2 = g.reshape(-1, I), u.reshape(-1, I)
    N = g2.shape[0]
    o = torch.empty(*g.shape, device=g.device, dtype=g.dtype)
    _silu_mul_kernel[(N, triton.cdiv(I, 1024))](g2, u2, o, N, I, g2.stride(0), u2.stride(0), BLOCK=1024, num_warps=4)
    return o


@triton.jit
def _w8_kernel(x_ptr, q_ptr, s_ptr, o_ptr, M, N, K: tl.constexpr, G: tl.constexpr, BM: tl.constexpr,
               BN: tl.constexpr, OUT_F32: tl.constexpr, BF16_DOT: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    rk = tl.arange(0, G)
    mm, nm = rm < M, rn < N
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for g in range(0, K // G):
        x = tl.load(x_ptr + rm[:, None].to(tl.int64) * K + g * G + rk[None, :], mask=mm[:, None], other=0.0)
        w = tl.load(q_ptr + rn[:, None].to(tl.int64) * K + g * G + rk[None, :], mask=nm[:, None], other=0)
        sc = tl.load(s_ptr + rn.to(tl.int64) * (K // G) + g, mask=nm, other=0.0)
        if BF16_DOT:
            acc += tl.dot(x, tl.trans(w.to(tl.bfloat16))) * sc[None, :]
        else:
            acc += tl.dot(x.to(tl.float32), tl.trans(w.to(tl.float32))) * sc[None, :]
    optr = o_ptr + rm[:, None].to(tl.int64) * N + rn[None, :]
    if OUT_F32:
        tl.store(optr, acc, mask=mm[:, None] & nm[None, :])
    else:
        tl.store(optr, _to_bf16(acc), mask=mm[:, None] & nm[None, :])


def _quantize_w8(W, group=128):
    N, K = W.shape
    G = next(g for g in (group, 128, 64, 32, 16) if g <= K and K % g == 0)
    q = torch.empty(N, K, device=W.device, dtype=torch.int8)
    scale = torch.empty(N, K // G, device=W.device, dtype=torch.float32)
    for r0 in range(0, N, 8192):
        Wg = W[r0:r0 + 8192].float().view(-1, K // G, G)
        sc = (Wg.abs().amax(-1) / 127.0).clamp_min(1e-12)
        q[r0:r0 + 8192] = torch.round(Wg / sc[..., None]).clamp_(-127, 127).to(torch.int8).view(-1, K)
        scale[r0:r0 + 8192] = sc
    return q, scale, G


_BF16_DOT = os.environ.get("TRITON_INTERPRET", "0") != "1"
_W8_CONFIGS = [(64, 32, 4, 3), (64, 64, 4, 3), (32, 32, 4, 3), (32, 64, 4, 3), (16, 32, 4, 3), (16, 64, 4, 3),
               (16, 16, 4, 3), (16, 128, 8, 3), (64, 128, 8, 3), (16, 32, 4, 4), (16, 64, 4, 4)]
_w8_cfg = {}


def _w8_linear(x, qw, out_f32=False):
    q, scale, G = qw
    N, K = q.shape
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    o = torch.empty(M, N, device=x.device, dtype=torch.float32 if out_f32 else x.dtype)
    bm_max = max(16, triton.next_power_of_2(M))
    cands = [c for c in _W8_CONFIGS if c[0] <= bm_max] or [(16, 32, 4, 3)]

    def launch(cfg):
        BM, BN, warps, stages = cfg
        _w8_kernel[(triton.cdiv(N, BN), triton.cdiv(M, BM))](x2, q, scale, o, M, N, K=K, G=G, BM=BM, BN=BN,
                                                              OUT_F32=out_f32, BF16_DOT=_BF16_DOT,
                                                              num_warps=warps, num_stages=stages)
    key = (x.device, N, K, bm_max)
    cfg = _w8_cfg.get(key)
    if cfg is None and x.is_cuda and not torch.cuda.is_current_stream_capturing():
        cfg = _w8_cfg[key] = _pick_w8(launch, cands)
    launch(cfg or cands[0])
    return o.view(*x.shape[:-1], N)


def _time_ms(fn, reps=3):
    fn()
    times = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); e1.synchronize()
        times.append(e0.elapsed_time(e1))
    return sorted(times)[len(times) // 2]


def _pick_w8(launch, cands):
    best, best_ms = None, float("inf")
    for cfg in cands:
        try:
            ms = _time_ms(lambda: launch(cfg))
        except Exception:
            continue
        if ms < best_ms:
            best, best_ms = cfg, ms
    return best


@triton.jit
def _mix32(h):
    h = ((h >> 16) ^ h) * 0x45D9F3B
    h = ((h >> 16) ^ h) * 0x45D9F3B
    return (h >> 16) ^ h


@triton.jit
def _gdn_decode16_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, s_ptr, o_ptr, pos_ptr, seed,
                         H: tl.constexpr, D: tl.constexpr, BLOCK_V: tl.constexpr):
    bh = tl.program_id(0).to(tl.int64)
    bi = bh // H
    h = bh % H
    vcol = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    kd = tl.arange(0, D)
    C = 3 * H * D
    row = qkv_ptr + bi * C
    q = tl.load(row + h * D + kd).to(tl.float32)
    k = tl.load(row + H * D + h * D + kd).to(tl.float32)
    v = tl.load(row + 2 * H * D + h * D + vcol).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(D * 1.0))
    k = k / tl.sqrt(tl.sum(k * k, axis=0) + 1e-6)
    x = tl.load(a_ptr + bh).to(tl.float32) + tl.load(dtb_ptr + h)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
    g = -tl.exp(tl.load(alog_ptr + h)) * softplus
    beta = tl.sigmoid(tl.load(b_ptr + bh).to(tl.float32))
    off = bh * D * D + kd[:, None] * D + vcol[None, :]
    S = tl.load(s_ptr + off).to(tl.float32) * tl.exp(g)
    kv = tl.sum(S * k[:, None], axis=0)
    S = S + k[:, None] * ((v - kv) * beta)[None, :]
    o = tl.sum(S * q[:, None], axis=0)
    step = tl.load(pos_ptr).to(tl.uint32)
    r = _mix32(off.to(tl.uint32) ^ _mix32(step * 0x27D4EB2D + seed))
    bits = S.to(tl.uint32, bitcast=True)
    bits = ((bits + (r & 0xFFFF)) >> 16) << 16
    tl.store(s_ptr + off, bits.to(tl.float32, bitcast=True).to(tl.bfloat16))
    tl.store(o_ptr + bh * D + vcol, o.to(tl.bfloat16))


_GDN16_CONFIGS = [(32, 4), (16, 4), (16, 2), (32, 8), (64, 4), (64, 8)]
_gdn16_cfg = {}


def _gdn_decode16(qkv, a, b, A_log, dt_bias, state, pos, seed):
    B, H, D, _ = state.shape
    o = torch.empty(B, H, D, device=qkv.device, dtype=qkv.dtype)

    def launch(cfg, st=state):
        _gdn_decode16_kernel[(B * H, D // cfg[0])](qkv, a, b, A_log, dt_bias, st, o, pos, seed, H=H, D=D,
                                                   BLOCK_V=cfg[0], num_warps=cfg[1])
    key = (qkv.device, triton.next_power_of_2(B))
    cfg = _gdn16_cfg.get(key)
    if cfg is None and qkv.is_cuda and not torch.cuda.is_current_stream_capturing():
        scratch = state.clone()
        cfg = _gdn16_cfg[key] = _pick_w8(lambda c: launch(c, scratch), _GDN16_CONFIGS)
        del scratch
    launch(cfg or (16 if B <= 4 else 32, 4))
    return o


class _CopyInto(dict):

    def __init__(self, buffers):
        super().__init__()
        self.buffers = buffers

    def __setitem__(self, i, value):
        self.buffers[i].copy_(value)

    def __getitem__(self, i):
        return self.buffers[i]


class FastBackbone:
    def __init__(self, weights, dims, kernels):
        self.m = Qwen35(weights, dims)
        self.k = kernels
        self.d = dims
        self.B = None
        self.cap = 0
        self.graph = None
        self._attn_scratch = {}
        self.w_in, self.w_gu = {}, {}
        global MERGE_PROJ
        if MERGE_PROJ == "auto":
            dev = self.m.device
            MERGE_PROJ = dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 12 * 2 ** 30
        if MERGE_PROJ:
            for i, Ly in enumerate(self.m.layers):
                keys = ("qkv", "z", "b", "a") if Ly["type"] == "linear_attention" else ("q", "k", "v")
                for name, ks in (("w_in", keys), ("w_gu", ("gate", "up"))):
                    merged = torch.cat([Ly[k] for k in ks], 0).contiguous()
                    getattr(self, name)[i] = merged
                    row = 0
                    for k in ks:
                        n = Ly[k].shape[0]
                        Ly[k] = merged[row:row + n]
                        row += n
            weights.clear()
        self.w8 = {}
        if INT8_DECODE:
            for i, Ly in enumerate(self.m.layers):
                ins = ("qkv", "z", "b", "a") if Ly["type"] == "linear_attention" else ("q", "k", "v")
                mats = {"in": [self.w_in[i]] if MERGE_PROJ else [Ly[k] for k in ins],
                        "gate_up": [self.w_gu[i]] if MERGE_PROJ else [Ly["gate"], Ly["up"]],
                        "out": [Ly["out"] if Ly["type"] == "linear_attention" else Ly["o"]],
                        "down": [Ly["down"]]}
                for Ws in mats.values():
                    for W in Ws:
                        self.w8[self._wkey(W)] = _quantize_w8(W, W8_GROUP)
        self.head8 = _quantize_w8(self.m.embed, 64) if INT8_HEAD else None
        self._head8_for = {}

    def _head(self, h, decode):
        if not (decode and self.head8 is not None):
            return _lm_head(h, self.m.embed)
        B = h.shape[0]
        use = self._head8_for.get(B)
        if use is None and h.is_cuda and not torch.cuda.is_current_stream_capturing():
            t8 = _time_ms(lambda: self._head8_logits(h))
            t16 = _time_ms(lambda: _lm_head(h, self.m.embed))
            use = self._head8_for[B] = t8 < t16
        return self._head8_logits(h) if use or use is None and not h.is_cuda else _lm_head(h, self.m.embed)

    def _head8_logits(self, h):
        logits = _w8_linear(h, self.head8, out_f32=True)
        idx = logits.topk(HEAD_RECHECK, dim=-1).indices
        rows = self.m.embed[idx].float()
        exact = (rows * h.float()[:, None, :]).sum(-1)
        return logits.scatter_(1, idx, exact)

    @staticmethod
    def _wkey(W):
        return (W.data_ptr(), tuple(W.shape))

    def _lin(self, x, W, decode):
        qw = self.w8.get(self._wkey(W)) if decode else None
        if qw is not None:
            return _w8_linear(x, qw)
        return F.linear(x, W)

    def _mlp(self, i, Ly, x, decode=False):
        if MERGE_PROJ:
            g, u = self._lin(x, self.w_gu[i], decode).split(Ly["gate"].shape[0], dim=-1)
        else:
            g, u = self._lin(x, Ly["gate"], decode), self._lin(x, Ly["up"], decode)
        return self._lin(_silu_mul(g, u), Ly["down"], decode)

    def _layers(self, h, mixer, last_rows, decode=False):
        m, d = self.m, self.d
        L = m.layers
        _, x = _add_norm(h, None, L[0]["in_norm"], d.eps)
        for i, Ly in enumerate(L):
            h, x = _add_norm(h, mixer(i, Ly, x), Ly["post_norm"], d.eps)
            out = self._mlp(i, Ly, x, decode)
            if i + 1 < len(L):
                h, x = _add_norm(h, out, L[i + 1]["in_norm"], d.eps)
        if last_rows:
            h, out = h[:, -1].contiguous(), out[:, -1].contiguous()
        return _add_norm(h, out, m.final_norm, d.eps)[1].reshape(h.shape[0], -1)

    def _alloc(self, B, max_len):
        d, dev, dt = self.d, self.m.device, self.m.dtype
        self.graph = self.graph_out = None
        self._attn_scratch = {}
        self.kc = self.vc = self.conv = self.ssm = None
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        cap = -(-max_len // 128) * 128
        self.B, self.cap = B, cap
        self.kc = {i: torch.zeros(B, d.n_kv_heads, cap, d.head_dim, device=dev, dtype=dt) for i in d.attn_layers}
        self.vc = {i: torch.zeros_like(self.kc[i]) for i in d.attn_layers}
        self.conv = {i: torch.zeros(B, d.conv_dim, d.conv_k, device=dev, dtype=dt) for i in d.gdn_layers}
        self.ssm = {i: torch.zeros(B, d.lin_heads, d.lin_dk, d.lin_dv, device=dev,
                                   dtype=torch.bfloat16 if STATE_BF16 else torch.float32)
                    for i in d.gdn_layers}
        self.ids = torch.zeros(B, 1, device=dev, dtype=torch.long)
        self.pos_f = torch.zeros(1, device=dev, dtype=torch.float)
        self.pos_i = torch.zeros(1, device=dev, dtype=torch.long)

    @torch.no_grad()
    def prefill(self, input_ids, max_len):
        B, T = input_ids.shape
        if B != self.B or max_len > self.cap:
            self._alloc(B, max_len)
        cache = Cache(batch=B, max_len=self.cap, k=self.kc, v=self.vc,
                      conv=_CopyInto(self.conv), ssm=_CopyInto(self.ssm))
        logits = self._prefill_forward(input_ids, cache)
        self.length = T
        return logits

    def _prefill_forward(self, ids, cache):
        m = self.m
        T = ids.shape[1]
        h = F.embedding(ids, m.embed)
        pos = torch.arange(0, T, device=m.device, dtype=torch.float)
        freqs = pos[:, None] * m.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(m.dtype), emb.sin().to(m.dtype)
        def mixer(i, Ly, x):
            return m._gdn(i, Ly, x, cache, self.k, False) if Ly["type"] == "linear_attention" else \
                m._attn(i, Ly, x, cache, cos, sin, 0, False)
        h = self._layers(h, mixer, last_rows=True)
        return _lm_head(h, m.embed)

    @torch.no_grad()
    def decode(self, input_ids):
        L = self.length
        self.ids.copy_(input_ids.view(-1, 1))
        self.pos_f.fill_(float(L))
        self.pos_i.fill_(L)
        self.length = L + 1
        if not (USE_CUDA_GRAPH and self.ids.is_cuda):
            return self._step()
        if self.graph is None:
            if getattr(self, "_warm", None) != (self.B, self.cap):
                self._warm = (self.B, self.cap)
                return self._step()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.graph_out = self._step()
            self.graph = g
        self.graph.replay()
        return self.graph_out.clone()

    def _step(self):
        m, d, kern = self.m, self.d, self.k
        B = self.B
        h = F.embedding(self.ids, m.embed)
        freqs = self.pos_f[:, None] * m.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(m.dtype), emb.sin().to(m.dtype)
        def mixer(i, Ly, x):
            if Ly["type"] != "linear_attention":
                return self._attn(i, Ly, x, cos, sin)
            if MERGE_PROJ:
                nq, nz, nh = Ly["qkv"].shape[0], Ly["z"].shape[0], Ly["b"].shape[0]
                qkv, z, b, a = self._lin(x[:, 0], self.w_in[i], True).split((nq, nz, nh, nh), dim=-1)
                qkv, z, b, a = qkv.contiguous(), z.contiguous(), b.contiguous(), a.contiguous()
            else:
                qkv = self._lin(x, Ly["qkv"], True)[:, 0].contiguous()
                z = self._lin(x, Ly["z"], True)
                b = self._lin(x, Ly["b"], True)[:, 0].contiguous()
                a = self._lin(x, Ly["a"], True)[:, 0].contiguous()
            q1 = kern.conv1d_decode(qkv, self.conv[i], Ly["conv_w"])
            if STATE_BF16:
                o = _gdn_decode16(q1, a, b, Ly["A_log"], Ly["dt_bias"], self.ssm[i], self.pos_i,
                                  (i * 0x165667B1) & 0x7FFFFFFF)
            else:
                o = kern.gdn_decode(q1, a, b, Ly["A_log"], Ly["dt_bias"], self.ssm[i])
            y = kern.gated_rmsnorm(o.reshape(-1, d.lin_dv), z.reshape(-1, d.lin_dv), Ly["norm_w"], d.eps)
            return self._lin(y.reshape(B, 1, -1), Ly["out"], True)
        h = self._layers(h, mixer, last_rows=True, decode=True)
        return self._head(h, decode=True)

    def _attn(self, i, Ly, x, cos, sin):
        d = self.d
        B = x.shape[0]
        if MERGE_PROJ:
            qp, kp, vp = self._lin(x, self.w_in[i], True).split(
                (Ly["q"].shape[0], Ly["k"].shape[0], Ly["v"].shape[0]), -1)
        else:
            qp, kp, vp = self._lin(x, Ly["q"], True), self._lin(x, Ly["k"], True), self._lin(x, Ly["v"], True)
        qg = qp.reshape(B, 1, d.n_heads, 2 * d.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(B, 1, -1)
        q = rmsnorm_zc(q, Ly["q_norm"], d.eps).transpose(1, 2)
        k = rmsnorm_zc(kp.reshape(B, 1, d.n_kv_heads, d.head_dim), Ly["k_norm"], d.eps).transpose(1, 2)
        v = vp.reshape(B, 1, d.n_kv_heads, d.head_dim).transpose(1, 2)
        rd = d.rotary_dim
        c, s = cos[None, None], sin[None, None]
        q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
        k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
        self.kc[i].index_copy_(2, self.pos_i, k)
        self.vc[i].index_copy_(2, self.pos_i, v)
        out = _decode_attn(q[:, :, 0].contiguous(), self.kc[i], self.vc[i], self.pos_i, d.head_dim ** -0.5,
                           self._attn_scratch).reshape(B, 1, -1)
        out = out * torch.sigmoid(gate)
        return self._lin(out, Ly["o"], True)
