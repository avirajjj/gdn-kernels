import types

import torch
import triton
import triton.language as tl

from fast_backbone import FastBackbone

try:
    from triton.runtime.errors import OutOfResources as _OutOfResources
except ImportError:
    _OutOfResources = RuntimeError


def _pick_setting(cands, launch, reps=3):
    best, best_ms = None, float("inf")
    for cand in cands:
        try:
            launch(cand)
        except _OutOfResources:
            continue
        if best is None and not torch.cuda.is_available():
            return cand
        times = []
        for _ in range(reps):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            launch(cand)
            e1.record()
            e1.synchronize()
            times.append(e0.elapsed_time(e1))
        ms = sorted(times)[len(times) // 2]
        if ms < best_ms:
            best, best_ms = cand, ms
    if best is None:
        raise RuntimeError("no launch setting fits this GPU")
    return best


def _can_time(t):
    return t.is_cuda and not torch.cuda.is_current_stream_capturing()


@triton.jit
def _gated_rmsnorm_kernel(x_ptr, z_ptr, w_ptr, y_ptr, N, eps, D: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, D)
    mask = (rows < N)[:, None]
    offs = rows[:, None] * D + cols[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols).to(tl.float32)
    inv_rms = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)
    y = x * inv_rms[:, None] * w[None, :] * (z * tl.sigmoid(z))
    tl.store(y_ptr + offs, y.to(tl.bfloat16), mask=mask)


RMSNORM_CONFIGS = [(16, 4), (8, 4), (32, 4), (32, 8), (64, 8)]
_rmsnorm_cfg = {}


def gated_rmsnorm(x, z, weight, eps):
    N, D = x.shape
    y = torch.empty_like(x)

    def launch(cfg):
        _gated_rmsnorm_kernel[(triton.cdiv(N, cfg[0]),)](x, z, weight, y, N, eps, D=D, BLOCK_N=cfg[0],
                                                          num_warps=cfg[1])
    key = (x.device, triton.next_power_of_2(N))
    cfg = _rmsnorm_cfg.get(key)
    if cfg is None and _can_time(x):
        cfg = _rmsnorm_cfg[key] = _pick_setting(RMSNORM_CONFIGS, launch)
    launch(cfg or RMSNORM_CONFIGS[0])
    return y


@triton.jit
def _conv1d_decode_kernel(x_ptr, state_ptr, w_ptr, y_ptr, C, K: tl.constexpr, BLOCK_C: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    j = tl.arange(0, K)
    cmask = c < C
    m2 = cmask[:, None]
    srow = state_ptr + b * C * K + c[:, None] * K
    shifted = tl.load(srow + j[None, :] + 1, mask=m2 & (j[None, :] < K - 1), other=0.0)
    x = tl.load(x_ptr + b * C + c, mask=cmask, other=0.0)
    new = tl.where(j[None, :] == K - 1, x[:, None], shifted)
    tl.store(srow + j[None, :], new, mask=m2)
    w = tl.load(w_ptr + c[:, None] * K + j[None, :], mask=m2, other=0.0)
    acc = tl.sum(new.to(tl.float32) * w.to(tl.float32), axis=1)
    y = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b * C + c, y.to(tl.bfloat16), mask=cmask)


def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    K = weight.shape[1]
    y = torch.empty_like(x)
    BLOCK_C = 512
    _conv1d_decode_kernel[(B, triton.cdiv(C, BLOCK_C))](x, conv_state, weight, y, C, K=K, BLOCK_C=BLOCK_C,
                                                         num_warps=4)
    return y


@triton.jit
def _conv1d_prefill_kernel(x_ptr, w_ptr, y_ptr, T, C, K: tl.constexpr, BLOCK_T: tl.constexpr,
                           BLOCK_C: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = c < C
    base = b * T * C
    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(K):
        ts = t - (K - 1) + j
        m = ((ts >= 0) & (ts < T))[:, None] & cmask[None, :]
        xv = tl.load(x_ptr + base + ts.to(tl.int64)[:, None] * C + c[None, :], mask=m, other=0.0)
        wv = tl.load(w_ptr + c * K + j, mask=cmask, other=0.0)
        acc += xv.to(tl.float32) * wv.to(tl.float32)[None, :]
    y = acc * tl.sigmoid(acc)
    om = (t < T)[:, None] & cmask[None, :]
    tl.store(y_ptr + base + t.to(tl.int64)[:, None] * C + c[None, :], y.to(tl.bfloat16), mask=om)


def conv1d_prefill(x, weight):
    B, T, C = x.shape
    K = weight.shape[1]
    y = torch.empty_like(x)
    BLOCK_T, BLOCK_C = 32, 128
    grid = (B, triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))
    _conv1d_prefill_kernel[grid](x, weight, y, T, C, K=K, BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, num_warps=4)
    n = min(T, K)
    conv_state = x.new_zeros(B, C, K)
    conv_state[:, :, K - n:] = x[:, T - n:, :].transpose(1, 2)
    return y, conv_state


GDN_PREC = "tf32"
GDN_CONFIGS = [(64, 2, 64), (64, 1, 64), (64, 1, 32), (32, 2, 32), (32, 1, 32), (32, 1, 64), (16, 1, 32),
               (32, 1, 16), (64, 1, 16)]
_gdn_cfg = {}


@triton.jit
def _tri_inv(A, i, BT: tl.constexpr):
    eye = tl.where(i[:, None] == i[None, :], 1.0, 0.0)
    A8 = tl.where((i[:, None] // 8) == (i[None, :] // 8), A, 0.0)
    P = tl.dot(A8, A8, input_precision="ieee")
    X = tl.dot(eye - A8, eye + P, input_precision="ieee")
    P = tl.dot(P, P, input_precision="ieee")
    X = tl.dot(X, eye + P, input_precision="ieee")
    for lvl in tl.static_range(3):
        if BT > (8 << lvl):
            s = 8 << lvl
            O = tl.where(((i[:, None] // (2 * s)) == (i[None, :] // (2 * s))) & ((i[:, None] // s) != (i[None, :] // s)),
                         A, 0.0)
            X = X - tl.dot(X, tl.dot(O, X, input_precision="ieee"), input_precision="ieee")
    return X


@triton.jit
def _gdn_chunk_prep(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, w_ptr, u_ptr, qd_ptr, kd_ptr, attn_ptr, gl_ptr, T, NT,
                    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, PREC: tl.constexpr):
    c = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    bi = bh // H
    h = bh % H
    i = tl.arange(0, BT)
    t = c * BT + i
    tm = t < T
    d = tl.arange(0, D)
    row = qkv_ptr + (bi * T + t.to(tl.int64))[:, None] * (3 * H * D)
    q = tl.load(row + h * D + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    k = tl.load(row + H * D + h * D + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    v = tl.load(row + 2 * H * D + h * D + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None] * (1.0 / tl.sqrt(D * 1.0))
    k = k / tl.sqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]
    hoff = (bi * T + t.to(tl.int64)) * H + h
    x = tl.load(a_ptr + hoff, mask=tm, other=0.0).to(tl.float32) + tl.load(dtb_ptr + h)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
    g = tl.where(tm, -tl.exp(tl.load(alog_ptr + h)) * softplus, 0.0)
    beta = tl.where(tm, tl.sigmoid(tl.load(b_ptr + hoff, mask=tm, other=0.0).to(tl.float32)), 0.0)
    gc = tl.cumsum(g, axis=0)
    lower = i[:, None] >= i[None, :]
    diff = tl.where(lower, gc[:, None] - gc[None, :], 0.0)
    decay = tl.where(lower, tl.exp(diff), 0.0)
    kb = k * beta[:, None]
    A = tl.dot(kb, tl.trans(k), input_precision=PREC) * decay
    A = tl.where(i[:, None] > i[None, :], A, 0.0)
    attn = tl.dot(q, tl.trans(k), input_precision=PREC) * decay
    Tinv = _tri_inv(A, i, BT)
    egc = tl.exp(gc)
    u = tl.dot(Tinv, v * beta[:, None], input_precision=PREC)
    w = tl.dot(Tinv, kb * egc[:, None], input_precision=PREC)
    gl = tl.sum(tl.where(i == BT - 1, gc, 0.0), axis=0)
    qd = q * egc[:, None]
    kd = k * tl.exp(gl - gc)[:, None]
    blk = (bh * NT + c) * BT
    offs = (blk + i)[:, None] * D + d[None, :]
    tl.store(w_ptr + offs, w.to(w_ptr.dtype.element_ty))
    tl.store(u_ptr + offs, u)
    tl.store(qd_ptr + offs, qd.to(qd_ptr.dtype.element_ty))
    tl.store(kd_ptr + offs, kd.to(kd_ptr.dtype.element_ty))
    tl.store(attn_ptr + (blk + i)[:, None] * BT + i[None, :], attn.to(attn_ptr.dtype.element_ty))
    tl.store(gl_ptr + bh * NT + c, gl)


@triton.jit
def _gdn_chunk_scan(w_ptr, u_ptr, qd_ptr, kd_ptr, attn_ptr, gl_ptr, o_ptr, s_ptr, T, NT,
                    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, PREC: tl.constexpr):
    bh = tl.program_id(0).to(tl.int64)
    bi = bh // H
    h = bh % H
    vcol = tl.program_id(1) * BV + tl.arange(0, BV)
    i = tl.arange(0, BT)
    d = tl.arange(0, D)
    S = tl.zeros([D, BV], dtype=tl.float32)
    for c in range(NT):
        blk = (bh * NT + c) * BT
        rows = (blk + i)[:, None] * D
        w = tl.load(w_ptr + rows + d[None, :]).to(tl.float32)
        qd = tl.load(qd_ptr + rows + d[None, :]).to(tl.float32)
        kd = tl.load(kd_ptr + rows + d[None, :]).to(tl.float32)
        u = tl.load(u_ptr + rows + vcol[None, :])
        attn = tl.load(attn_ptr + (blk + i)[:, None] * BT + i[None, :]).to(tl.float32)
        gl = tl.load(gl_ptr + bh * NT + c)
        vn = u - tl.dot(w, S, input_precision=PREC)
        o = tl.dot(qd, S, input_precision=PREC) + tl.dot(attn, vn, input_precision=PREC)
        t = c * BT + i
        optr = o_ptr + ((bi * T + t.to(tl.int64)) * H + h)[:, None] * D + vcol[None, :]
        tl.store(optr, o.to(tl.bfloat16), mask=(t < T)[:, None])
        S = S * tl.exp(gl) + tl.dot(tl.trans(kd), vn, input_precision=PREC)
    tl.store(s_ptr + bh * D * D + d[:, None] * D + vcol[None, :], S)


GDN_FUSED_CONFIGS = [("fused", 16, 64, 4), ("fused", 16, 128, 8), ("fused", 32, 128, 8), ("fused", 32, 64, 4)]


@triton.jit
def _gdn_fused(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, o_ptr, s_ptr, T, NT,
               H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, PREC: tl.constexpr):
    bh = tl.program_id(0).to(tl.int64)
    bi = bh // H
    h = bh % H
    vcol = tl.program_id(1) * BV + tl.arange(0, BV)
    i = tl.arange(0, BT)
    d = tl.arange(0, D)
    lower = i[:, None] >= i[None, :]
    strict = i[:, None] > i[None, :]
    neg_a = -tl.exp(tl.load(alog_ptr + h))
    dtb = tl.load(dtb_ptr + h)
    S = tl.zeros([D, BV], dtype=tl.float32)
    for c in range(NT):
        t = c * BT + i
        tm = t < T
        row = qkv_ptr + (bi * T + t.to(tl.int64))[:, None] * (3 * H * D)
        q = tl.load(row + h * D + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        k = tl.load(row + H * D + h * D + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        v = tl.load(row + 2 * H * D + h * D + vcol[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None] * (1.0 / tl.sqrt(D * 1.0))
        k = k / tl.sqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]
        hoff = (bi * T + t.to(tl.int64)) * H + h
        x = tl.load(a_ptr + hoff, mask=tm, other=0.0).to(tl.float32) + dtb
        softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
        g = tl.where(tm, neg_a * softplus, 0.0)
        beta = tl.where(tm, tl.sigmoid(tl.load(b_ptr + hoff, mask=tm, other=0.0).to(tl.float32)), 0.0)
        gc = tl.cumsum(g, axis=0)
        decay = tl.where(lower, tl.exp(tl.where(lower, gc[:, None] - gc[None, :], 0.0)), 0.0)
        kb = k * beta[:, None]
        A = tl.where(strict, tl.dot(kb, tl.trans(k), input_precision=PREC) * decay, 0.0)
        attn = tl.dot(q, tl.trans(k), input_precision=PREC) * decay
        Tinv = _tri_inv(A, i, BT)
        egc = tl.exp(gc)
        u = tl.dot(Tinv, v * beta[:, None], input_precision=PREC)
        w = tl.dot(Tinv, kb * egc[:, None], input_precision=PREC)
        gl = tl.sum(tl.where(i == BT - 1, gc, 0.0), axis=0)
        qd = q * egc[:, None]
        kd = k * tl.exp(gl - gc)[:, None]
        vn = u - tl.dot(w, S, input_precision=PREC)
        o = tl.dot(qd, S, input_precision=PREC) + tl.dot(attn, vn, input_precision=PREC)
        optr = o_ptr + ((bi * T + t.to(tl.int64)) * H + h)[:, None] * D + vcol[None, :]
        tl.store(optr, o.to(tl.bfloat16), mask=tm[:, None])
        S = S * tl.exp(gl) + tl.dot(tl.trans(kd), vn, input_precision=PREC)
    tl.store(s_ptr + bh * D * D + d[:, None] * D + vcol[None, :], S)


def _gdn_prefill_run(qkv, a, b, A_log, dt_bias, BT, stages, BV, events=None):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    BV = min(BV, D)
    NT = triton.cdiv(T, BT)
    dev = qkv.device
    f32 = dict(device=dev, dtype=torch.float32)
    sd = dict(device=dev, dtype=torch.bfloat16)
    w = torch.empty(B * H * NT * BT, D, **sd)
    u = torch.empty(B * H * NT * BT, D, **f32)
    qd = torch.empty_like(w)
    kd = torch.empty_like(w)
    attn = torch.empty(B * H * NT * BT, BT, **sd)
    gl = torch.empty(B * H * NT, **f32)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)] if events is not None else None
    if ev:
        ev[0].record()
    _gdn_chunk_prep[(NT, B * H)](qkv, a, b, A_log, dt_bias, w, u, qd, kd, attn, gl, T, NT,
                                 H=H, D=D, BT=BT, PREC=GDN_PREC, num_warps=8, num_stages=1)
    if ev:
        ev[1].record()
    o = torch.empty(B, T, H, D, device=dev, dtype=qkv.dtype)
    state = torch.empty(B, H, D, D, **f32)
    _gdn_chunk_scan[(B * H, D // BV)](w, u, qd, kd, attn, gl, o, state, T, NT,
                                      H=H, D=D, BT=BT, BV=BV, PREC=GDN_PREC, num_warps=4, num_stages=stages)
    if ev:
        ev[2].record()
        events.extend(ev)
    return o, state


def _gdn_fused_run(qkv, a, b, A_log, dt_bias, BT, BV, warps):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    BV = min(BV, D)
    o = torch.empty(B, T, H, D, device=qkv.device, dtype=qkv.dtype)
    state = torch.empty(B, H, D, D, device=qkv.device, dtype=torch.float32)
    _gdn_fused[(B * H, D // BV)](qkv, a, b, A_log, dt_bias, o, state, T, triton.cdiv(T, BT),
                                 H=H, D=D, BT=BT, BV=BV, PREC=GDN_PREC, num_warps=warps, num_stages=1)
    return o, state


def _gdn_run_cfg(qkv, a, b, A_log, dt_bias, cfg):
    if cfg[0] == "fused":
        return _gdn_fused_run(qkv, a, b, A_log, dt_bias, *cfg[1:])
    return _gdn_prefill_run(qkv, a, b, A_log, dt_bias, *cfg)


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    B, T = qkv.shape[0], qkv.shape[1]
    key = (qkv.device, "short") if T <= 64 else (qkv.device, triton.next_power_of_2(B), triton.next_power_of_2(T))
    cfg = _gdn_cfg.get(key)
    if cfg is None:
        if T <= 64 or not qkv.is_cuda:
            for cand in GDN_CONFIGS:
                try:
                    out = _gdn_run_cfg(qkv, a, b, A_log, dt_bias, cand)
                except _OutOfResources:
                    continue
                _gdn_cfg[key] = cand
                return out
            raise RuntimeError("no gdn_prefill setting fits this GPU's shared memory")
        cfg = _gdn_cfg[key] = _pick_setting(GDN_CONFIGS + GDN_FUSED_CONFIGS,
                                            lambda c: _gdn_run_cfg(qkv, a, b, A_log, dt_bias, c))
    return _gdn_run_cfg(qkv, a, b, A_log, dt_bias, cfg)


@triton.jit
def _gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, s_ptr, o_ptr,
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
    sp = s_ptr + bh * D * D + kd[:, None] * D + vcol[None, :]
    S = tl.load(sp) * tl.exp(g)
    kv = tl.sum(S * k[:, None], axis=0)
    S = S + k[:, None] * ((v - kv) * beta)[None, :]
    o = tl.sum(S * q[:, None], axis=0)
    tl.store(sp, S)
    tl.store(o_ptr + bh * D + vcol, o.to(tl.bfloat16))


DECODE_CONFIGS = [(32, 4), (16, 4), (16, 2), (32, 8), (64, 4), (64, 8)]
_decode_cfg = {}


def _gdn_decode_launch(qkv, a, b, A_log, dt_bias, state, o, cfg):
    B, H, D, _ = state.shape
    _gdn_decode_kernel[(B * H, D // cfg[0])](qkv, a, b, A_log, dt_bias, state, o, H=H, D=D, BLOCK_V=cfg[0],
                                             num_warps=cfg[1])


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    B, H, D, _ = state.shape
    o = torch.empty(B, H, D, device=qkv.device, dtype=qkv.dtype)
    key = (qkv.device, triton.next_power_of_2(B))
    cfg = _decode_cfg.get(key)
    if cfg is None and _can_time(qkv):
        scratch = state.clone()
        cfg = _decode_cfg[key] = _pick_setting(
            DECODE_CONFIGS, lambda c: _gdn_decode_launch(qkv, a, b, A_log, dt_bias, scratch, o, c))
        del scratch
    _gdn_decode_launch(qkv, a, b, A_log, dt_bias, state, o, cfg or (16 if B <= 4 else 32, 4))
    return o




class Backbone(FastBackbone):
    def __init__(self, weights, dims):
        kernels = types.SimpleNamespace(conv1d_prefill=conv1d_prefill, conv1d_decode=conv1d_decode,
                                        gdn_prefill=gdn_prefill, gdn_decode=gdn_decode, gated_rmsnorm=gated_rmsnorm)
        super().__init__(weights, dims, kernels)
