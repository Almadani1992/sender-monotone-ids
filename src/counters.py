"""Window counters with the semantics of the switch program (Section IV-B of the paper):
a flow is counted once in every epoch in which it sends a packet, and its counter inputs are the running
maximum of the values read at its packets. From flow records we take a flow's packets in an epoch to start
at its start time (first epoch) or at the epoch start (later epochs) and to end at min(flow end, epoch end),
so the maximum is the value read at that last time in each epoch.

exact=True: per-address counts and exact distinct counts (flow-record experiments).
exact=False: hashed cells and 64-bit bitmaps, as in the P4 program (data-plane experiment)."""
import numpy as np

EPOCH_SHIFT = 26


def _cell(x):
    x = np.asarray(x, np.uint64) & 0xFFFFFFFF
    return ((x ^ (x >> 14) ^ (x >> 28)) & ((1 << 14) - 1)).astype(np.int64)


def _bit6(y):
    y = np.asarray(y, np.uint64) & 0xFFFFFFFF
    return ((y ^ (y >> 6) ^ (y >> 12) ^ (y >> 18) ^ (y >> 24) ^ (y >> 30)) & 63).astype(np.int64)


def _events(ts, te):
    """Per flow and epoch overlapped: (flow index, epoch, insert time, query time)."""
    es, ee = ts >> EPOCH_SHIFT, te >> EPOCH_SHIFT
    k = (ee - es + 1).astype(np.int64)
    f = np.repeat(np.arange(len(ts)), k)
    off = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
    ep = es[f] + off
    t_ins = np.where(off == 0, ts[f], ep << EPOCH_SHIFT)
    t_q = np.minimum(te[f], ((ep + 1) << EPOCH_SHIFT) - 1)
    return f, ep, t_ins, t_q


def _count(g, t_ins, t_q, vals=None):
    """For every event: number of inserts (or distinct vals among inserts) in its group with time <= its query."""
    o = np.lexsort((t_ins, g)); gs, ts_ = g[o], t_ins[o]
    if vals is None:
        flag = np.ones(len(o), np.int64)
    else:
        vs = vals[o]
        # first occurrence of (group, value) in time order
        o2 = np.lexsort((ts_, vs, gs))
        first = np.ones(len(o2), bool)
        first[1:] = (gs[o2][1:] != gs[o2][:-1]) | (vs[o2][1:] != vs[o2][:-1])
        flag = np.zeros(len(o), np.int64); flag[o2] = first
    cs = np.concatenate([[0], np.cumsum(flag)])
    # composite keys: group-major, time-minor (times relative to the epoch fit in 27 bits)
    key_ins = gs * (1 << 27) + (ts_ & ((1 << 27) - 1))
    key_q = g * (1 << 27) + (t_q & ((1 << 27) - 1))
    hi = np.searchsorted(key_ins, key_q, side='right')
    lo = np.searchsorted(key_ins, g * (1 << 27), side='left')
    return cs[hi] - cs[lo]


def _counters_chunk(ts, te, src, dst, dport, exact, E0, E1, idx):
    es, ee = ts >> EPOCH_SHIFT, te >> EPOCH_SHIFT
    lo_e, hi_e = np.maximum(es, E0), np.minimum(ee, E1 - 1)
    k = np.maximum(hi_e - lo_e + 1, 0).astype(np.int64)
    f = np.repeat(np.arange(len(ts)), k)
    off = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
    ep = lo_e[f] + off
    t_ins = np.where(ep == es[f], ts[f], ep << EPOCH_SHIFT)
    t_q = np.minimum(te[f], ((ep + 1) << EPOCH_SHIFT) - 1)
    ks, kd = (src[f], dst[f]) if exact else (_cell(src[f]), _cell(dst[f]))
    vd, vp, vs = (dst[f], dport[f], src[f]) if exact else (_bit6(dst[f]), _bit6(dport[f]), _bit6(src[f]))
    _, gs = np.unique(ks * (1 << 24) + (ep & ((1 << 24) - 1)), return_inverse=True)
    _, gd = np.unique(kd * (1 << 24) + (ep & ((1 << 24) - 1)), return_inverse=True)
    del ks, kd
    ti, tq = t_ins - (ep << EPOCH_SHIFT), t_q - (ep << EPOCH_SHIFT)
    del t_ins, t_q
    res = {}
    for name, g, v in (('SRC_FLOWS_W', gs, None), ('SRC_DST_HOSTS_W', gs, vd), ('SRC_DST_PORTS_W', gs, vp),
                       ('DST_SRC_HOSTS_W', gd, vs), ('DST_FLOWS_W', gd, None)):
        c = _count(g.astype(np.int64), ti, tq, v)
        m = np.zeros(len(ts), np.int64)
        np.maximum.at(m, f, c)
        res[name] = m
    return res


def counters(t_start_ms, dur_ms, src, dst, dport, proto, exact=True, chunk_flows=2_000_000):
    """Flows must be sorted by start time. Epochs are independent, so the work is split into epoch ranges."""
    ts = (np.asarray(t_start_ms, np.int64) * 1000)
    te = ts + np.maximum(np.asarray(dur_ms, np.float64), 0).astype(np.int64) * 1000
    src = np.asarray(src, np.int64); dst = np.asarray(dst, np.int64)
    dport = np.where(np.isin(np.asarray(proto), (6, 17)), np.asarray(dport, np.int64), 0)
    n = len(ts)
    out = {k: np.zeros(n, np.float32) for k in ('SRC_FLOWS_W', 'SRC_DST_HOSTS_W', 'SRC_DST_PORTS_W',
                                                 'DST_SRC_HOSTS_W', 'DST_FLOWS_W')}
    es = ts >> EPOCH_SHIFT
    if n and np.any(np.diff(ts) < 0):
        raise ValueError('flows must be sorted by start time')
    ee_max = np.maximum.accumulate(te >> EPOCH_SHIFT) if n else te
    start = 0
    while start < n:
        stop = min(n, start + chunk_flows)
        E0 = int(es[start]); E1 = int(es[stop - 1]) + 1 if stop < n else int((te >> EPOCH_SHIFT).max()) + 1
        if stop < n:
            stop = int(np.searchsorted(es, E1, side='left'))       # whole epochs only
        # flows overlapping [E0, E1): start before E1 and end at or after E0
        first = int(np.searchsorted(ee_max, E0, side='left'))
        idx = np.arange(first, stop)
        idx = idx[(te[idx] >> EPOCH_SHIFT) >= E0]
        r = _counters_chunk(ts[idx], te[idx], src[idx], dst[idx], dport[idx], exact, E0, E1, idx)
        for k, v in r.items():
            np.maximum.at(out[k], idx, v.astype(np.float32))
        start = stop
    return out
