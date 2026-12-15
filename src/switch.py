"""Data-plane prototype (bmv2, v1model).

* switch_features(df): the 14 quantities exactly as the switch keeps them, computed from flow records
  (hashed per-source/per-destination arrays, 2^26-us tumbling epochs, 64-bit bitmaps for distinct counts).
* gen_p4(n_trees): the P4-16 program (per-flow registers, window counters, one range-match table per tree).
* compile_model(model): table entries with integer ranges and fixed-point leaf values.
* synth_trace / write_pcap / read_report: trace-driven replay through simple_switch --use-files.
* ref_switch(packets, entries): a bit-exact Python model of the pipeline, used to check the switch and
  to run the packet-level evasion search.
"""
import struct

import numpy as np
import pandas as pd

SW_F = ['PROTOCOL', 'OUT_BYTES', 'OUT_PKTS', 'SERVER_TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'IN_BYTES', 'IN_PKTS',
        'LONGEST_FLOW_PKT', 'FLOW_DURATION_MILLISECONDS', 'SRC_FLOWS_W', 'SRC_DST_HOSTS_W', 'SRC_DST_PORTS_W',
        'DST_SRC_HOSTS_W', 'DST_FLOWS_W']
NF = len(SW_F)
EPOCH_SHIFT = 26          # tumbling window of 2^26 us = 67.1 s
NIDX_BITS = 14            # 16384 cells per counter array
NSLOT = 1 << 16           # per-flow state slots
FX = 1 << 16              # fixed-point scale of leaf values
M32 = 0xFFFFFFFF
DUR_SHIFT = 10            # duration unit 1.024 ms
NT_MAX = 10


# ------------------------------------------------------------------ hashing shared by switch and model
def cell(x):
    x = np.asarray(x, dtype=np.uint64) & M32
    return ((x ^ (x >> 14) ^ (x >> 28)) & ((1 << NIDX_BITS) - 1)).astype(np.int64)


def bit6(y):
    y = np.asarray(y, dtype=np.uint64) & M32
    return ((y ^ (y >> 6) ^ (y >> 12) ^ (y >> 18) ^ (y >> 24) ^ (y >> 30)) & 63).astype(np.int64)


def popcount64(v):
    return bin(int(v)).count('1')


def _counters(src, dst, dport, ep):
    """Sequential (flow-start order) simulation of the switch's counter arrays."""
    n = len(src)
    sc, dc, sh, sp, ds = (np.zeros(n, np.int64) for _ in range(5))
    si, di = cell(src), cell(dst)
    bd, bp, bs = bit6(dst), bit6(dport), bit6(src)
    A = {k: {} for k in ('sf', 'df', 'sh', 'sp', 'ds')}

    def step(arr, idx, e, upd):
        old = arr.get(idx)
        v = 0 if (old is None or old[0] != e) else old[1]
        v = upd(v)
        arr[idx] = (e, v)
        return v
    for i in range(n):
        e = int(ep[i])
        sc[i] = step(A['sf'], si[i], e, lambda v: v + 1)
        dc[i] = step(A['df'], di[i], e, lambda v: v + 1)
        sh[i] = popcount64(step(A['sh'], si[i], e, lambda v, b=int(bd[i]): v | (1 << b)))
        sp[i] = popcount64(step(A['sp'], si[i], e, lambda v, b=int(bp[i]): v | (1 << b)))
        ds[i] = popcount64(step(A['ds'], di[i], e, lambda v, b=int(bs[i]): v | (1 << b)))
    return sc, sh, sp, ds, dc


def switch_features(df):
    """Flow-record features in the switch's own units: flow-level fields as recorded (duration in 1.024 ms units)
    and counters with the program's semantics (hashed cells, 64-bit bitmaps, per-epoch counting, running max)."""
    import counters as PC
    c = PC.counters(df['t'].to_numpy(), df['FLOW_DURATION_MILLISECONDS'].to_numpy(), df['src'].to_numpy(),
                    df['dst'].to_numpy(), df['L4_DST_PORT'].to_numpy(), df['PROTOCOL'].to_numpy(), exact=False)
    out = pd.DataFrame({f: df[f].to_numpy(np.float64) for f in SW_F[:9]})
    out['FLOW_DURATION_MILLISECONDS'] = np.floor(df['FLOW_DURATION_MILLISECONDS'].to_numpy(np.float64) * 1000
                                                 / (1 << DUR_SHIFT))
    for f in SW_F[9:]:
        out[f] = c[f].astype(np.float64)
    return out


# ------------------------------------------------------------------ compiling a model to table entries
def compile_model(model, feats):
    """Entries per tree: list of (lo[NF], hi[NF], value_fixed). Leaf (L, H] on a real threshold becomes the
    integer range [floor(L)+1, floor(H)]; features not read by the model match their full range.
    Fixed-point values are rounded down, which keeps every tree's monotonicity."""
    idx = [SW_F.index(f) for f in feats]
    T = len(model.m._predictors)
    assert T <= NT_MAX
    tables = []
    for p in model.m._predictors:
        from common import _hgb_leaf_boxes
        L, H, V = _hgb_leaf_boxes(p[0], len(feats), 1.0)
        ent = []
        for l, h, v in zip(L, H, V):
            lo = np.zeros(NF, np.int64); hi = np.full(NF, M32, np.int64)
            ok = True
            for j, k in enumerate(idx):
                a = 0 if np.isinf(l[j]) else int(np.floor(l[j])) + 1
                b = M32 if np.isinf(h[j]) else int(np.floor(h[j]))
                a, b = max(a, 0), min(b, M32)
                if a > b:
                    ok = False
                    break
                lo[k], hi[k] = a, b
            if ok:
                ent.append((lo, hi, int(np.floor(v * FX))))
        tables.append(ent)
    return tables


def threshold_fixed(model, thr):
    """Alarm iff sum of fixed-point leaf values > this integer (thr on the decision function)."""
    return int(np.floor((thr - model.baseline()) * FX))


def eval_tables(tables, F):
    """Integer score of feature matrix F (n x NF) under the compiled tables."""
    s = np.zeros(len(F), np.int64)
    for ent in tables:
        got = np.zeros(len(F), bool)
        for lo, hi, v in ent:
            m = np.all((F >= lo) & (F <= hi), axis=1) & ~got
            s[m] += v; got |= m
        assert got.all(), 'leaf ranges must cover every integer input'
    return s


def to_signed32(v):
    v &= M32
    return v - (1 << 32) if v >> 31 else v


# ------------------------------------------------------------------ the P4 program
def gen_p4(n_trees=NT_MAX):
    fdecl = '\n'.join(f'    bit<32> f{i};' for i in range(NF))
    keys = '\n'.join(f'            meta.f{i}: range;' for i in range(NF))
    tables = []
    for t in range(n_trees):
        tables.append(f'''
    action leaf{t}(bit<32> v) {{ meta.l{t} = (int<32>) v; }}
    table tree{t} {{
        key = {{
{keys}
        }}
        actions = {{ leaf{t}; NoAction; }}
        default_action = NoAction();
        size = 64;
    }}''')
    leafdecl = '\n'.join(f'    int<32> l{t};' for t in range(n_trees))
    apply_trees = '\n'.join(f'        tree{t}.apply();' for t in range(n_trees))
    ssum = ' + '.join(f'meta.l{t}' for t in range(n_trees))
    rep = '\n'.join(f'        hdr.report.f{i} = meta.f{i};' for i in range(NF))
    rfields = '\n'.join(f'    bit<32> f{i};' for i in range(NF))
    nidx = 1 << NIDX_BITS
    return f'''// Sender-monotone in-network detector: per-flow state, window counters, one range table per tree.
#include <core.p4>
#include <v1model.p4>

const bit<16> TYPE_SHIM = 0x88B5;
const bit<16> TYPE_IPV4 = 0x0800;

header ethernet_t {{ bit<48> dst; bit<48> src; bit<16> etherType; }}
header shim_t {{ bit<48> ts_us; bit<32> slot; bit<16> etherType; }}   // trace time and flow-table slot
header report_t {{
    bit<32> score; bit<8> alarm; bit<8> first;
{rfields}
}}
header ipv4_t {{
    bit<4> version; bit<4> ihl; bit<8> diffserv; bit<16> totalLen; bit<16> identification;
    bit<3> flags; bit<13> fragOffset; bit<8> ttl; bit<8> protocol; bit<16> hdrChecksum;
    bit<32> srcAddr; bit<32> dstAddr;
}}
header ports_t {{ bit<16> sport; bit<16> dport; }}
header tcprest_t {{ bit<32> seq; bit<32> ack; bit<4> dataOffset; bit<4> res; bit<8> flags; bit<16> window;
                    bit<16> csum; bit<16> urg; }}

struct headers {{
    ethernet_t ethernet; shim_t shim; report_t report; ipv4_t ipv4; ports_t ports; tcprest_t tcp;
}}
struct metadata {{
{fdecl}
{leafdecl}
    int<32> thr;
}}

parser P(packet_in pkt, out headers hdr, inout metadata meta, inout standard_metadata_t sm) {{
    state start {{ pkt.extract(hdr.ethernet); transition select(hdr.ethernet.etherType) {{
        TYPE_SHIM: shim; default: accept; }} }}
    state shim {{ pkt.extract(hdr.shim); transition select(hdr.shim.etherType) {{
        TYPE_IPV4: ipv4; default: accept; }} }}
    state ipv4 {{ pkt.extract(hdr.ipv4); transition select(hdr.ipv4.protocol) {{
        6: tcp; 17: udp; default: accept; }} }}
    state tcp {{ pkt.extract(hdr.ports); pkt.extract(hdr.tcp); transition accept; }}
    state udp {{ pkt.extract(hdr.ports); transition accept; }}
}}

control VC(inout headers hdr, inout metadata meta) {{ apply {{ }} }}

control Ing(inout headers hdr, inout metadata meta, inout standard_metadata_t sm) {{
    // per-flow state
    register<bit<32>>({NSLOT}) r_npk;
    register<bit<32>>({NSLOT}) r_client;
    register<bit<32>>({NSLOT}) r_server;
    register<bit<32>>({NSLOT}) r_fdp;
    register<bit<32>>({NSLOT}) r_ep;
    register<bit<32>>({NSLOT}) r_inb;
    register<bit<32>>({NSLOT}) r_inp;
    register<bit<32>>({NSLOT}) r_outb;
    register<bit<32>>({NSLOT}) r_outp;
    register<bit<32>>({NSLOT}) r_longest;
    register<bit<8>>({NSLOT}) r_proto;
    register<bit<8>>({NSLOT}) r_cfl;
    register<bit<8>>({NSLOT}) r_sfl;
    register<bit<48>>({NSLOT}) r_first;
    register<bit<48>>({NSLOT}) r_last;
    register<bit<32>>({NSLOT}) r_c0;
    register<bit<32>>({NSLOT}) r_c1;
    register<bit<32>>({NSLOT}) r_c2;
    register<bit<32>>({NSLOT}) r_c3;
    register<bit<32>>({NSLOT}) r_c4;
    // window counters: epoch tag + value per hashed cell
    register<bit<32>>({nidx}) sf_ep;  register<bit<32>>({nidx}) sf_v;
    register<bit<32>>({nidx}) df_ep;  register<bit<32>>({nidx}) df_v;
    register<bit<32>>({nidx}) sh_ep;  register<bit<64>>({nidx}) sh_v;
    register<bit<32>>({nidx}) sp_ep;  register<bit<64>>({nidx}) sp_v;
    register<bit<32>>({nidx}) ds_ep;  register<bit<64>>({nidx}) ds_v;

    action set_thr(bit<32> t) {{ meta.thr = (int<32>) t; }}
    table threshold {{ key = {{ }} actions = {{ set_thr; }} default_action = set_thr(0); }}
{''.join(tables)}

    apply {{
        if (!hdr.ipv4.isValid() || !hdr.shim.isValid()) {{ mark_to_drop(sm); return; }}
        bit<32> slot = hdr.shim.slot;
        bit<48> ts = hdr.shim.ts_us;
        bit<32> plen = (bit<32>) hdr.ipv4.totalLen;
        bit<8> fl = 0;
        if (hdr.tcp.isValid()) {{ fl = hdr.tcp.flags; }}
        bit<32> dport = 0;
        if (hdr.ports.isValid()) {{ dport = (bit<32>) hdr.ports.dport; }}
        bit<32> n; r_npk.read(n, slot);
        bit<32> client; bit<32> server; bit<32> fdp; bit<48> first;
        bit<8> isfirst = 0;
        if (n == 0) {{
            isfirst = 1;
            client = hdr.ipv4.srcAddr; server = hdr.ipv4.dstAddr; fdp = dport; first = ts;
            r_client.write(slot, client); r_server.write(slot, server); r_fdp.write(slot, fdp);
            r_first.write(slot, first); r_proto.write(slot, hdr.ipv4.protocol);
        }} else {{
            r_client.read(client, slot); r_server.read(server, slot); r_fdp.read(fdp, slot); r_first.read(first, slot);
        }}
        if (n != 32w0xFFFFFFFF) {{ r_npk.write(slot, n + 1); }}
        // window counters: the flow is counted once in every epoch in which its client sends a packet, and its
        // inputs are the running maximum of the counter values read at each of the client's packets
        bit<32> ep = (bit<32>) (ts >> {EPOCH_SHIFT});
        bit<32> lep; r_ep.read(lep, slot);
        bit<32> s = client; bit<32> d = server;
        bit<32> si = (s ^ (s >> 14) ^ (s >> 28)) & {nidx - 1};
        bit<32> di = (d ^ (d >> 14) ^ (d >> 28)) & {nidx - 1};
        bit<64> bd = (bit<64>) 1 << (bit<8>) ((d ^ (d >> 6) ^ (d >> 12) ^ (d >> 18) ^ (d >> 24) ^ (d >> 30)) & 63);
        bit<64> bp = (bit<64>) 1 << (bit<8>) ((fdp ^ (fdp >> 6) ^ (fdp >> 12) ^ (fdp >> 18) ^ (fdp >> 24) ^ (fdp >> 30)) & 63);
        bit<64> bs = (bit<64>) 1 << (bit<8>) ((s ^ (s >> 6) ^ (s >> 12) ^ (s >> 18) ^ (s >> 24) ^ (s >> 30)) & 63);
        bit<32> e; bit<32> v; bit<64> m;
        bit<32> c0; bit<32> c1; bit<32> c2; bit<32> c3; bit<32> c4;
        // counted and read only at the client's packets, so that suppressed or added server replies cannot move them
        if (hdr.ipv4.srcAddr == client) {{
            if (lep != ep + 1) {{
                sf_ep.read(e, si); sf_v.read(v, si); if (e != ep) {{ v = 0; }} if (v != 32w0xFFFFFFFF) {{ v = v + 1; }} sf_ep.write(si, ep); sf_v.write(si, v);
                df_ep.read(e, di); df_v.read(v, di); if (e != ep) {{ v = 0; }} if (v != 32w0xFFFFFFFF) {{ v = v + 1; }} df_ep.write(di, ep); df_v.write(di, v);
                sh_ep.read(e, si); sh_v.read(m, si); if (e != ep) {{ m = 0; }} m = m | bd; sh_ep.write(si, ep); sh_v.write(si, m);
                sp_ep.read(e, si); sp_v.read(m, si); if (e != ep) {{ m = 0; }} m = m | bp; sp_ep.write(si, ep); sp_v.write(si, m);
                ds_ep.read(e, di); ds_v.read(m, di); if (e != ep) {{ m = 0; }} m = m | bs; ds_ep.write(di, ep); ds_v.write(di, m);
                r_ep.write(slot, ep + 1);
            }}
            sf_ep.read(e, si); sf_v.read(v, si); if (e != ep) {{ v = 0; }} c0 = v;
            df_ep.read(e, di); df_v.read(v, di); if (e != ep) {{ v = 0; }} c4 = v;
            sh_ep.read(e, si); sh_v.read(m, si); if (e != ep) {{ m = 0; }}
            m = m - ((m >> 1) & 0x5555555555555555); m = (m & 0x3333333333333333) + ((m >> 2) & 0x3333333333333333);
            m = (m + (m >> 4)) & 0x0f0f0f0f0f0f0f0f; m = m + (m >> 8); m = m + (m >> 16); m = m + (m >> 32); c1 = (bit<32>) (m & 0x7f);
            sp_ep.read(e, si); sp_v.read(m, si); if (e != ep) {{ m = 0; }}
            m = m - ((m >> 1) & 0x5555555555555555); m = (m & 0x3333333333333333) + ((m >> 2) & 0x3333333333333333);
            m = (m + (m >> 4)) & 0x0f0f0f0f0f0f0f0f; m = m + (m >> 8); m = m + (m >> 16); m = m + (m >> 32); c2 = (bit<32>) (m & 0x7f);
            ds_ep.read(e, di); ds_v.read(m, di); if (e != ep) {{ m = 0; }}
            m = m - ((m >> 1) & 0x5555555555555555); m = (m & 0x3333333333333333) + ((m >> 2) & 0x3333333333333333);
            m = (m + (m >> 4)) & 0x0f0f0f0f0f0f0f0f; m = m + (m >> 8); m = m + (m >> 16); m = m + (m >> 32); c3 = (bit<32>) (m & 0x7f);
            bit<32> o;
            r_c0.read(o, slot); if (o > c0) {{ c0 = o; }} r_c0.write(slot, c0);
            r_c1.read(o, slot); if (o > c1) {{ c1 = o; }} r_c1.write(slot, c1);
            r_c2.read(o, slot); if (o > c2) {{ c2 = o; }} r_c2.write(slot, c2);
            r_c3.read(o, slot); if (o > c3) {{ c3 = o; }} r_c3.write(slot, c3);
            r_c4.read(o, slot); if (o > c4) {{ c4 = o; }} r_c4.write(slot, c4);
        }} else {{
            r_c0.read(c0, slot); r_c1.read(c1, slot); r_c2.read(c2, slot); r_c3.read(c3, slot); r_c4.read(c4, slot);
        }}
        // per-flow quantities with saturating additions
        bit<32> inb; bit<32> inp; bit<32> outb; bit<32> outp; bit<32> lg; bit<8> cfl; bit<8> sfl; bit<8> proto;
        r_inb.read(inb, slot); r_inp.read(inp, slot); r_outb.read(outb, slot); r_outp.read(outp, slot);
        r_longest.read(lg, slot); r_cfl.read(cfl, slot); r_sfl.read(sfl, slot); r_proto.read(proto, slot);
        bit<32> t;
        if (hdr.ipv4.srcAddr == client) {{
            t = inb + plen; if (t < inb) {{ t = 32w0xFFFFFFFF; }} inb = t;
            if (inp != 32w0xFFFFFFFF) {{ inp = inp + 1; }} cfl = cfl | fl;
        }} else {{
            t = outb + plen; if (t < outb) {{ t = 32w0xFFFFFFFF; }} outb = t;
            if (outp != 32w0xFFFFFFFF) {{ outp = outp + 1; }} sfl = sfl | fl;
        }}
        if (plen > lg) {{ lg = plen; }}
        r_inb.write(slot, inb); r_inp.write(slot, inp); r_outb.write(slot, outb); r_outp.write(slot, outp);
        r_longest.write(slot, lg); r_cfl.write(slot, cfl); r_sfl.write(slot, sfl); r_last.write(slot, ts);
        meta.f0 = (bit<32>) proto; meta.f1 = outb; meta.f2 = outp; meta.f3 = (bit<32>) sfl; meta.f4 = (bit<32>) cfl;
        meta.f5 = inb; meta.f6 = inp; meta.f7 = lg; meta.f8 = (bit<32>) ((ts - first) >> {DUR_SHIFT});
        meta.f9 = c0; meta.f10 = c1; meta.f11 = c2; meta.f12 = c3; meta.f13 = c4;
{apply_trees}
        threshold.apply();
        int<32> score = {ssum};
        hdr.report.setValid();
        hdr.report.score = (bit<32>) score;
        hdr.report.alarm = 0;
        if (score > meta.thr) {{ hdr.report.alarm = 1; }}
        hdr.report.first = isfirst;
{rep}
        sm.egress_spec = 1;
    }}
}}

control Egr(inout headers hdr, inout metadata meta, inout standard_metadata_t sm) {{ apply {{ }} }}
control CC(inout headers hdr, inout metadata meta) {{ apply {{ }} }}
control D(packet_out pkt, in headers hdr) {{
    apply {{ pkt.emit(hdr.ethernet); pkt.emit(hdr.shim); pkt.emit(hdr.report); pkt.emit(hdr.ipv4);
             pkt.emit(hdr.ports); pkt.emit(hdr.tcp); }}
}}

V1Switch(P(), VC(), Ing(), Egr(), CC(), D()) main;
'''


def cli_commands(tables, thr_fixed, n_trees=NT_MAX):
    out = [f'table_set_default threshold set_thr {thr_fixed & M32}']
    for t in range(n_trees):
        ent = tables[t] if t < len(tables) else [(np.zeros(NF, np.int64), np.full(NF, M32, np.int64), 0)]
        for k, (lo, hi, v) in enumerate(ent):
            rng = ' '.join(f'{int(a)}->{int(b)}' for a, b in zip(lo, hi))
            out.append(f'table_add tree{t} leaf{t} {rng} => {v & M32} {k + 1}')
    return '\n'.join(out) + '\n'


# ------------------------------------------------------------------ traces
# packet tuple: (ts_us, slot, src, dst, proto, sport, dport, flags, totlen, ttl)
def synth_flow(rec, slot, cap=24, rng=None):
    """Packets of one flow record: client and server packets interleaved over the recorded duration, sizes
    spread to match recorded bytes (clipped to 40..1500), flags on the first packet of each side."""
    proto = int(rec['PROTOCOL']); t0 = int(rec['t']) * 1000
    dur = int(rec['FLOW_DURATION_MILLISECONDS']) * 1000
    hdr = 40 if proto == 6 else (28 if proto == 17 else 20)
    pk = []
    for side, npk, nby, fl in ((0, rec['IN_PKTS'], rec['IN_BYTES'], rec['CLIENT_TCP_FLAGS']),
                               (1, rec['OUT_PKTS'], rec['OUT_BYTES'], rec['SERVER_TCP_FLAGS'])):
        n = int(min(max(npk, 1 if side == 0 else 0), cap))
        if n == 0:
            continue
        size = int(np.clip(round(nby / max(npk, 1)), hdr, 1500))
        sizes = [size] * n
        if side == 0 and rec['LONGEST_FLOW_PKT'] >= size:
            sizes[0] = int(np.clip(rec['LONGEST_FLOW_PKT'], hdr, 1500))
        for k in range(n):
            ts = t0 + (dur * (2 * k + side)) // max(2 * n, 1)
            f = int(fl) if (k == 0 and proto == 6) else (int(fl) & 0x10 if proto == 6 else 0)
            pk.append((ts, slot, side, f, sizes[k]))
    pk.sort(key=lambda p: (p[0], p[2]))
    if pk[0][2] != 0:                       # the client opens the flow
        c = [p for p in pk if p[2] == 0][0]; pk.remove(c); pk.insert(0, (pk[0][0], *c[1:]))
    out = []
    src, dst, sport, dport = int(rec['src']), int(rec['dst']), 40000 + slot % 20000, int(rec['L4_DST_PORT'])
    for ts, sl, side, f, sz in pk:
        if side == 0:
            out.append((ts, sl, src, dst, proto, sport, dport, f, sz, 64))
        else:
            out.append((ts, sl, dst, src, proto, dport, sport, f, sz, 64))
    return out


def _pkt_lengths(packets):
    return [14 + 12 + 20 + (20 if p[4] == 6 else (4 if p[4] == 17 else 0)) for p in packets]


def write_pcap(path, packets):
    """Header-only packets: ethernet, shim (time, slot), IPv4 (totalLen carries the size), L4 ports, TCP."""
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<IHHiIII', 0xa1b2c3d4, 2, 4, 0, 0, 65535, 1))
        for i, (ts, slot, src, dst, proto, sp, dp, fl, ln, ttl) in enumerate(packets):
            b = struct.pack('!6s6sH', b'\x02' * 6, b'\x04' * 6, 0x88B5)
            b += struct.pack('!HIIH', (ts >> 32) & 0xFFFF, ts & M32, slot, 0x0800)
            b += struct.pack('!BBHHHBBHII', 0x45, 0, ln, i & 0xFFFF, 0, ttl, proto, 0, src & M32, dst & M32)
            if proto == 6:
                b += struct.pack('!HHIIBBHHH', sp, dp, 0, 0, 0x50, fl, 0, 0, 0)
            elif proto == 17:
                b += struct.pack('!HH', sp, dp)
            fh.write(struct.pack('<IIII', i // 1_000_000, i % 1_000_000, len(b), len(b)))
            fh.write(b)


REP = struct.Struct('!IBB' + 'I' * NF)


def read_report(path):
    """Per output packet: (slot, ts, score, alarm, first, features[NF])."""
    rows = []
    with open(path, 'rb') as fh:
        fh.read(24)
        while True:
            h = fh.read(16)
            if len(h) < 16:
                break
            _, _, cap, _ = struct.unpack('<IIII', h)
            b = fh.read(cap)
            hi, lo, slot, _ = struct.unpack('!HIIH', b[14:26])
            r = REP.unpack(b[26:26 + REP.size])
            rows.append((slot, (hi << 32) | lo, to_signed32(r[0]), r[1], r[2], np.array(r[3:], np.int64)))
    return rows


def ref_switch(packets, tables, thr_fixed):
    """Python model of the ingress pipeline, written to mirror the P4 program operation by operation.
    Returns per packet (slot, score, alarm, features)."""
    st = {}
    arr = {k: {} for k in ('sf', 'df', 'sh', 'sp', 'ds')}
    out = []

    def cur(name, idx, e):
        old = arr[name].get(idx)
        return 0 if (old is None or old[0] != e) else old[1]
    for ts, slot, src, dst, proto, sp, dp, fl, ln, ttl in packets:
        dport = dp if proto in (6, 17) else 0
        fl = fl if proto == 6 else 0
        s = st.get(slot)
        if s is None:
            s = st[slot] = dict(client=src, server=dst, fdp=dport, first=ts, proto=proto, inb=0, inp=0, outb=0,
                                outp=0, lg=0, cfl=0, sfl=0, lep=0, c=[0, 0, 0, 0, 0])
        ep = (ts >> EPOCH_SHIFT) & M32
        si, di = int(cell(s['client'])), int(cell(s['server']))
        if src == s['client'] and s['lep'] != ep + 1:
            arr['sf'][si] = (ep, min(cur('sf', si, ep) + 1, M32))
            arr['df'][di] = (ep, min(cur('df', di, ep) + 1, M32))
            arr['sh'][si] = (ep, cur('sh', si, ep) | (1 << int(bit6(s['server']))))
            arr['sp'][si] = (ep, cur('sp', si, ep) | (1 << int(bit6(s['fdp']))))
            arr['ds'][di] = (ep, cur('ds', di, ep) | (1 << int(bit6(s['client']))))
            s['lep'] = ep + 1
        if src == s['client']:
            now = (cur('sf', si, ep), popcount64(cur('sh', si, ep)), popcount64(cur('sp', si, ep)),
                   popcount64(cur('ds', di, ep)), cur('df', di, ep))
            s['c'] = [max(a, b) for a, b in zip(s['c'], now)]
        if src == s['client']:
            s['inb'] = min(s['inb'] + ln, M32); s['inp'] = min(s['inp'] + 1, M32); s['cfl'] |= fl
        else:
            s['outb'] = min(s['outb'] + ln, M32); s['outp'] = min(s['outp'] + 1, M32); s['sfl'] |= fl
        s['lg'] = max(s['lg'], ln)
        F = np.array([s['proto'], s['outb'], s['outp'], s['sfl'], s['cfl'], s['inb'], s['inp'], s['lg'],
                      ((ts - s['first']) >> DUR_SHIFT) & M32, *s['c']], np.int64)
        out.append((slot, F))
    if not out:
        return []
    FM = np.array([o[1] for o in out])
    SC = eval_tables(tables, FM) if tables else np.zeros(len(FM), np.int64)
    return [(sl, to_signed32(int(sc)), int(to_signed32(int(sc)) > thr_fixed), F)
            for (sl, F), sc in zip(out, SC)]


def run_bmv2(json_path, packets, cli_text, workdir, wait_s=8, thrift_port=None, timeout_s=3600):
    """Replay packets through simple_switch from pcap files; returns read_report rows of port 1."""
    import os, subprocess, time
    os.makedirs(workdir, exist_ok=True)
    if thrift_port is None:
        thrift_port = 9090 + os.getpid() % 2000
    pin, pout = os.path.join(workdir, 'p0'), os.path.join(workdir, 'p1')
    for f in (pin + '_out.pcap', pout + '_out.pcap', pout + '_in.pcap'):
        if os.path.exists(f):
            os.remove(f)
    write_pcap(pin + '_in.pcap', packets)
    write_pcap(pout + '_in.pcap', [])
    log = open(os.path.join(workdir, 'switch.log'), 'w')
    sw = subprocess.Popen(['simple_switch', '--use-files', str(wait_s), '-i', f'0@{pin}', '-i', f'1@{pout}',
                           '--thrift-port', str(thrift_port), '--log-level', 'error', json_path],
                          stdout=log, stderr=subprocess.STDOUT)
    try:
        time.sleep(1.5)
        t0 = time.time()
        r = subprocess.run(['simple_switch_CLI', '--thrift-port', str(thrift_port)], input=cli_text,
                           capture_output=True, text=True, timeout=300)
        bad = [l for l in r.stdout.splitlines() if 'Error' in l or 'Invalid' in l]
        if bad:
            raise RuntimeError('CLI: ' + ' | '.join(bad[:3]))
        if time.time() - t0 > wait_s - 0.5:
            raise RuntimeError('table load took longer than the switch waited')
        out = pout + '_out.pcap'
        # every input packet leaves with the report header added: wait for exactly that many bytes
        expect = 24 + sum(16 + rec_len + REP.size for rec_len in _pkt_lengths(packets))
        t1 = time.time()
        while time.time() - t1 < timeout_s:
            time.sleep(1)
            sz = os.path.getsize(out) if os.path.exists(out) else 0
            if sz >= expect:
                time.sleep(0.5)
                break
        else:
            raise RuntimeError(f'switch output incomplete: {sz} of {expect} bytes')
    finally:
        sw.terminate()
        try:
            sw.wait(10)
        except Exception:
            sw.kill()
        log.close()
    return read_report(pout + '_out.pcap')
