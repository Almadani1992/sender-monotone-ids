// Sender-monotone in-network detector: per-flow state, window counters, one range table per tree.
#include <core.p4>
#include <v1model.p4>

const bit<16> TYPE_SHIM = 0x88B5;
const bit<16> TYPE_IPV4 = 0x0800;

header ethernet_t { bit<48> dst; bit<48> src; bit<16> etherType; }
header shim_t { bit<48> ts_us; bit<32> slot; bit<16> etherType; }   // trace time and flow-table slot
header report_t {
    bit<32> score; bit<8> alarm; bit<8> first;
    bit<32> f0;
    bit<32> f1;
    bit<32> f2;
    bit<32> f3;
    bit<32> f4;
    bit<32> f5;
    bit<32> f6;
    bit<32> f7;
    bit<32> f8;
    bit<32> f9;
    bit<32> f10;
    bit<32> f11;
    bit<32> f12;
    bit<32> f13;
}
header ipv4_t {
    bit<4> version; bit<4> ihl; bit<8> diffserv; bit<16> totalLen; bit<16> identification;
    bit<3> flags; bit<13> fragOffset; bit<8> ttl; bit<8> protocol; bit<16> hdrChecksum;
    bit<32> srcAddr; bit<32> dstAddr;
}
header ports_t { bit<16> sport; bit<16> dport; }
header tcprest_t { bit<32> seq; bit<32> ack; bit<4> dataOffset; bit<4> res; bit<8> flags; bit<16> window;
                    bit<16> csum; bit<16> urg; }

struct headers {
    ethernet_t ethernet; shim_t shim; report_t report; ipv4_t ipv4; ports_t ports; tcprest_t tcp;
}
struct metadata {
    bit<32> f0;
    bit<32> f1;
    bit<32> f2;
    bit<32> f3;
    bit<32> f4;
    bit<32> f5;
    bit<32> f6;
    bit<32> f7;
    bit<32> f8;
    bit<32> f9;
    bit<32> f10;
    bit<32> f11;
    bit<32> f12;
    bit<32> f13;
    int<32> l0;
    int<32> l1;
    int<32> l2;
    int<32> l3;
    int<32> l4;
    int<32> l5;
    int<32> l6;
    int<32> l7;
    int<32> l8;
    int<32> l9;
    int<32> thr;
}

parser P(packet_in pkt, out headers hdr, inout metadata meta, inout standard_metadata_t sm) {
    state start { pkt.extract(hdr.ethernet); transition select(hdr.ethernet.etherType) {
        TYPE_SHIM: shim; default: accept; } }
    state shim { pkt.extract(hdr.shim); transition select(hdr.shim.etherType) {
        TYPE_IPV4: ipv4; default: accept; } }
    state ipv4 { pkt.extract(hdr.ipv4); transition select(hdr.ipv4.protocol) {
        6: tcp; 17: udp; default: accept; } }
    state tcp { pkt.extract(hdr.ports); pkt.extract(hdr.tcp); transition accept; }
    state udp { pkt.extract(hdr.ports); transition accept; }
}

control VC(inout headers hdr, inout metadata meta) { apply { } }

control Ing(inout headers hdr, inout metadata meta, inout standard_metadata_t sm) {
    // per-flow state
    register<bit<32>>(65536) r_npk;
    register<bit<32>>(65536) r_client;
    register<bit<32>>(65536) r_server;
    register<bit<32>>(65536) r_fdp;
    register<bit<32>>(65536) r_ep;
    register<bit<32>>(65536) r_inb;
    register<bit<32>>(65536) r_inp;
    register<bit<32>>(65536) r_outb;
    register<bit<32>>(65536) r_outp;
    register<bit<32>>(65536) r_longest;
    register<bit<8>>(65536) r_proto;
    register<bit<8>>(65536) r_cfl;
    register<bit<8>>(65536) r_sfl;
    register<bit<48>>(65536) r_first;
    register<bit<48>>(65536) r_last;
    register<bit<32>>(65536) r_c0;
    register<bit<32>>(65536) r_c1;
    register<bit<32>>(65536) r_c2;
    register<bit<32>>(65536) r_c3;
    register<bit<32>>(65536) r_c4;
    // window counters: epoch tag + value per hashed cell
    register<bit<32>>(16384) sf_ep;  register<bit<32>>(16384) sf_v;
    register<bit<32>>(16384) df_ep;  register<bit<32>>(16384) df_v;
    register<bit<32>>(16384) sh_ep;  register<bit<64>>(16384) sh_v;
    register<bit<32>>(16384) sp_ep;  register<bit<64>>(16384) sp_v;
    register<bit<32>>(16384) ds_ep;  register<bit<64>>(16384) ds_v;

    action set_thr(bit<32> t) { meta.thr = (int<32>) t; }
    table threshold { key = { } actions = { set_thr; } default_action = set_thr(0); }

    action leaf0(bit<32> v) { meta.l0 = (int<32>) v; }
    table tree0 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf0; NoAction; }
        default_action = NoAction();
        size = 64;
    }
    action leaf1(bit<32> v) { meta.l1 = (int<32>) v; }
    table tree1 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf1; NoAction; }
        default_action = NoAction();
        size = 64;
    }
    action leaf2(bit<32> v) { meta.l2 = (int<32>) v; }
    table tree2 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf2; NoAction; }
        default_action = NoAction();
        size = 64;
    }
    action leaf3(bit<32> v) { meta.l3 = (int<32>) v; }
    table tree3 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf3; NoAction; }
        default_action = NoAction();
        size = 64;
    }
    action leaf4(bit<32> v) { meta.l4 = (int<32>) v; }
    table tree4 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf4; NoAction; }
        default_action = NoAction();
        size = 64;
    }
    action leaf5(bit<32> v) { meta.l5 = (int<32>) v; }
    table tree5 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf5; NoAction; }
        default_action = NoAction();
        size = 64;
    }
    action leaf6(bit<32> v) { meta.l6 = (int<32>) v; }
    table tree6 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf6; NoAction; }
        default_action = NoAction();
        size = 64;
    }
    action leaf7(bit<32> v) { meta.l7 = (int<32>) v; }
    table tree7 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf7; NoAction; }
        default_action = NoAction();
        size = 64;
    }
    action leaf8(bit<32> v) { meta.l8 = (int<32>) v; }
    table tree8 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf8; NoAction; }
        default_action = NoAction();
        size = 64;
    }
    action leaf9(bit<32> v) { meta.l9 = (int<32>) v; }
    table tree9 {
        key = {
            meta.f0: range;
            meta.f1: range;
            meta.f2: range;
            meta.f3: range;
            meta.f4: range;
            meta.f5: range;
            meta.f6: range;
            meta.f7: range;
            meta.f8: range;
            meta.f9: range;
            meta.f10: range;
            meta.f11: range;
            meta.f12: range;
            meta.f13: range;
        }
        actions = { leaf9; NoAction; }
        default_action = NoAction();
        size = 64;
    }

    apply {
        if (!hdr.ipv4.isValid() || !hdr.shim.isValid()) { mark_to_drop(sm); return; }
        bit<32> slot = hdr.shim.slot;
        bit<48> ts = hdr.shim.ts_us;
        bit<32> plen = (bit<32>) hdr.ipv4.totalLen;
        bit<8> fl = 0;
        if (hdr.tcp.isValid()) { fl = hdr.tcp.flags; }
        bit<32> dport = 0;
        if (hdr.ports.isValid()) { dport = (bit<32>) hdr.ports.dport; }
        bit<32> n; r_npk.read(n, slot);
        bit<32> client; bit<32> server; bit<32> fdp; bit<48> first;
        bit<8> isfirst = 0;
        if (n == 0) {
            isfirst = 1;
            client = hdr.ipv4.srcAddr; server = hdr.ipv4.dstAddr; fdp = dport; first = ts;
            r_client.write(slot, client); r_server.write(slot, server); r_fdp.write(slot, fdp);
            r_first.write(slot, first); r_proto.write(slot, hdr.ipv4.protocol);
        } else {
            r_client.read(client, slot); r_server.read(server, slot); r_fdp.read(fdp, slot); r_first.read(first, slot);
        }
        if (n != 32w0xFFFFFFFF) { r_npk.write(slot, n + 1); }
        // window counters: the flow is counted once in every epoch in which its client sends a packet, and its
        // inputs are the running maximum of the counter values read at each of the client's packets
        bit<32> ep = (bit<32>) (ts >> 26);
        bit<32> lep; r_ep.read(lep, slot);
        bit<32> s = client; bit<32> d = server;
        bit<32> si = (s ^ (s >> 14) ^ (s >> 28)) & 16383;
        bit<32> di = (d ^ (d >> 14) ^ (d >> 28)) & 16383;
        bit<64> bd = (bit<64>) 1 << (bit<8>) ((d ^ (d >> 6) ^ (d >> 12) ^ (d >> 18) ^ (d >> 24) ^ (d >> 30)) & 63);
        bit<64> bp = (bit<64>) 1 << (bit<8>) ((fdp ^ (fdp >> 6) ^ (fdp >> 12) ^ (fdp >> 18) ^ (fdp >> 24) ^ (fdp >> 30)) & 63);
        bit<64> bs = (bit<64>) 1 << (bit<8>) ((s ^ (s >> 6) ^ (s >> 12) ^ (s >> 18) ^ (s >> 24) ^ (s >> 30)) & 63);
        bit<32> e; bit<32> v; bit<64> m;
        bit<32> c0; bit<32> c1; bit<32> c2; bit<32> c3; bit<32> c4;
        // counted and read only at the client's packets, so that suppressed or added server replies cannot move them
        if (hdr.ipv4.srcAddr == client) {
            if (lep != ep + 1) {
                sf_ep.read(e, si); sf_v.read(v, si); if (e != ep) { v = 0; } if (v != 32w0xFFFFFFFF) { v = v + 1; } sf_ep.write(si, ep); sf_v.write(si, v);
                df_ep.read(e, di); df_v.read(v, di); if (e != ep) { v = 0; } if (v != 32w0xFFFFFFFF) { v = v + 1; } df_ep.write(di, ep); df_v.write(di, v);
                sh_ep.read(e, si); sh_v.read(m, si); if (e != ep) { m = 0; } m = m | bd; sh_ep.write(si, ep); sh_v.write(si, m);
                sp_ep.read(e, si); sp_v.read(m, si); if (e != ep) { m = 0; } m = m | bp; sp_ep.write(si, ep); sp_v.write(si, m);
                ds_ep.read(e, di); ds_v.read(m, di); if (e != ep) { m = 0; } m = m | bs; ds_ep.write(di, ep); ds_v.write(di, m);
                r_ep.write(slot, ep + 1);
            }
            sf_ep.read(e, si); sf_v.read(v, si); if (e != ep) { v = 0; } c0 = v;
            df_ep.read(e, di); df_v.read(v, di); if (e != ep) { v = 0; } c4 = v;
            sh_ep.read(e, si); sh_v.read(m, si); if (e != ep) { m = 0; }
            m = m - ((m >> 1) & 0x5555555555555555); m = (m & 0x3333333333333333) + ((m >> 2) & 0x3333333333333333);
            m = (m + (m >> 4)) & 0x0f0f0f0f0f0f0f0f; m = m + (m >> 8); m = m + (m >> 16); m = m + (m >> 32); c1 = (bit<32>) (m & 0x7f);
            sp_ep.read(e, si); sp_v.read(m, si); if (e != ep) { m = 0; }
            m = m - ((m >> 1) & 0x5555555555555555); m = (m & 0x3333333333333333) + ((m >> 2) & 0x3333333333333333);
            m = (m + (m >> 4)) & 0x0f0f0f0f0f0f0f0f; m = m + (m >> 8); m = m + (m >> 16); m = m + (m >> 32); c2 = (bit<32>) (m & 0x7f);
            ds_ep.read(e, di); ds_v.read(m, di); if (e != ep) { m = 0; }
            m = m - ((m >> 1) & 0x5555555555555555); m = (m & 0x3333333333333333) + ((m >> 2) & 0x3333333333333333);
            m = (m + (m >> 4)) & 0x0f0f0f0f0f0f0f0f; m = m + (m >> 8); m = m + (m >> 16); m = m + (m >> 32); c3 = (bit<32>) (m & 0x7f);
            bit<32> o;
            r_c0.read(o, slot); if (o > c0) { c0 = o; } r_c0.write(slot, c0);
            r_c1.read(o, slot); if (o > c1) { c1 = o; } r_c1.write(slot, c1);
            r_c2.read(o, slot); if (o > c2) { c2 = o; } r_c2.write(slot, c2);
            r_c3.read(o, slot); if (o > c3) { c3 = o; } r_c3.write(slot, c3);
            r_c4.read(o, slot); if (o > c4) { c4 = o; } r_c4.write(slot, c4);
        } else {
            r_c0.read(c0, slot); r_c1.read(c1, slot); r_c2.read(c2, slot); r_c3.read(c3, slot); r_c4.read(c4, slot);
        }
        // per-flow quantities with saturating additions
        bit<32> inb; bit<32> inp; bit<32> outb; bit<32> outp; bit<32> lg; bit<8> cfl; bit<8> sfl; bit<8> proto;
        r_inb.read(inb, slot); r_inp.read(inp, slot); r_outb.read(outb, slot); r_outp.read(outp, slot);
        r_longest.read(lg, slot); r_cfl.read(cfl, slot); r_sfl.read(sfl, slot); r_proto.read(proto, slot);
        bit<32> t;
        if (hdr.ipv4.srcAddr == client) {
            t = inb + plen; if (t < inb) { t = 32w0xFFFFFFFF; } inb = t;
            if (inp != 32w0xFFFFFFFF) { inp = inp + 1; } cfl = cfl | fl;
        } else {
            t = outb + plen; if (t < outb) { t = 32w0xFFFFFFFF; } outb = t;
            if (outp != 32w0xFFFFFFFF) { outp = outp + 1; } sfl = sfl | fl;
        }
        if (plen > lg) { lg = plen; }
        r_inb.write(slot, inb); r_inp.write(slot, inp); r_outb.write(slot, outb); r_outp.write(slot, outp);
        r_longest.write(slot, lg); r_cfl.write(slot, cfl); r_sfl.write(slot, sfl); r_last.write(slot, ts);
        meta.f0 = (bit<32>) proto; meta.f1 = outb; meta.f2 = outp; meta.f3 = (bit<32>) sfl; meta.f4 = (bit<32>) cfl;
        meta.f5 = inb; meta.f6 = inp; meta.f7 = lg; meta.f8 = (bit<32>) ((ts - first) >> 10);
        meta.f9 = c0; meta.f10 = c1; meta.f11 = c2; meta.f12 = c3; meta.f13 = c4;
        tree0.apply();
        tree1.apply();
        tree2.apply();
        tree3.apply();
        tree4.apply();
        tree5.apply();
        tree6.apply();
        tree7.apply();
        tree8.apply();
        tree9.apply();
        threshold.apply();
        int<32> score = meta.l0 + meta.l1 + meta.l2 + meta.l3 + meta.l4 + meta.l5 + meta.l6 + meta.l7 + meta.l8 + meta.l9;
        hdr.report.setValid();
        hdr.report.score = (bit<32>) score;
        hdr.report.alarm = 0;
        if (score > meta.thr) { hdr.report.alarm = 1; }
        hdr.report.first = isfirst;
        hdr.report.f0 = meta.f0;
        hdr.report.f1 = meta.f1;
        hdr.report.f2 = meta.f2;
        hdr.report.f3 = meta.f3;
        hdr.report.f4 = meta.f4;
        hdr.report.f5 = meta.f5;
        hdr.report.f6 = meta.f6;
        hdr.report.f7 = meta.f7;
        hdr.report.f8 = meta.f8;
        hdr.report.f9 = meta.f9;
        hdr.report.f10 = meta.f10;
        hdr.report.f11 = meta.f11;
        hdr.report.f12 = meta.f12;
        hdr.report.f13 = meta.f13;
        sm.egress_spec = 1;
    }
}

control Egr(inout headers hdr, inout metadata meta, inout standard_metadata_t sm) { apply { } }
control CC(inout headers hdr, inout metadata meta) { apply { } }
control D(packet_out pkt, in headers hdr) {
    apply { pkt.emit(hdr.ethernet); pkt.emit(hdr.shim); pkt.emit(hdr.report); pkt.emit(hdr.ipv4);
             pkt.emit(hdr.ports); pkt.emit(hdr.tcp); }
}

V1Switch(P(), VC(), Ing(), Egr(), CC(), D()) main;
