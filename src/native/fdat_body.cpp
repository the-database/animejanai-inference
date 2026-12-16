// native/fdat_body.cpp — see fdat_body.h.
#include "native/fdat_body.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "native/fdat_kernels.h"

namespace ajinative {

using namespace onnxread;

bool FdatBody::present(const Reader &rd, const std::string &prefix)
{
    return rd.node(prefix + "groups/groups.0/blocks.0/n1/LayerNormalization") != nullptr;
}

bool FdatBody::parse(const Reader &rd, const std::string &prefix, int C_, std::string *why)
{
    C = C_;
    CP = pad16(C);
    QS = pad16(3 * C);
    const std::string P = prefix + "groups/groups.";
    while (rd.node(P + std::to_string(ngroups) + "/conv/Conv")) ngroups++;
    while (rd.node(P + "0/blocks." + std::to_string(nblk) + "/n1/LayerNormalization")) nblk++;
    if (!ngroups || !nblk) return refuse(why, "FDAT groups");
    for (int gi = 0; gi < ngroups; gi++) {
        const std::string Gp = P + std::to_string(gi) + "/";
        Conv cg;
        if (!rd.conv(Gp + "conv/Conv", &cg, why)) return false;
        if (cg.cin != C || cg.cout != C || cg.lrelu) return refuse(why, "FDAT group conv");
        GOp op;
        op.w = res.gup(conv_taps(cg, nullptr), cg.b, C, CP, C, CP);
        gconvs.push_back(op);
        for (int bi = 0; bi < nblk; bi++) {
            const std::string B = Gp + "blocks." + std::to_string(bi) + "/";
            Block b;
            std::vector<float> v, v2;
            std::vector<int64_t> d;
            const OnnxNode *ln1 = rd.node(B + "n1/LayerNormalization"), *ln2 = rd.node(B + "n2/LayerNormalization");
            if (!tensor_floats(rd, ln1, 1, &v) || !tensor_floats(rd, ln1, 2, &v2) || (int)v.size() != C) return refuse(why, B + "n1");
            b.ln1g = res.dfl(v, C);
            b.ln1b = res.dfl(v2, C);
            b.eps1 = ln1->attr("epsilon") ? ln1->attr("epsilon")->f : 1e-5f;
            if (!tensor_floats(rd, ln2, 1, &v) || !tensor_floats(rd, ln2, 2, &v2)) return refuse(why, B + "n2");
            b.ln2g = res.dfl(v, C);
            b.ln2b = res.dfl(v2, C);
            b.eps2 = ln2->attr("epsilon") ? ln2->attr("epsilon")->f : 1e-5f;
            // no qkv / fc biases in these exports (qkv_bias=False); refuse rather than drop one
            if (rd.node(B + "attn/qkv/Add") || rd.node(B + "ffn/fc1/Add") || rd.node(B + "ffn/fc2/Add"))
                return refuse(why, B + "qkv/ffn bias");
            if (!tensor_floats(rd, rd.node(B + "attn/qkv/MatMul"), 1, &v, &d) || d != std::vector<int64_t>{C, 3 * C})
                return refuse(why, B + "qkv");
            b.qkv = res.mat(v, nullptr, C, 3 * C);
            std::vector<float> wp, bp;
            if (!tensor_floats(rd, rd.node(B + "attn/proj/MatMul"), 1, &wp, &d) || d != std::vector<int64_t>{C, C} ||
                !init_input(rd, rd.node(B + "attn/proj/Add"), &bp) || (int)bp.size() != C)
                return refuse(why, B + "proj");
            if (!tensor_floats(rd, rd.node(B + "conv/conv.0/Conv"), 1, &v, &d) || d != std::vector<int64_t>{C, 1, 3, 3})
                return refuse(why, B + "conv");
            b.dw = res.dfl(v, (size_t)9 * C);
            // The attention type from the graph: Softmax <- Add(bias [heads,T,T]) <- MatMul <- Mul(scale) (spatial),
            // or Softmax <- Mul(temperature [heads,1,1]) (channel).
            const OnnxNode *sm = rd.node(B + "attn/Softmax");
            const OnnxNode *pre = sm && !sm->in.empty() && rd.prod.count(sm->in[0]) ? rd.prod.at(sm->in[0]) : nullptr;
            if (!pre) return refuse(why, B + "attention");
            if (pre->op == "Add") {
                b.spatial = true;
                if (!init_input(rd, pre, &v, &d) || d.size() != 3 || d[1] != d[2]) return refuse(why, B + "bias");
                const int nh = (int)d[0], T = (int)d[1], wsz = (int)std::lround(std::sqrt((double)T));
                if (nh < 1 || T < 1 || wsz * wsz != T || C % nh) return refuse(why, B + "window");
                if ((heads && heads != nh) || (ws != wsz && bi + gi > 0)) return refuse(why, "FDAT mixed heads/windows");
                heads = nh;
                ws = wsz;
                b.bias = res.dfl(v, (size_t)nh * T * T);
                std::vector<float> sc;
                const OnnxNode *mm = nullptr, *ml = nullptr;
                for (const std::string &i : pre->in)
                    if (rd.prod.count(i) && rd.prod.at(i)->op == "MatMul") mm = rd.prod.at(i);
                if (mm)
                    for (const std::string &i : mm->in)
                        if (rd.prod.count(i) && rd.prod.at(i)->op == "Mul") ml = rd.prod.at(i);
                if (!init_input(rd, ml, &sc) || sc.size() != 1) return refuse(why, B + "scale");
                b.scale = sc[0];
                // shifted windows: the roll before the partition is Slice(start = shift) + Slice(0, shift) + Concat
                if (const OnnxNode *sl = rd.node(B + "attn/Slice")) {
                    std::vector<int64_t> st;
                    const OnnxTensor *t = sl->in.size() > 1 ? rd.tensor(sl->in[1]) : nullptr;
                    if (!t || !t->ints(&st) || st.size() != 1 || st[0] <= 0 || st[0] >= ws) return refuse(why, B + "window shift");
                    b.shift = (int)st[0];
                }
                if (!tensor_floats(rd, rd.node(B + "inter/cg/cg.1/Conv"), 1, &v, &d) || d.size() != 4 || d[1] != C || d[0] < 1 || d[2] != 1 || d[3] != 1)
                    return refuse(why, B + "cg");
                cgr = (int)d[0];
                b.cg1 = res.dfl(v, (size_t)cgr * C);
                if (!tensor_floats(rd, rd.node(B + "inter/cg/cg.3/Conv"), 1, &v, &d) || d.size() != 4 || d[0] != C || d[1] != cgr || d[2] != 1 || d[3] != 1) return refuse(why, B + "cg");
                b.cg2 = res.dfl(v, (size_t)C * cgr);
                b.proj = res.mat(wp, &bp, C, C);
            } else if (pre->op == "Mul" && rd.node(B + "attn/ReduceL2")) {
                b.spatial = false;
                if (!init_input(rd, pre, &v, &d) || d.size() != 3 || d[0] < 1 || d[1] != 1 || d[2] != 1) return refuse(why, B + "temperature");
                if (heads && heads != (int)d[0]) return refuse(why, "FDAT mixed heads");
                heads = (int)d[0];
                b.temp = res.dfl(v, heads);
                std::vector<float> cl, pw;
                const OnnxNode *clip = rd.node(B + "attn/Clip");
                if (!clip || clip->in.size() < 2 || !rd.floats(clip->in[1], &cl) || cl.size() != 1) return refuse(why, B + "norm clip");
                b.clip = cl[0];
                if (const OnnxNode *pn = rd.node(B + "attn/Pow")) {
                    if (pn->in.size() < 2 || !rd.floats(pn->in[1], &pw) || pw.size() != 1) return refuse(why, B + "norm pre-scale");
                    b.pre = pw[0];
                }
                if (!tensor_floats(rd, rd.node(B + "inter/sg/sg.0/Conv"), 1, &v, &d) || d.size() != 4 || d[0] != 1 || d[1] != C || d[2] != 1 || d[3] != 1) return refuse(why, B + "sg");
                b.sg = res.dfl(v, C);
                b.wp = res.dfl(wp, (size_t)C * C);
                b.bias = res.dfl(bp, C);  // copied into the shared fold matrix's bias per block
            } else {
                return refuse(why, B + "attention type");
            }
            // the MLP's hidden width F: 2C (FDAT M, XL) or 1.5C (FDAT tiny), the same in every block
            if (!tensor_floats(rd, rd.node(B + "ffn/fc1/MatMul"), 1, &v, &d) || d.size() != 2 || d[0] != C || (F && d[1] != F)) return refuse(why, B + "fc1");
            F = (int)d[1];
            if (F % 2 || F > 3 * C) return refuse(why, B + "fc1 width");
            b.fc1 = res.mat(v, nullptr, C, F);
            if (!tensor_floats(rd, rd.node(B + "ffn/fc2/MatMul"), 1, &v, &d) || d != std::vector<int64_t>{F, C}) return refuse(why, B + "fc2");
            b.fc2 = res.mat(v, nullptr, F, C);
            if (!tensor_floats(rd, rd.node(B + "ffn/smix/Conv"), 1, &v, &d) || d != std::vector<int64_t>{F, 1, 3, 3}) return refuse(why, B + "smix");
            b.smix = res.dfl(v, (size_t)9 * F);
            blocks.push_back(b);
        }
    }
    HS = pad16(F);
    if (!heads || C % heads) return refuse(why, "FDAT heads");
    hd = C / heads;
    if (hd > 32 || hd % 2 || ws * ws % 16 || ws * ws > 256) return refuse(why, "FDAT head size / window");
    if (res.failed) return refuse(why, "weight upload failed");
    for (const Block &b : blocks)
        if (!b.spatial) {
            float *zb = (float *)res.alloc((size_t)C * 4);  // a bias buffer: each block copies its own in
            if (!zb || !res.mutable_mat(foldm, C, C, zb)) return refuse(why, "weight upload failed");
            break;
        }
    return true;
}

void FdatBody::carve(Bump &b, size_t M)
{
    const size_t CPb = (size_t)CP * 2;
    void **bufs[7] = {&G, &X, &N1, &CF, &AT, &QKV, &H2};  // G first: it stays valid while a caller reuses the rest
    const size_t sizes[7] = {M * CPb, M * CPb, M * CPb, M * CPb, M * CPb, M * QS * 2, M * HS * 2};
    for (int i = 0; i < 7; i++) {
        void *p = b.take(sizes[i]);
        if (b.base) *bufs[i] = p;
    }
    // H1 (the MLP's hidden layer) lives in QKV: a block's attention is done with QKV before fc1
    // writes H1, both are written whole by their GEMMs each block, and QS >= HS (3C vs at most 3C channels).
    if (b.base) H1 = QKV;
}

size_t FdatBody::scratch_bytes(int bw, int bh) const
{
    Bump b;
    const_cast<FdatBody *>(this)->carve(b, (size_t)bw * bh);  // counting only (no base): nothing assigned
    return b.off;
}

bool FdatBody::setup(int bw, int bh, cudaStream_t s, std::string *why, void *scratch,
                     FdatPhaseLayout *image, LifetimeCheck *observer)
{
    const size_t M = (size_t)bw * bh;
    maxm = (int)M;
    shared = scratch != nullptr;
    checks = observer;
    if (image) {
        image_phases(*image, M);
    } else {
        Bump b;
        b.base = shared ? (char *)scratch : (char *)res.alloc(scratch_bytes(bw, bh));
        if (!b.base) return refuse(why, "out of GPU memory");
        carve(b, M);
        if (shared) cudaMemset(scratch, 0, b.off);
    }
    sums = (float *)res.alloc(CP * 4);
    cm = (float *)res.alloc(CP * 4);
    stats = (float *)res.alloc((size_t)(heads * hd * hd + 2 * C) * 4);
    attnb = (float *)res.alloc((size_t)heads * hd * hd * 4);
    fold = (float *)res.alloc((size_t)C * C * 4);
    lst = (float *)res.alloc(M * 2 * 4);  // LN1's statistics per token (qkv -> the depthwise conv)
    if (res.failed) return refuse(why, "out of GPU memory");
    std::vector<std::pair<GOp *, GConvArgs>> ops;
    for (int sz : {0, 1}) {
        const int w = sz ? std::min(bw, 32) : bw, h = sz ? std::min(bh, 32) : bh;
        for (int g = 0; g < ngroups; g++) {
            GConvArgs a = ga(X, CP, h, w, G, CP, h, w);
            a.r1 = G;
            a.r1_stride = CP;
            ops.push_back({&gconvs[g], a});
        }
    }
    ws_floats = gworkspace_max(ops);
    if (ws_floats && !(wsp = (float *)res.alloc(ws_floats * 4))) return refuse(why, "out of GPU memory");
    if (checks) checks->region(wsp, ws_floats * sizeof(float));
    ops.resize(ngroups);  // the full size's
    for (auto &o : ops) {
        o.second.ws = wsp;
        o.second.ws_floats = ws_floats;
    }
    return gprepare(ops, s, why);
}

std::string FdatBody::describe() const
{
    char buf[128];
    bool shifted = false;
    for (const Block &b : blocks) shifted |= b.shift != 0;
    snprintf(buf, sizeof(buf), "%d groups x %d blocks, %d channels, %d heads, %dx%d windows%s", ngroups, nblk, C, heads, ws, ws,
             shifted ? " (shifted)" : "");
    return buf;
}

cudaError_t FdatBody::run(const void *x0, int bw, int bh, cudaStream_t s, StepProf *pr)
{
    const int M = bw * bh;
    if (M > maxm) return cudaErrorInvalidValue;
    auto mark = [&](int k) {
        if (pr) pr->mark(k);
    };
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return e_; } while (0)
#define STEP(n) do { if (checks && !checks->enter(n, [&](void *p, size_t bytes) { \
    return cudaMemsetAsync(p, 0xff, bytes, s) == cudaSuccess; })) return cudaErrorInvalidValue; } while (0)
    STEP(3);
    CK(cudaMemcpyAsync(G, x0, (size_t)M * CP * 2, cudaMemcpyDeviceToDevice, s));
    if (shared) {  // padding channels the kernels don't write
        CK(cudaMemsetAsync(CF, 0, (size_t)M * CP * 2, s));
        CK(cudaMemsetAsync(AT, 0, (size_t)M * CP * 2, s));
    }
    for (int gi = 0; gi < ngroups; gi++) {
        STEP(4);
        CK(cudaMemcpyAsync(X, G, (size_t)M * CP * 2, cudaMemcpyDeviceToDevice, s));
        mark(P_IO);
        for (int bi = 0; bi < nblk; bi++) {
            const Block &b = blocks[(size_t)gi * nblk + bi];
            // LN1 applied by its two readers (qkv on its A load, which also gives the rows' statistics, and the
            // depthwise conv from them) where they can, else stored first
            if (b.spatial) CK(cudaMemsetAsync(sums, 0, CP * 4, s));
            STEP(5);
            TGemm q;
            q.a = X; q.sa = CP; q.M = M; q.out = QKV; q.so = QS;
            q.ln_gamma = b.ln1g; q.ln_beta = b.ln1b; q.ln_eps = b.eps1; q.a_stats_out = lst;
            cudaError_t eq = lst ? tgemm(*b.qkv, q, s) : cudaErrorNotSupported;
            if (eq == cudaSuccess) {
                mark(P_QKV);
                STEP(6);
                eq = tdwconv_ln(X, CP, CF, CP, bh, bw, C, b.dw, true, b.spatial ? sums : nullptr, lst, b.ln1g, b.ln1b, s);
                if (eq == cudaErrorNotSupported) {
                    CK(tlayernorm(X, CP, N1, CP, M, C, CP, b.ln1g, b.ln1b, b.eps1, s));
                    eq = tdwconv(N1, CP, CF, CP, bh, bw, C, b.dw, true, b.spatial ? sums : nullptr, s);
                }
                CK(eq);
                mark(P_DW);
            } else {
                if (eq != cudaErrorNotSupported) return eq;
                CK(tlayernorm(X, CP, N1, CP, M, C, CP, b.ln1g, b.ln1b, b.eps1, s));
                mark(P_LN);
                q.a = N1; q.ln_gamma = q.ln_beta = nullptr; q.a_stats_out = nullptr;
                CK(tgemm(*b.qkv, q, s));
                mark(P_QKV);
                STEP(6);
                CK(tdwconv(N1, CP, CF, CP, bh, bw, C, b.dw, true, b.spatial ? sums : nullptr, s));
                mark(P_DW);
            }
            STEP(7);
            if (b.spatial) {
                TWinAttn a;
                a.qkv = QKV; a.sq = QS; a.qo = 0; a.ko = C; a.vo = 2 * C; a.H = bh; a.W = bw; a.heads = heads; a.hd = hd;
                a.wh = a.ww = ws; a.scale = b.scale; a.bias = b.bias; a.out = AT; a.so = CP;
                a.shift_y = a.shift_x = b.shift;
                CK(twinattn(a, s));
                mark(P_WIN);
                STEP(8);
                CK(fdat_aim_cg(sums, M, C, cgr, b.cg1, b.cg2, cm, CP, s));
                mark(P_GATE);
                TGemm pj;
                pj.a = AT; pj.sa = CP; pj.M = M; pj.out = X; pj.so = CP; pj.colscale = cm;
                pj.add1 = CF; pj.s1 = CP; pj.add2 = X; pj.s2 = CP;
                CK(tgemm(*b.proj, pj, s));
                mark(P_PROJ);
            } else {
                CK(cudaMemsetAsync(stats, 0, (size_t)(heads * hd * hd + 2 * C) * 4, s));
                CK(tchanstats(QKV, QS, 0, C, M, heads, hd, stats, s));
                mark(P_CSTATS);
                CK(fdat_chan_soft(stats, b.temp, heads, hd, b.clip * std::pow((float)M, -b.pre), attnb, s));
                CK(fdat_chan_fold(attnb, b.wp, heads, hd, fold, s));
                CK(tmat_pack(foldm, fold, s));
                CK(cudaMemcpyAsync(foldm.bias, b.bias, (size_t)C * 4, cudaMemcpyDeviceToDevice, s));
                mark(P_CFOLD);
                TGemm pj;
                pj.a = (const uint16_t *)QKV + 2 * C; pj.sa = QS; pj.M = M; pj.out = AT; pj.so = CP;
                CK(tgemm(foldm, pj, s));
                mark(P_CPROJ);
                STEP(8);
                CK(fdat_aim_sg(AT, CF, b.sg, X, CP, M, C, s));
                mark(P_GATE);
            }
            // fc1 with LN2 applied on its A load where tgemm can (else the LayerNorm first)
            STEP(9);
            TGemm f1;
            f1.a = X; f1.sa = CP; f1.M = M; f1.out = H1; f1.so = HS; f1.act = TAct::Gelu;
            f1.ln_gamma = b.ln2g; f1.ln_beta = b.ln2b; f1.ln_eps = b.eps2;
            cudaError_t e1 = tgemm(*b.fc1, f1, s);
            if (e1 == cudaErrorNotSupported) {
                CK(tlayernorm(X, CP, N1, CP, M, C, CP, b.ln2g, b.ln2b, b.eps2, s));
                mark(P_LN);
                f1.a = N1;
                f1.ln_gamma = f1.ln_beta = nullptr;
                e1 = tgemm(*b.fc1, f1, s);
            }
            CK(e1);
            mark(P_FC1);
            // X += smix(H1) fc2 in one kernel where there is one (else the depthwise conv, then the GEMM)
            STEP(10);
            TDwGemm dg;
            dg.in = H1; dg.sin = HS; dg.H = bh; dg.W = bw; dg.dw = b.smix; dg.out = X; dg.so = CP; dg.add1 = X; dg.s1 = CP;
            const cudaError_t e2 = tdwgemm(*b.fc2, dg, s);
            if (e2 != cudaErrorNotSupported) {
                CK(e2);
                mark(P_FC2);
            } else {
                CK(tdwconv(H1, HS, H2, HS, bh, bw, F, b.smix, false, s));
                mark(P_SMIX);
                TGemm f2;
                f2.a = H2; f2.sa = HS; f2.M = M; f2.out = X; f2.so = CP; f2.add1 = X; f2.s1 = CP;
                CK(tgemm(*b.fc2, f2, s));
                mark(P_FC2);
            }
        }
        GConvArgs a = ga(X, CP, bh, bw, G, CP, bh, bw);  // G = conv(X) + G
        a.r1 = G;
        a.r1_stride = CP;
        a.ws = wsp;
        a.ws_floats = ws_floats;
        STEP(11);
        if (checks && !checks->workspace(11, a.ws, a.ws_floats * sizeof(float))) return cudaErrorInvalidValue;
        CK(glaunch(*gconvs[gi].w, a, gconvs[gi].variant, s));
        mark(P_CONV);
    }
#undef STEP
#undef CK
    return cudaSuccess;
}

}  // namespace ajinative
