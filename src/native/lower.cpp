// native/lower.cpp — see lower.h.
#include "native/lower.h"
#include "native/ops.h"
#include "native/pack.h"
#include "native/static_eval.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <cstdio>
#include <map>
#include <set>

namespace ajinative {
namespace {

// ops whose only data input is input 0 (the rest are shapes, pads, scales, ...)
bool first_input_only(const std::string &op)
{
    static const std::set<std::string> s = {"Reshape", "Pad", "Slice", "Transpose", "Cast", "Identity", "Dropout",
                                            "DepthToSpace", "SpaceToDepth", "Resize", "Expand", "Squeeze",
                                            "Unsqueeze", "Tile", "Upsample"};
    return s.count(op) != 0;
}
bool passes_through(const std::string &op)
{
    return op == "Cast" || op == "Identity" || op == "Dropout" || op == "Pad" || op == "Slice";
}

struct Lowerer {
    const OnnxGraph &g;
    Plan &plan;
    std::string why;

    std::map<std::string, int> prod;          // tensor -> producing node
    std::map<std::string, std::string> alias; // pass-through output -> its input
    std::set<std::string> data;               // canonical data tensors
    std::map<std::string, std::vector<int>> cons;  // canonical tensor -> consuming data nodes
    std::vector<int> data_nodes;
    std::vector<bool> used;
    std::string X, Y;                          // canonical model input / output
    std::map<std::string, int> feat;           // canonical tensor -> feature id
    std::map<std::string, int> unshuffled;     // canonical tensor -> 0 CRD, 1 DCR (factor 2)
    float norm_mean[3] = {0.f, 0.f, 0.f}, norm_scale[3] = {1.f, 1.f, 1.f};  // input_norm()

    Lowerer(const OnnxGraph &g_, Plan &p) : g(g_), plan(p), used(g_.nodes.size(), false) {}

    bool fail(const std::string &m)
    {
        if (why.empty()) why = m;
        return false;
    }
    std::string canon(const std::string &n) const
    {
        std::string c = n;
        for (auto it = alias.find(c); it != alias.end(); it = alias.find(c)) c = it->second;
        return c;
    }
    const OnnxNode &node(int i) const { return g.nodes[i]; }
    const std::vector<int> &consumers(const std::string &t)
    {
        static const std::vector<int> none;
        auto it = cons.find(canon(t));
        return it == cons.end() ? none : it->second;
    }
    // the single consumer of t with op `op`, or -1
    int sole(const std::string &t, const char *op)
    {
        const std::vector<int> &c = consumers(t);
        return c.size() == 1 && node(c[0]).op == op && !used[c[0]] ? c[0] : -1;
    }
    // the consumer of t with op `op` among exactly two consumers, or -1
    int one_of_two(const std::string &t, const char *op)
    {
        const std::vector<int> &c = consumers(t);
        if (c.size() != 2) return -1;
        for (int i : c)
            if (node(i).op == op && !used[i]) return i;
        return -1;
    }
    // the input of binary node n that is not `t` (canonical), or ""
    std::string other(int n, const std::string &t)
    {
        const OnnxNode &b = node(n);
        if (b.in.size() != 2) return "";
        const std::string a = canon(b.in[0]), c = canon(b.in[1]);
        if (a == canon(t)) return c;
        if (c == canon(t)) return a;
        return "";
    }

    const OnnxTensor *constant(const std::string &name)
    {
        auto it = g.inits.find(name);
        if (it != g.inits.end()) return &it->second;
        auto p = prod.find(name);
        if (p != prod.end() && node(p->second).op == "Constant") {
            const OnnxAttr *v = node(p->second).attr("value");
            if (v && v->type == 4) return &v->t;
        }
        // a constant the exporter left unfolded (an Unsqueeze / Reshape / Cast ... of initializers,
        // e.g. a PReLU slope): evaluated on the host, once
        if (p == prod.end() || data.count(canon(name))) return nullptr;
        auto f = folded.find(name);
        if (f != folded.end()) return f->second.dims.empty() && f->second.raw.empty() ? nullptr : &f->second;
        OnnxTensor &t = folded[name];
        if (!rd) rd.reset(new onnxread::Reader(g));
        if (!se) se.reset(new static_eval::StaticEval(*rd));
        static_eval::HT h;
        if (!se->eval(name, &h)) return nullptr;
        t.name = name;
        t.dtype = 1;  // FLOAT
        t.dims = h.dims;
        t.raw.resize(h.v.size() * 4);
        for (size_t i = 0; i < h.v.size(); i++) {
            const float x = (float)h.v[i];
            std::memcpy(&t.raw[i * 4], &x, 4);
        }
        if (t.dims.empty() && h.v.size() != 1) return nullptr;
        return &t;
    }
    std::map<std::string, OnnxTensor> folded;   // constant(): host-evaluated constants
    std::unique_ptr<onnxread::Reader> rd;
    std::unique_ptr<static_eval::StaticEval> se;
    bool scalar(const std::string &name, float *v)
    {
        auto p = prod.find(name);
        if (p != prod.end() && node(p->second).op == "Constant") {
            const OnnxAttr *f = node(p->second).attr("value_float");
            if (f) { *v = f->f; return true; }
        }
        const OnnxTensor *t = constant(name);
        std::vector<float> f;
        if (!t || !t->floats(&f) || f.size() != 1) return false;
        *v = f[0];
        return true;
    }

    int new_feat(const std::string &t, int c)
    {
        const int id = (int)plan.channels.size();
        plan.channels.push_back(c);
        feat[canon(t)] = id;
        return id;
    }

    bool analyse()
    {
        if (g.inputs.size() != 1 || g.outputs.size() != 1) return fail("model needs one input and one output");
        for (size_t i = 0; i < g.nodes.size(); i++)
            for (const std::string &o : g.nodes[i].out) prod[o] = (int)i;
        X = g.inputs[0];
        if (!input_norm()) return false;
        data.insert(X);
        for (size_t i = 0; i < g.nodes.size(); i++) {
            const OnnxNode &n = g.nodes[i];
            if (n.op == "Constant" || n.op == "Shape" || n.op == "Size" || n.in.empty()) continue;
            const size_t ndata = first_input_only(n.op) ? 1 : n.in.size();
            bool is_data = false;
            for (size_t k = 0; k < ndata; k++)
                if (!n.in[k].empty() && data.count(canon(n.in[k]))) is_data = true;
            if (!is_data) continue;
            if (!n.domain.empty() && n.domain != "ai.onnx")
                return fail("custom op " + n.domain + "::" + n.op + " on the data path");
            data_nodes.push_back((int)i);
            if (passes_through(n.op) && !n.out.empty()) {
                if (!pass_through_ok(n)) return false;
                alias[n.out[0]] = canon(n.in[0]);
                used[i] = true;
                continue;
            }
            for (const std::string &o : n.out) data.insert(o);
            for (size_t k = 0; k < ndata; k++)
                if (!n.in[k].empty() && data.count(canon(n.in[k]))) cons[canon(n.in[k])].push_back((int)i);
        }
        Y = canon(g.outputs[0]);
        return true;
    }

    // A per-channel constant of an elementwise op on the input: a scalar or 3 values over the
    // channel axis ([3,1,1], [1,3,1,1]). A rank-one [3] broadcasts across width.
    bool channel_const(const std::string &name, float v[3])
    {
        const OnnxTensor *t = constant(name);
        std::vector<float> f;
        if (!t || !t->floats(&f)) return false;
        if (f.size() == 1) {
            v[0] = v[1] = v[2] = f[0];
            return true;
        }
        if (f.size() != 3) return false;
        int big = 0;
        for (int64_t d : t->dims)
            if (d != 1) big++;
        if (big != 1 || t->dims.empty()) return false;
        const size_t nd = t->dims.size();
        if ((nd != 3 && nd != 4) || t->dims[nd - 3] != 3) return false;
        for (int c = 0; c < 3; c++) v[c] = f[c];
        return true;
    }

    // The input normalization: a chain of Sub / Add / Mul / Div by per-channel constants on the
    // model input, as SPAN's (x - mean) * img_range, taken off the graph into the plan
    // (y = a x + b, kept as (x - mean) * scale); X becomes its result.
    bool input_norm()
    {
        float a[3] = {1.f, 1.f, 1.f}, b[3] = {0.f, 0.f, 0.f};
        bool any = false;
        for (;;) {
            int user = -1, nusers = 0;
            for (size_t i = 0; i < g.nodes.size(); i++)
                for (const std::string &in : g.nodes[i].in)
                    if (!in.empty() && in == X) {
                        nusers++;
                        user = (int)i;
                        break;
                    }
            if (nusers != 1) break;
            const OnnxNode &n = node(user);
            const bool sub = n.op == "Sub", add = n.op == "Add", mul = n.op == "Mul", div = n.op == "Div";
            if (!(sub || add || mul || div) || n.in.size() != 2 || n.out.empty()) break;
            const bool first = n.in[0] == X;
            if (!first && (sub || div)) break;  // c - x, c / x: not affine in x
            float c[3];
            if (!channel_const(first ? n.in[1] : n.in[0], c)) break;
            for (int k = 0; k < 3; k++) {
                if (sub) b[k] -= c[k];
                else if (add) b[k] += c[k];
                else if (mul) a[k] *= c[k], b[k] *= c[k];
                else if (c[k] == 0.f) return fail("input normalization divides by zero");
                else a[k] /= c[k], b[k] /= c[k];
            }
            used[user] = true;
            X = n.out[0];
            any = true;
        }
        if (!any) return true;
        for (int k = 0; k < 3; k++) {
            if (a[k] == 0.f) return fail("input normalization scales by zero");
            norm_scale[k] = a[k];
            norm_mean[k] = -b[k] / a[k];
        }
        plan.in_norm = true;
        return true;
    }

    const OnnxNode *producer(const std::string &name) const
    {
        auto it = prod.find(name);
        if (it == prod.end()) return nullptr;
        const auto &p = node(it->second);
        return p.domain.empty() || p.domain == "ai.onnx" ? &p : nullptr;
    }
    bool integers(const std::string &name, std::vector<int64_t> *v)
    {
        const auto *t = constant(name);
        return t && t->ints(v);
    }
    bool input_dims(const std::string &name, std::vector<int64_t> *axes)
    {
        const auto *get = producer(name);
        if (!get || get->op != "Gather" || get->in.size() != 2 || get->attr_i("axis", 0) != 0) return false;
        const auto *shape = producer(get->in[0]);
        return shape && shape->op == "Shape" && shape->in.size() == 1 &&
               (shape->in[0] == g.inputs[0] || canon(shape->in[0]) == X) &&
               shape->attr_i("start", 0) == 0 && !shape->attr("end") && integers(get->in[1], axes) && !axes->empty();
    }
    bool spatial_dims(const std::string &name, std::vector<int64_t> *axes)
    {
        return input_dims(name, axes) && std::all_of(axes->begin(), axes->end(), [](int64_t axis) { return axis == 2 || axis == 3; });
    }

    // A dynamic pad is removable only if every entry vanishes on the execution grid.
    bool zero_pad(const std::string &name, int &remaining)
    {
        if (--remaining < 0) return false;
        std::vector<int64_t> v;
        if (integers(name, &v)) return std::all_of(v.begin(), v.end(), [](int64_t x) { return !x; });
        const auto *p = producer(name);
        if (!p || p->in.empty()) return false;
        // These operations only rearrange or select entries of the pad vector.
        if (p->op == "Reshape" || p->op == "Transpose" || p->op == "Unsqueeze" || p->op == "Slice")
            return zero_pad(p->in[0], remaining);
        if (p->op == "Concat") {
            for (const auto &s : p->in)
                if (!zero_pad(s, remaining)) return false;
            return true;
        }
        // (m - (input spatial dimension % m)) % m
        if (p->op != "Mod" || p->in.size() != 2 || !integers(p->in[1], &v) || v.size() != 1 || v[0] < 1) return false;
        const auto *sub = producer(p->in[0]);
        std::vector<int64_t> m;
        if (!sub || sub->op != "Sub" || sub->in.size() != 2 || !integers(sub->in[0], &m) || m != v) return false;
        const auto *mod = producer(sub->in[1]);
        if (!mod || mod->op != "Mod" || mod->in.size() != 2 || !integers(mod->in[1], &m) || m != v ||
            !spatial_dims(mod->in[0], &m) || (plan.grid.alignment != 1 && plan.grid.alignment != v[0])) return false;
        plan.grid.alignment = v[0];
        return true;
    }

    // A dynamic output crop must stop at the actual scaled input size.
    std::string crop_input;
    int crop_scale = 0;
    bool output_slice(const OnnxNode &n)
    {
        std::vector<int64_t> axes, dims, m;
        if (n.in.size() < 4 || !integers(n.in[3], &axes)) return false;
        std::string end = n.in[2];
        const auto *p = producer(end);
        if (p && p->op == "Unsqueeze" && !p->in.empty()) {
            end = p->in[0];
            p = producer(end);
        }
        int scale = 1;
        if (p && p->op == "Mul" && p->in.size() == 2) {
            if (!integers(p->in[1], &m) || m.size() != 1 || m[0] < 1 || m[0] > 4) return false;
            scale = (int)m[0];
            end = p->in[0];
        }
        if (!spatial_dims(end, &dims) || dims != axes ||
            (crop_scale && (crop_scale != scale || crop_input != canon(n.in[0])))) return false;
        crop_input = canon(n.in[0]);
        crop_scale = scale;
        return true;
    }

    bool pass_through_ok(const OnnxNode &n)
    {
        if (n.op == "Cast" && !float_cast(n)) return fail("Cast to a non-float type on the data path");
        if (n.op == "Pad") {
            if (n.in.size() < 2 || n.in[1].empty()) {
                const OnnxAttr *p = n.attr("pads");  // opset < 11
                if (p && std::any_of(p->ints.begin(), p->ints.end(), [](int64_t v) { return v != 0; }))
                    return fail("Pad by a fixed amount");
                return true;
            }
            const OnnxTensor *t = constant(n.in[1]);
            std::vector<int64_t> v;
            if (!t) {
                int remaining = 64;
                return zero_pad(n.in[1], remaining) || fail("unrecognized dynamic padding");
            }
            if (!t->ints(&v) || std::any_of(v.begin(), v.end(), [](int64_t x) { return x != 0; }))
                return fail("Pad by a fixed amount");
            return true;
        }
        if (n.op == "Slice") {
            if (n.in.size() < 3) return fail("Slice without starts/ends");
            const OnnxTensor *st = constant(n.in[1]), *en = constant(n.in[2]);
            std::vector<int64_t> s, e;
            if (!st || !st->ints(&s) || std::any_of(s.begin(), s.end(), [](int64_t x) { return x != 0; }))
                return fail("Slice that crops the start");
            if (n.in.size() > 4 && !n.in[4].empty()) {
                const OnnxTensor *sp = constant(n.in[4]);
                std::vector<int64_t> v;
                if (!sp || !sp->ints(&v) || std::any_of(v.begin(), v.end(), [](int64_t x) { return x != 1; }))
                    return fail("strided Slice");
            }
            if (en) {
                if (!en->ints(&e) || std::any_of(e.begin(), e.end(), [](int64_t x) { return x < (int64_t(1) << 30); }))
                    return fail("Slice by a fixed size");
            } else if (!output_slice(n)) {
                return fail("unrecognized dynamic crop");
            }
            return true;
        }
        return true;
    }

    // A static unshuffle and shuffle, when both present, must name the same feature grid.
    bool fixed_grid(int64_t h, int64_t w)
    {
        auto &grid = plan.grid;
        if (h <= 0 || w <= 0 || (grid.shuffle_h && (grid.shuffle_h != h || grid.shuffle_w != w))) return false;
        grid.shuffle_h = h;
        grid.shuffle_w = w;
        return true;
    }

    // Require [1,3,H/2,2,W/2,2] -> [1,12,H/2,W/2]. A 1x4 split has the same
    // element count and transpose permutation but puts different pixels in each channel.
    bool unshuffle_shapes(const std::string &first, const std::string &last)
    {
        std::vector<int64_t> a, b;
        if (integers(first, &a))
            return a.size() == 6 && a[0] == 1 && a[1] == 3 && a[3] == 2 && a[5] == 2 &&
                   integers(last, &b) && b == std::vector<int64_t>{1, 12, a[2], a[4]} && fixed_grid(a[2], a[4]);

        // Dynamic SPANF3 exports build both shapes from the padded input's dimensions.
        const auto *u = producer(first), *v = producer(last);
        if (!u || !v || u->op != "Concat" || v->op != "Concat" || u->in.size() != 6 || v->in.size() != 4)
            return false;
        auto literal = [&](const std::string &t, int value) {
            std::vector<int64_t> x;
            return integers(t, &x) && x.size() == 1 && x[0] == value;
        };
        auto dim = [&](std::string t, int axis, bool expanded = false) {
            const auto *p = producer(t);
            if (p && p->op == "Unsqueeze" && !p->in.empty()) t = p->in[0];
            if (axis < 2 && literal(t, axis == 0 ? 1 : (expanded ? 12 : 3))) return true;
            // C * 2 * 2 on the second reshape, H / 2 and W / 2 on both.
            for (int i = expanded ? 2 : (axis >= 2 ? 1 : 0); i > 0; --i) {
                p = producer(t);
                if (!p || p->op != (expanded ? "Mul" : "Div") || p->in.size() != 2 || !literal(p->in[1], 2))
                    return false;
                t = p->in[0];
            }
            std::vector<int64_t> axes;
            return input_dims(t, &axes) && axes.size() == 1 && axes[0] == axis;
        };
        return dim(u->in[0], 0) && dim(u->in[1], 1) && dim(u->in[2], 2) && literal(u->in[3], 2) &&
               dim(u->in[4], 3) && literal(u->in[5], 2) && dim(v->in[0], 0) && dim(v->in[1], 1, true) &&
               dim(v->in[2], 2) && dim(v->in[3], 3);
    }

    // Reshape -> Transpose(0,1,3,5,2,4) -> Reshape: PyTorch's pixel-unshuffle (CRD order).
    bool unshuffle_reshape(int i)
    {
        const OnnxNode &r1 = node(i);
        if (canon(r1.in[0]) != X) return fail("Reshape on the data path");
        const int t = sole(r1.out[0], "Transpose");
        if (t < 0) return fail("Reshape on the data path");
        const OnnxAttr *perm = node(t).attr("perm");
        if (!perm || perm->ints != std::vector<int64_t>{0, 1, 3, 5, 2, 4}) return fail("Reshape/Transpose that is not a pixel-unshuffle");
        const int r2 = sole(node(t).out[0], "Reshape");
        if (r2 < 0 || r1.in.size() != 2 || node(r2).in.size() != 2 || !unshuffle_shapes(r1.in[1], node(r2).in[1]))
            return fail("unsupported pixel-unshuffle shapes");
        used[i] = used[t] = used[r2] = true;
        unshuffled[canon(node(r2).out[0])] = 0;
        return true;
    }

    bool space_to_depth(int i)
    {
        const OnnxNode &n = node(i);
        if (canon(n.in[0]) != X || n.attr_i("blocksize", 0) != 2) return fail("SpaceToDepth other than 2x on the input");
        used[i] = true;
        unshuffled[canon(n.out[0])] = 1;
        return true;
    }

    // Conv weights OIHW -> [taps][cin][cout]; cin_from[k] / cout_from[n] pick the ONNX channel.
    bool weights(const OnnxNode &n, int k, PlanWeights *w, const std::vector<int> *cin_from, const std::vector<int> *cout_from)
    {
        const OnnxTensor *wt = n.in.size() > 1 ? constant(n.in[1]) : nullptr;
        std::vector<float> f, b;
        if (!wt || wt->dims.size() != 4 || wt->dims[2] != k || wt->dims[3] != k || !wt->floats(&f))
            return fail("Conv weights are not a constant " + std::to_string(k) + "x" + std::to_string(k) + " kernel");
        const int co = (int)wt->dims[0], ci = (int)wt->dims[1];  // bounded: floats() checked dims against the data
        if (co < 1 || ci < 1) return fail("Conv weights are empty");
        // the channel maps (from a pixel-unshuffle or a depth-to-space) must cover the tensor's channels
        if (cin_from && ((int)cin_from->size() != ci || std::any_of(cin_from->begin(), cin_from->end(), [&](int c) { return c < 0 || c >= ci; })))
            return fail("Conv input channels do not match the unshuffle");
        if (cout_from && ((int)cout_from->size() != co || std::any_of(cout_from->begin(), cout_from->end(), [&](int c) { return c < 0 || c >= co; })))
            return fail("Conv output channels do not match the depth-to-space");
        if (wt->dtype != ONNX_FLOAT16) plan.fp32_weights = true;
        if (n.in.size() > 2 && !n.in[2].empty()) {
            const OnnxTensor *bt = constant(n.in[2]);
            if (!bt || !bt->floats(&b) || (int)b.size() != co) return fail("Conv bias is not a constant");
        } else {
            b.assign(co, 0.f);
        }
        w->taps = k * k;
        w->cin = ci;
        w->cout = co;
        w->w.resize((size_t)k * k * ci * co);
        w->bias.resize(co);
        for (int o = 0; o < co; o++) {
            const int so = cout_from ? (*cout_from)[o] : o;
            w->bias[o] = b[so];
            for (int c = 0; c < ci; c++) {
                const int sc = cin_from ? (*cin_from)[c] : c;
                for (int t = 0; t < k * k; t++)
                    w->w[((size_t)t * ci + c) * co + o] = float_to_half_bits(f[(((size_t)so * ci + sc) * k * k) + t]);
            }
        }
        return true;
    }

    bool conv_attrs_ok(const OnnxNode &n, int k)
    {
        if (n.attr_i("group", 1) != 1) return fail("grouped Conv");
        const std::string ap = n.attr_s("auto_pad", "NOTSET");
        if (ap != "NOTSET" && !(ap == "SAME_UPPER" || ap == "SAME_LOWER")) return fail("Conv auto_pad " + ap);
        for (const char *a : {"strides", "dilations"}) {
            const OnnxAttr *v = n.attr(a);
            if (v && std::any_of(v->ints.begin(), v->ints.end(), [](int64_t x) { return x != 1; })) return fail(std::string("Conv ") + a + " != 1");
        }
        const OnnxAttr *p = n.attr("pads");
        const int64_t want = k / 2;
        if (ap == "NOTSET" && want && !p) return fail("3x3 Conv without padding");
        if (p && std::any_of(p->ints.begin(), p->ints.end(), [&](int64_t x) { return x != want; }))
            return fail("Conv padding other than 'same'");
        return true;
    }

    // Whether tensor t is the model output, directly or through a final Clip(0, 1).
    bool ends_output(const std::string &t)
    {
        if (t == Y) return true;
        std::string c;
        return clip01_after(t, &c, false) && c == Y;
    }

    // A Clip(0, 1) consuming t alone (bounds as inputs, opset 11+, or attributes): marks it used
    // (unless peek) and gives its output in *out.
    bool clip01_after(const std::string &t, std::string *out, bool mark = true)
    {
        const int c = sole(t, "Clip");
        if (c < 0) return false;
        const OnnxNode &n = node(c);
        float lo = n.attr_f("min", -3.4e38f), hi = n.attr_f("max", 3.4e38f);
        if (n.in.size() > 1 && !n.in[1].empty() && !scalar(n.in[1], &lo)) return false;
        if (n.in.size() > 2 && !n.in[2].empty() && !scalar(n.in[2], &hi)) return false;
        if (lo != 0.f || hi != 1.f) return false;
        if (mark) used[c] = true;
        *out = canon(n.out[0]);
        return true;
    }

    // The 3x3 conv kernel size of node n, from its weights.
    int kernel_of(const OnnxNode &n)
    {
        const OnnxTensor *w = n.in.size() > 1 ? constant(n.in[1]) : nullptr;
        return w && w->dims.size() == 4 && w->dims[2] == w->dims[3] ? (int)w->dims[2] : 0;
    }

    // Depth-to-space after the conv producing `o`: DepthToSpace, or PyTorch's pixel-shuffle as
    // Reshape -> Transpose(0,1,4,2,5,3) -> Reshape. Returns the nodes in *ns, the factor in *r,
    // and whether the channel order is DCR.
    bool depth_to_space_after(const std::string &o, std::vector<int> *ns, int *r, bool *dcr, std::string *out)
    {
        int d = sole(o, "DepthToSpace");
        if (d >= 0) {
            *r = (int)node(d).attr_i("blocksize", 0);
            const std::string mode = node(d).attr_s("mode", "DCR");
            if (mode != "DCR" && mode != "CRD") return false;
            *dcr = mode == "DCR";
            ns->push_back(d);
            *out = node(d).out[0];
            return true;
        }
        const int r1 = sole(o, "Reshape");
        if (r1 < 0) return false;
        const int t = sole(node(r1).out[0], "Transpose");
        if (t < 0) return false;
        const OnnxAttr *perm = node(t).attr("perm");
        if (!perm || perm->ints != std::vector<int64_t>{0, 1, 4, 2, 5, 3}) return false;
        const int r2 = sole(node(t).out[0], "Reshape");
        if (r2 < 0) return false;
        // The permutation alone also accepts rectangular subpixel grids.
        // Require concrete [N, C, r, r, H, W] and [N, C, rH, rW] shapes.
        if (node(r1).in.size() != 2 || node(r2).in.size() != 2) return false;
        const OnnxTensor *a = constant(node(r1).in[1]), *b = constant(node(r2).in[1]);
        std::vector<int64_t> u, v;
        if (!a || !b || !a->ints(&u) || !b->ints(&v) || u.size() != 6 || v.size() != 4 ||
            u[0] != 1 || u[1] != 3 || u[2] < 1 || u[2] > 4 || u[3] != u[2] ||
            u[4] <= 0 || u[5] <= 0 || v[0] != 1 || v[1] != 3 || v[2] <= 0 || v[3] <= 0 ||
            v[2] % u[2] || v[3] % u[2] || v[2] / u[2] != u[4] || v[3] / u[2] != u[5]) return false;
        if (!fixed_grid(u[4], u[5])) return false;
        *r = (int)u[2];
        *dcr = false;
        *ns = {r1, t, r2};
        *out = node(r2).out[0];
        return true;
    }

    void set_norm(PlanStep *st) const
    {
        st->in_norm = plan.in_norm;
        for (int k = 0; k < 3; k++) {
            st->in_mean[k] = norm_mean[k];
            st->in_scale[k] = norm_scale[k];
        }
    }

    bool conv(int i)
    {
        const OnnxNode &n = node(i);
        const int k = kernel_of(n);
        if (k != 3) return fail(k == 1 ? "1x1 Conv outside a concat or attention" : "Conv kernel other than 3x3");
        if (!conv_attrs_ok(n, 3)) return false;
        used[i] = true;

        PlanStep st;
        st.kind = PlanStep::CONV;
        const std::string s = canon(n.in[0]);
        std::vector<int> cin_from;
        const std::vector<int> *cin_map = nullptr;
        if (s == X) {
            st.in = (int)Input::NCHW3;
            st.src = kModelInput;
            set_norm(&st);
        } else if (unshuffled.count(s)) {
            st.in = (int)Input::NCHW3Unshuffle2;
            st.src = kModelInput;
            set_norm(&st);
            plan.unshuffle = 2;
            if (unshuffled[s] == 1) {  // SpaceToDepth (DCR): ONNX channel (ry*2+rx)*3 + c
                for (int u = 0; u < 12; u++) cin_from.push_back(((u % 4) / 2 * 2 + u % 2) * 3 + u / 4);
                cin_map = &cin_from;
            }
        } else if (feat.count(s)) {
            st.in = (int)Input::NHWC;
            st.src = feat[s];
        } else {
            return fail("Conv input is not the model input or a supported tensor");
        }

        const std::string o = canon(n.out[0]);
        int r = 0;
        bool dcr = false;
        std::vector<int> d2s;
        std::string d2s_out;
        const OnnxTensor *wt0 = constant(n.in[1]);
        // a last conv of 3 channels whose output is the model's (1x, no depth-to-space)
        const bool rgb_out = wt0 && wt0->dims.size() == 4 && wt0->dims[0] == 3 && ends_output(o);
        if (rgb_out || depth_to_space_after(o, &d2s, &r, &dcr, &d2s_out)) {
            // last conv -> depth-to-space -> output (+ the nearest-upsampled input) (-> Clip(0, 1))
            const OnnxTensor *wt = wt0;
            if (!wt || wt->dims.size() != 4 || wt->count() == OnnxTensor::kBadCount) return fail("Conv weights are not a constant");
            const int co = (int)wt->dims[0];
            if (rgb_out) {
                r = 1;
                d2s_out = o;
            }
            if (r == 0) r = co == 3 ? 1 : co == 12 ? 2 : co == 27 ? 3 : co == 48 ? 4 : 0;
            if (r < 1 || r > 4 || co != 3 * r * r) return fail("depth-to-space other than 1x-4x to RGB");
            std::vector<int> cout_from;
            for (int u = 0; u < co; u++) {
                const int c = u / (r * r), ry = (u / r) % r, rx = u % r;
                cout_from.push_back(dcr ? (ry * r + rx) * 3 + c : u);
            }
            if (!weights(n, 3, &st.w, cin_map, &cout_from)) return false;
            for (int d : d2s) used[d] = true;
            st.out = (int)depth_to_space_output(r);
            st.dst = kModelOutput;
            std::string dout = canon(d2s_out);
            // a final Clip(0, 1), straight after the depth-to-space
            if (dout != Y && clip01_after(dout, &dout)) st.out_clamp = true;
            if (dout != Y) {
                const int a = sole(dout, "Add");
                if (a < 0) return fail("depth-to-space output is not the model output");
                std::string aout = canon(node(a).out[0]);
                if (aout != Y && !clip01_after(aout, &aout)) return fail("depth-to-space output is not the model output");
                if (aout != Y) return fail("depth-to-space output is not the model output");
                if (st.out_clamp) return fail("the output adds the input after a clamp");
                st.out_clamp = canon(node(a).out[0]) != Y;
                const std::string z = other(a, dout);
                auto pz = prod.find(z);
                if (r == 1 && canon(z) == X) {
                    // a 1x skip: the input itself (no Resize)
                } else {
                    if (z.empty() || pz == prod.end() || node(pz->second).op != "Resize")
                        return fail("the output adds something other than the upsampled input");
                    const OnnxNode &rz = node(pz->second);
                    if (canon(rz.in[0]) != X || !nearest_replicates(rz, r))
                        return fail("the output adds an input upsampled other than nearest by pixel replication");
                    // exactly r on H and W at every input size (the Add broadcasts, so its shapes prove
                    // nothing)
                    if (!rd) rd.reset(new onnxread::Reader(g));
                    if (!static_eval::resize_by(*rd, rz, r, 3, [&](const std::string &t) { return canon(t) == X; }))
                        return fail("the output adds an input upsampled by other than the model's scale");
                    used[pz->second] = true;
                }
                if (plan.in_norm) return fail("the output adds the input, which the model normalizes");
                used[a] = true;
                st.resid = kModelInput;
            }
            plan.out_clamp = st.out_clamp;
            plan.depth_to_space = r;
            st.cin = st.w.cin;
            st.cout = st.w.cout;
            plan.steps.push_back(st);
            return true;
        }

        if (!weights(n, 3, &st.w, cin_map, nullptr)) return false;
        st.cin = st.w.cin;
        st.cout = st.w.cout;
        if (st.src >= 0 && plan.channels[st.src] != st.cin) return fail("Conv input channels do not match");

        // SPAN gates: the conv output o and the block input x
        int a = one_of_two(o, "Add");
        if (a >= 0) {
            const std::string x = other(a, o);
            const std::string ao = canon(node(a).out[0]);
            const int m = sole(ao, "Mul");
            const int k1 = one_of_two(o, "Conv"), sg = one_of_two(o, "Sigmoid");
            if (m >= 0 && feat.count(x) && plan.channels[feat[x]] == st.cout) {
                // tanh(1x1 conv(o))
                if (k1 >= 0 && kernel_of(node(k1)) == 1 && conv_attrs_ok(node(k1), 1)) {
                    const int th = sole(node(k1).out[0], "Tanh");
                    if (th >= 0 && other(m, ao) == canon(node(th).out[0])) {
                        if (!weights(node(k1), 1, &st.att, nullptr, nullptr)) return false;
                        if (st.att.cin != st.cout || st.att.cout != st.cout) return fail("attention conv is not cout -> cout");
                        used[a] = used[k1] = used[th] = used[m] = true;
                        st.gate = (int)Gate::Tanh1x1;
                        st.resid = feat[x];
                        st.dst = new_feat(node(m).out[0], st.cout);
                        plan.steps.push_back(st);
                        return true;
                    }
                }
                // sigmoid(o) - 0.5
                if (sg >= 0) {
                    const int sub = sole(node(sg).out[0], "Sub");
                    float half = 0.f;
                    if (sub >= 0 && canon(node(sub).in[0]) == canon(node(sg).out[0]) && scalar(node(sub).in[1], &half) &&
                        half == 0.5f && other(m, ao) == canon(node(sub).out[0])) {
                        used[a] = used[sg] = used[sub] = used[m] = true;
                        st.gate = (int)Gate::SigmoidHalf;
                        st.resid = feat[x];
                        st.dst = new_feat(node(m).out[0], st.cout);
                        plan.steps.push_back(st);
                        return true;
                    }
                }
            }
        }
        a = sole(o, "Add");
        if (a >= 0) {
            const std::string x = other(a, o);
            if (feat.count(x) && plan.channels[feat[x]] == st.cout) {
                used[a] = true;
                st.gate = (int)Gate::Residual;
                st.resid = feat[x];
                st.dst = new_feat(node(a).out[0], st.cout);
                plan.steps.push_back(st);
                return true;
            }
        }

        // activation; if the pre-activation tensor is used elsewhere too, it is computed by a
        // second, plain copy of the conv
        const std::vector<int> &oc = consumers(o);
        int act_node = -1, mul = -1;
        for (int c : oc) {
            if (used[c]) continue;
            const std::string &op = node(c).op;
            if (op == "Relu" || op == "PRelu" || op == "LeakyRelu") { act_node = c; break; }
            if (op == "Sigmoid") {
                const int mm = sole(node(c).out[0], "Mul");
                if (mm >= 0 && other(mm, node(c).out[0]) == o) { act_node = c; mul = mm; break; }
            }
        }
        if (act_node >= 0) {
            const OnnxNode &an = node(act_node);
            std::string aout = an.out[0];
            if (an.op == "Relu") st.act = (int)Act::Relu;
            if (an.op == "Sigmoid") { st.act = (int)Act::SiLU; aout = node(mul).out[0]; }
            if (an.op == "PRelu" || an.op == "LeakyRelu") {
                st.act = (int)Act::PRelu;
                if (an.op == "LeakyRelu") {
                    const OnnxAttr *al = an.attr("alpha");
                    st.w.slope.assign(st.cout, al ? al->f : 0.01f);
                } else {
                    const OnnxTensor *sl = an.in.size() > 1 ? constant(an.in[1]) : nullptr;
                    std::vector<float> v;
                    if (!sl || !sl->floats(&v) || (v.size() != 1 && (int)v.size() != st.cout)) return fail("PRelu slope is not per channel");
                    st.w.slope.resize(st.cout);
                    for (int c = 0; c < st.cout; c++) st.w.slope[c] = v.size() == 1 ? v[0] : v[c];
                }
            }
            const size_t others = oc.size() - (mul >= 0 ? 2 : 1);
            if (others > 0) {
                PlanStep pre = st;
                pre.act = (int)Act::None;
                pre.w.slope.clear();
                pre.dst = new_feat(o, st.cout);
                plan.steps.push_back(pre);
            }
            used[act_node] = true;
            if (mul >= 0) used[mul] = true;
            st.dst = new_feat(aout, st.cout);
            plan.steps.push_back(st);
            return true;
        }

        st.dst = new_feat(o, st.cout);
        plan.steps.push_back(st);
        return true;
    }

    bool concat(int i)
    {
        const OnnxNode &n = node(i);
        const int64_t axis = n.attr_i("axis", 0);
        if (axis != 1 && axis != -3) return fail("Concat on an axis other than channels");
        const int ns = (int)n.in.size();
        if (ns < 2 || ns > 4) return fail("Concat of " + std::to_string(ns) + " tensors");
        PlanStep st;
        st.kind = PlanStep::CONCAT;
        st.nsrc = ns;
        for (int k = 0; k < ns; k++) {
            const std::string s = canon(n.in[k]);
            if (!feat.count(s)) return fail("Concat input is not a supported tensor");
            st.srcs[k] = feat[s];
            if (k && plan.channels[st.srcs[k]] != plan.channels[st.srcs[0]]) return fail("Concat of different channel counts");
        }
        st.c = plan.channels[st.srcs[0]];
        const int k1 = sole(n.out[0], "Conv");
        if (k1 < 0 || kernel_of(node(k1)) != 1 || !conv_attrs_ok(node(k1), 1)) return fail("Concat not followed by a 1x1 Conv");
        if (!weights(node(k1), 1, &st.w, nullptr, nullptr)) return false;
        if (st.w.cin != ns * st.c || st.w.cout != st.c) return fail("concat 1x1 Conv is not n*c -> c");
        st.cin = st.w.cin;
        st.cout = st.w.cout;
        used[i] = used[k1] = true;
        st.dst = new_feat(node(k1).out[0], st.c);
        plan.steps.push_back(st);
        return true;
    }

    bool run()
    {
        if (!analyse()) return false;
        for (int i : data_nodes) {
            if (used[i]) continue;
            const std::string &op = node(i).op;
            bool ok;
            if (op == "Conv") ok = conv(i);
            else if (op == "Concat") ok = concat(i);
            else if (op == "Reshape") ok = unshuffle_reshape(i);
            else if (op == "SpaceToDepth") ok = space_to_depth(i);
            else ok = fail("unsupported op " + op + " on the data path");
            if (!ok) return fail("unsupported pattern at " + op + " " + node(i).name);
        }
        for (int i : data_nodes)
            if (!used[i]) return fail("op " + node(i).op + " " + node(i).name + " is not part of a supported pattern");
        bool out = false;
        for (const PlanStep &s : plan.steps) out = out || s.dst == kModelOutput;
        if (!out) return fail("the model does not end in a depth-to-space to RGB");
        if (plan.steps.back().dst != kModelOutput) return fail("ops after the output conv");
        if (crop_scale && (crop_input != Y || crop_scale * plan.unshuffle != plan.depth_to_space))
            return fail("dynamic crop changes the output size");
        return true;
    }
};

// The narrowest of the backend's kernel widths that holds c channels (c itself above them all)
int kernel_width(int c, const std::vector<int> &widths)
{
    for (int w : widths)
        if (c <= w) return w;
    return c;
}

// w over cin2 inputs (old input c at cin_to[c]) and cout2 outputs, the added ones zero
void remap(PlanWeights &w, const std::vector<int> &cin_to, int cin2, int cout2)
{
    std::vector<uint16_t> nw((size_t)w.taps * cin2 * cout2, 0);
    for (int t = 0; t < w.taps; t++)
        for (int c = 0; c < w.cin; c++)
            for (int o = 0; o < w.cout; o++)
                nw[((size_t)t * cin2 + cin_to[c]) * cout2 + o] = w.w[((size_t)t * w.cin + c) * w.cout + o];
    w.w.swap(nw);
    w.bias.resize(cout2, 0.f);
    if (!w.slope.empty()) w.slope.resize(cout2, 0.f);
    w.cin = cin2;
    w.cout = cout2;
}

std::vector<int> iota_map(int n, int groups = 1, int stride = 0)
{
    std::vector<int> m((size_t)n * groups);
    for (int k = 0; k < groups; k++)
        for (int j = 0; j < n; j++) m[(size_t)k * n + j] = k * stride + j;
    return m;
}

// Feature maps narrower than a kernel width (SuperUltraCompact's 24 channels) widened with zero
// weights: the added channels are 0 after every conv (zero weights and bias), activation (each
// maps 0 to 0) and SPAN gate (x + o = 0; tanh(0) and sigmoid(0) - 0.5 are 0), and the zero rows of
// the next conv's weights add nothing from them. The model's own widths stay in model_channels.
void widen(Plan &p, std::vector<int> widths)
{
    // the widths that are not multiples of 16 (CUDA's 24) have no concat or tanh-gate kernels
    bool k16 = false;
    for (const PlanStep &s : p.steps) k16 = k16 || s.kind == PlanStep::CONCAT || s.gate == (int)Gate::Tanh1x1;
    if (k16)
        widths.erase(std::remove_if(widths.begin(), widths.end(), [](int w) { return w % 16 != 0; }), widths.end());
    std::sort(widths.begin(), widths.end());
    std::vector<int> wide(p.channels.size());
    bool any = false;
    for (size_t i = 0; i < p.channels.size(); i++) {
        wide[i] = kernel_width(p.channels[i], widths);
        any = any || wide[i] != p.channels[i];
    }
    if (!any) return;
    for (PlanStep &s : p.steps) {
        if (s.kind == PlanStep::CONCAT) {
            const int c2 = wide[s.srcs[0]];
            remap(s.w, iota_map(s.c, s.nsrc, c2), s.nsrc * c2, c2);
            s.c = c2;
            s.cin = s.w.cin;
            s.cout = s.w.cout;
            continue;
        }
        const int cin2 = s.src >= 0 ? wide[s.src] : s.cin, cout2 = s.dst >= 0 ? wide[s.dst] : s.cout;
        if (cin2 == s.cin && cout2 == s.cout) continue;
        remap(s.w, iota_map(s.cin), cin2, cout2);
        if (s.gate == (int)Gate::Tanh1x1) remap(s.att, iota_map(s.att.cin), cout2, cout2);
        s.cin = cin2;
        s.cout = cout2;
    }
    p.model_channels = p.channels;
    p.channels = wide;
}

}  // namespace

bool lower(const OnnxGraph &g, Plan *plan, std::string *why, const std::vector<int> &widths)
{
    *plan = Plan{};
    Lowerer l(g, *plan);
    if (l.run()) {
        widen(*plan, widths);
        return true;
    }
    if (why) *why = l.why;
    *plan = Plan{};
    return false;
}

std::string describe(const Plan &p)
{
    return describe(p, p.steps.size());
}

std::string describe(const Plan &p, size_t kernel_count)
{
    auto list = [](const std::vector<int> &v) {
        std::set<int> cs(v.begin(), v.end());
        std::string s;
        for (int c : cs) s += (s.empty() ? "" : "/") + std::to_string(c);
        return s;
    };
    std::string ch = list(p.model_channels.empty() ? p.channels : p.model_channels);
    if (!p.model_channels.empty()) ch += " ch padded to " + list(p.channels);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%zu kernels, %s ch%s%s, depth-to-space %d%s", kernel_count, ch.c_str(),
                  p.in_norm ? ", input normalized" : "", p.unshuffle > 1 ? ", pixel-unshuffle 2" : "", p.depth_to_space,
                  p.fp32_weights ? ", fp32 model computed in fp16" : "");
    return buf;
}

}  // namespace ajinative
