// native/recbackbone.cpp — see recbackbone.h.
#include "native/recbackbone.h"

#include <map>
#include <set>

#include "native/executor.h"
#include "native/framenet.h"
#include "native/imgnet.h"
#include "native/lower.h"
#include "native/onnx_graph.h"

namespace ajinative {

std::unique_ptr<ImgNet> build_fdat(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why);
std::unique_ptr<ImgNet> build_hat(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why);
std::unique_ptr<ImgNet> build_dat(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why);
std::unique_ptr<ImgNet> build_flashrelay_tiny(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why);

namespace {

bool no(std::string *why, const std::string &m)
{
    if (why) *why = m;
    return false;
}

// A lowered conv net (SPANF3) split at its first conv (shallow features) and its last (the tail).
class LoweredBackbone : public RecBackbone {
public:
    std::unique_ptr<Executor> ex;
    int w = 0, h = 0, C = 0, CS = 0, u = 1, sc = 1;
    int shallow = -1, deep_id = -1;
    std::string what;

    int channels() const override { return C; }
    int feat_stride() const override { return CS; }
    int trunk_stride() const override { return u; }
    int scale() const override { return sc; }
    cudaError_t rec_shallow(const void *in, cudaStream_t s) override { return ex->run(in, nullptr, w, h, s, 0, 1); }
    cudaError_t rec_body(cudaStream_t s) override { return ex->run(nullptr, nullptr, w, h, s, 1, ex->step_count() - 1); }
    cudaError_t rec_tail(void *out, cudaStream_t s) override
    {
        return ex->run(nullptr, out, w, h, s, ex->step_count() - 1, ex->step_count());
    }
    void *feat() override { return ex->feature(shallow); }
    const void *deep() override { return ex->feature(deep_id); }
    std::string rec_describe() const override { return what; }
    size_t rec_device_bytes() const override { return ex->device_bytes(); }
};

std::unique_ptr<RecBackbone> lowered(const OnnxGraph &g, int w, int h, cudaStream_t s, std::string *why)
{
    Plan plan;
    if (!lower(g, &plan, why, kernel_widths_cuda())) return nullptr;
    const size_t n = plan.steps.size();
    if (n < 3) return no(why, "lowered backbone: too few steps"), nullptr;
    const PlanStep &first = plan.steps.front(), &last = plan.steps.back();
    // the shallow features: the first conv's output, read again past the body (SPANF3's conv_cat) so
    // the plan keeps its buffer to the end; the deep ones the tail's input
    if (first.kind != PlanStep::CONV || first.src != kModelInput || first.dst < 0 || last.kind != PlanStep::CONV ||
        last.dst != kModelOutput || last.src < 0 || plan.steps[n - 2].dst != last.src)
        return no(why, "lowered backbone: not a stem, body and tail"), nullptr;
    for (size_t i = 1; i < n; i++) {
        const PlanStep &st = plan.steps[i];
        if (st.src == kModelInput || st.resid == kModelInput) return no(why, "lowered backbone: the body reads the input"), nullptr;
        for (int k : st.srcs)
            if (k == kModelInput) return no(why, "lowered backbone: the body reads the input"), nullptr;
    }
    if (plan.channels[first.dst] != plan.channels[last.src]) return no(why, "lowered backbone: feature widths"), nullptr;
    auto b = std::make_unique<LoweredBackbone>();
    b->ex = video_executor(plan, w, h, s, why, SpanPrecision::Default, &b->what);
    if (!b->ex) return nullptr;
    b->w = w;
    b->h = h;
    b->u = plan.unshuffle;
    b->sc = plan.depth_to_space / plan.unshuffle;
    b->shallow = first.dst;
    b->deep_id = last.src;
    b->C = plan.model_channels.empty() ? plan.channels[first.dst] : plan.model_channels[first.dst];
    b->CS = plan.channels[first.dst];
    if (!b->feat() || !b->deep() || b->feat() == b->deep()) return no(why, "lowered backbone: feature buffers"), nullptr;
    return b;
}

}  // namespace

std::unique_ptr<RecBackbone> RecBackbone::create(const OnnxGraph &g, int w, int h, cudaStream_t s, std::string *why)
{
    std::string w0, w1, w2, w3;
    std::unique_ptr<ImgNet> n = build_flashrelay_tiny(g, w, h, s, &w0);
    if (!n) n = build_fdat(g, w, h, s, &w1);
    if (!n) n = build_hat(g, w, h, s, &w2);
    if (!n) n = build_dat(g, w, h, s, &w3);
    if (n) {
        if (auto *b = dynamic_cast<RecBackbone *>(n.get())) {
            n.release();
            return std::unique_ptr<RecBackbone>(b);
        }
        return no(why, "backbone family has no recurrent split"), nullptr;
    }
    std::string w4;
    if (auto b = lowered(g, w, h, s, &w4)) return b;
    if (why) *why = "flashrelay tiny: " + w0 + "; fdat: " + w1 + "; hat: " + w2 + "; dat: " + w3 + "; lowered: " + w4;
    return nullptr;
}

bool recurrent_backbone_graph(const OnnxGraph &g, OnnxGraph *sisr, std::string *why)
{
    // the fusion: Add(feat, fuse_in(...)) -> feat
    const OnnxNode *fuse = nullptr;
    for (const OnnxNode &n : g.nodes)
        if (n.op == "Conv" && n.name.find("fuse_in") != std::string::npos) fuse = &n;
    if (!fuse || fuse->out.empty()) return no(why, "no fuse_in conv");
    const OnnxNode *add = nullptr;
    for (const OnnxNode &n : g.nodes)
        if (n.op == "Add" && n.in.size() == 2 && (n.in[0] == fuse->out[0] || n.in[1] == fuse->out[0])) {
            if (add) return no(why, "fuse_in feeds two Adds");
            add = &n;
        }
    if (!add) return no(why, "no fusion Add");
    const std::string feat = add->in[0] == fuse->out[0] ? add->in[1] : add->in[0], fused = add->out[0];
    std::string x, y;
    for (const std::string &i : g.inputs)
        if (i == "x_t") x = i;
    for (const std::string &o : g.outputs)
        if (o == "y_t") y = o;
    if (x.empty() || y.empty()) return no(why, "no x_t input / y_t output");
    // the cone of y_t, with the fused features read as the shallow ones
    std::map<std::string, size_t> producer;
    for (size_t i = 0; i < g.nodes.size(); i++)
        for (const std::string &o : g.nodes[i].out)
            if (!o.empty()) producer[o] = i;
    std::set<size_t> keep;
    std::vector<std::string> todo{y};
    std::set<std::string> seen;
    while (!todo.empty()) {
        std::string t = todo.back();
        todo.pop_back();
        if (t == fused) t = feat;
        if (t.empty() || !seen.insert(t).second) continue;
        auto it = producer.find(t);
        if (it == producer.end()) {
            if (g.inits.count(t) || t == x) continue;
            return no(why, "y_t depends on input " + t + " beyond x_t");
        }
        keep.insert(it->second);
        for (const std::string &i : g.nodes[it->second].in) todo.push_back(i);
    }
    sisr->nodes.clear();
    for (size_t i = 0; i < g.nodes.size(); i++) {
        if (!keep.count(i)) continue;
        OnnxNode n = g.nodes[i];
        for (std::string &i2 : n.in)
            if (i2 == fused) i2 = feat;
        sisr->nodes.push_back(std::move(n));
    }
    sisr->inits.clear();
    for (const OnnxNode &n : sisr->nodes)
        for (const std::string &i : n.in)
            if (auto it = g.inits.find(i); it != g.inits.end()) sisr->inits.insert(*it);
    sisr->inputs = {x};
    sisr->outputs = {y};
    return true;
}

}  // namespace ajinative
