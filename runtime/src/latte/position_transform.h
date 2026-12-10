// Conservative proof for register-mode vertex shaders. Recognize a matrix times one
// common input vector at POS0, then apply the same proof to the input vector.
#pragma once

#include "latte/replay_export_flow.h"

#include <algorithm>
#include <array>
#include <vector>

namespace cafe::latte {

class PositionTransformAnalysis {
    using Vec = std::array<int, 4>;
    // Negative IDs encode direct constant-file components. Zero denotes an
    // unsupported expression. Other IDs identify values, including PV/PS copies.
    enum Kind { Unknown, One, Fixed, Attribute, Add, Multiply };
    struct Node { Kind kind; int a = 0, b = 0; ReplayRows deps{}; };
    const ExportFlow* flow_ = nullptr; // non-null only for the wider proof
    ProofReason reason_ = ProofReason::Matrix;
    unsigned visits_ = 0;
    bool reject(ProofReason why) { reason_ = why; return false; }
    // Negative source IDs encode the component. Higher banks of IDs denote
    // distinct proven AR definitions, never aliases for direct coefficients.
    ReplayRows dependencies(int value) const {
        if (value == 0) return ~ReplayRows{};
        if (value > 0) return nodes_[value].deps;
        const unsigned row = static_cast<unsigned>(-1 - value) / 4;
        if (row >= 256) return flow_->domains[row / 256 - 1] << (row % 256);
        return ReplayRows{}.set(row);
    }
    std::vector<Node> nodes_{{Unknown}, {One}, {Fixed}};
    Vec gpr_[128]{};
    std::array<int, 5> previous_{};
    int node(Kind kind, int a = 0, int b = 0) {
        // Input unpacking/scaling using only attributes and shader immediates cannot
        // introduce a uniform dependency. Keep each resulting value's own ID.
        if ((kind == Add || kind == Multiply) && a > 0 && b > 0 &&
            (nodes_[a].kind == Attribute || nodes_[b].kind == Attribute) &&
            nodes_[a].kind <= Attribute && nodes_[b].kind <= Attribute) kind = Attribute;
        Node n{kind, a, b};
        if (flow_ && (kind == Add || kind == Multiply)) n.deps = dependencies(a) | dependencies(b);
        nodes_.push_back(n);
        return static_cast<int>(nodes_.size() - 1);
    }

    int source(const AluSource& s, const AluGroup& group) const {
        using namespace isa::alu;
        if (s.abs || s.neg || (s.rel && (!flow_ || s.sel < kConstFile))) return 0;
        if (s.sel <= kGprLast) return gpr_[s.sel][s.chan];
        if (s.sel >= kConstFile) {
            unsigned row = s.sel - kConstFile;
            if (s.rel) {
                const auto it = flow_->source_bank.find(&s);
                if (it == flow_->source_bank.end()) return 0; // unused operand
                row += it->second * 256;
            }
            return -1 - static_cast<int>(row * 4 + s.chan);
        }
        if (s.sel == kPv) return previous_[s.chan];
        if (s.sel == kPs) return previous_[4];
        if (s.sel == kImm1 || (s.sel == kLiteral && group.literals[s.chan] == 0x3f800000)) return 1;
        if (s.sel >= kImm0 && s.sel <= kLiteral) return 2;
        return 0;
    }

    bool group(const AluGroup& g) {
        using namespace isa::alu;
        std::array<int, 5> result{};
        std::array<bool, 5> writes{};
        int dot = 0;
        unsigned dot_mask = 0;
        for (const auto& in : g.instructions) {
            if (in.dst_rel) return reject(ProofReason::Relative);
            if (in.pred_sel || in.update_exec_mask || in.update_pred) return reject(ProofReason::Predicate);
            for (unsigned i = 0; i < in.info->sources; ++i) {
                if (in.src[i].rel && !flow_) return reject(in.src[i].sel >= kConstFile ? ProofReason::Palette : ProofReason::Relative);
            }
            if (!in.op3 && in.opcode == op2_code::kNop) continue;
            writes[in.slot] = true;
            const int x = source(in.src[0], g), y = source(in.src[1], g);
            int& v = result[in.slot];
            if (!in.op3 && (in.info->flags & kReduction)) {
                if (in.slot >= 4) return false;
                if (in.opcode == op2_code::kDot4 || in.opcode == op2_code::kDot4Ieee) {
                    const int term = node(Multiply, x, y);
                    dot = dot_mask ? node(Add, dot, term) : term;
                    dot_mask |= 1u << in.slot;
                }
            } else if (!in.clamp && !in.omod) {
                if (in.op3) {
                    if (in.opcode == op3_code::kMulAdd || in.opcode == op3_code::kMulAddIeee || in.opcode == op3_code::kFma)
                        v = node(Add, node(Multiply, x, y), source(in.src[2], g));
                } else {
                    switch (in.opcode) {
                    case op2_code::kMov: v = x; break;
                    case op2_code::kAdd: v = node(Add, x, y); break;
                    case op2_code::kMul: case op2_code::kMulIeee: v = node(Multiply, x, y); break;
                    }
                }
            }
        }
        if (dot_mask && dot_mask != 15) return false;
        // All five inputs see the pre-group state. Masked writes still update PV/PS.
        for (const auto& in : g.instructions) {
            if (!writes[in.slot]) continue;
            int v = result[in.slot];
            if (dot_mask && in.slot < 4 && !in.omod && !in.clamp) v = dot;
            previous_[in.slot] = v;
            if (in.write) gpr_[in.dst_gpr][in.dst_chan] = v;
        }
        return true;
    }

    struct Term { int coefficient, input; };
    bool terms(int value, std::array<Term, 4>& row, unsigned& used, unsigned depth = 0) const {
        if (!value || used == 4 || depth > 4) return false;
        int coeff = value, input = 1; // bare translation coefficient has homogeneous input 1
        if (value > 0) {
            const Node& n = nodes_[value];
            if (n.kind == Add) return terms(n.a, row, used, depth + 1) && terms(n.b, row, used, depth + 1);
            if (n.kind != Multiply) return false;
            coeff = n.a;
            input = n.b;
            if (coeff >= 0) std::swap(coeff, input);
            if (coeff >= 0 || input <= 0) return false;
        }
        row[used++] = {-1 - coeff, input};
        return true;
    }

    bool matrix(const Vec& out, ReplayRows& mask, unsigned depth = 0) {
        if (depth == 8) return false;
        const unsigned rows = out[3] == 1 ? 3u : 4u;
        std::array<Term, 4> row[4]{};
        int base = 1024;
        for (unsigned i = 0; i < rows; ++i) {
            unsigned n = 0;
            if (!terms(out[i], row[i], n) || n != 4) return reject(i == 3 ? ProofReason::MissingW : ProofReason::Matrix);
            for (const auto& term : row[i]) base = std::min(base, term.coefficient / 4);
        }
        for (bool transpose : {false, true}) {
            // A transposed 3-row result would leave an unrelated w lane in every selected register.
            if (transpose && rows != 4) continue;
            Vec inputs{};
            bool fits = true;
            for (unsigned i = 0; i < rows; ++i) {
                unsigned seen = 0;
                for (const auto& t : row[i]) {
                    const int delta = t.coefficient - base * 4;
                    const unsigned axis = transpose ? delta / 4 : delta % 4;
                    const unsigned output = transpose ? delta % 4 : delta / 4;
                    if (output != i || axis >= 4 || (seen & (1u << axis)) ||
                        (i && inputs[axis] != t.input)) { fits = false; break; }
                    seen |= 1u << axis;
                    inputs[axis] = t.input;
                }
                if (!fits) break;
            }
            if (!fits) continue;
            bool attributes = true;
            for (unsigned i = 0; i < 4; ++i) {
                if (nodes_[inputs[i]].kind != Attribute && !(i == 3 && inputs[i] == 1)) attributes = false;
            }
            if (inputs[0] == inputs[1] || inputs[0] == inputs[2] || inputs[1] == inputs[2]) continue;
            if (!attributes && !matrix(inputs, mask, depth + 1)) { reason_ = ProofReason::Inputs; continue; }
            for (unsigned i = 0; i < rows; ++i) mask.set(base + i);
            return true;
        }
        return false;
    }

    struct Leaf { int value; Term term; };
    using Sum = std::vector<Leaf>;
    bool flatten(int value, Sum& sum, unsigned depth = 0) const {
        if (depth > 16 || sum.size() >= 16) return false;
        if (value > 0 && nodes_[value].kind == Add) {
            return flatten(nodes_[value].a, sum, depth + 1) && flatten(nodes_[value].b, sum, depth + 1);
        }
        std::array<Term,4> term{};
        unsigned n = 0;
        sum.push_back({value, terms(value, term, n) ? term[0] : Term{-1, 0}});
        return true;
    }

    ReplayRows candidate_rows(int base, unsigned count) const {
        if (base < 0 || (base % 256) + count > 256) return {};
        ReplayRows one;
        for (unsigned i = 0; i < count; ++i) one.set((base % 256) + i);
        if (base < 256) return one;
        ReplayRows palette;
        const auto& offsets = flow_->domains[base / 256 - 1];
        for (unsigned i = 0; i < 256; ++i) if (offsets[i]) {
            if ((one >> (256-i)).any() || (palette & (one << i)).any()) return {};
            palette |= one << i;
        }
        // Dynamic entries may be shared with a different use at the same address.
        if ((palette & (flow_->static_reads | flow_->other)).any()) return {};
        return palette;
    }

    bool fit(const std::array<Sum,4>& sums, const Vec& out, unsigned rows, bool transpose,
             int base, ReplayRows& mask, unsigned depth) {
        const ReplayRows candidate = candidate_rows(base, rows);
        if (candidate.none()) return false;
        Vec inputs{};
        ReplayRows residual;
        for (unsigned lane = 0; lane < rows; ++lane) {
            unsigned seen = 0;
            for (const Leaf& leaf : sums[lane]) {
                const int c = leaf.term.coefficient - base * 4;
                if (c < 0 || c >= 16 || static_cast<unsigned>(transpose ? c%4 : c/4) != lane) {
                    residual |= dependencies(leaf.value);
                    continue;
                }
                const unsigned axis = transpose ? c/4 : c%4;
                if ((seen & (1u << axis)) || (lane && inputs[axis] != leaf.term.input)) return false;
                seen |= 1u << axis;
                inputs[axis] = leaf.term.input;
            }
            if (seen != 15) return false;
        }
        if (rows == 3 && out[3] != 1 && out[3] != out[2]) {
            // Separate W is allowed only if independent of these XYZ rows and
            // the next would-be fourth matrix row. Never truncate a failed 4x4.
            if (out[3] == 0 || (dependencies(out[3]) & candidate).any()) return false;
            if (base % 256 + 3 < 256 && (dependencies(out[3]) & dependencies(-1 - (base + 3) * 4)).any()) return false;
            residual |= dependencies(out[3]);
        }
        ReplayRows extra = residual;
        for (unsigned i = 0; i < 4; ++i) {
            if (inputs[i] <= 0 || (i < 3 && inputs[i] <= 2)) return false;
            extra |= dependencies(inputs[i]);
        }
        if ((extra & candidate).any() || inputs[0] == inputs[1] || inputs[0] == inputs[2] || inputs[1] == inputs[2])
            return false;
        // Even if the input contains other uniforms, the complete outer matrix is
        // proven. Authorize inner rows only if their own product is recognized.
        ReplayRows inner;
        if (depth < 7 && widened_matrix(inputs, inner, depth + 1)) {
            // An extra additive operand outside the inner product must stay current.
            if ((inner & residual).none()) mask |= inner;
        }
        mask |= candidate;
        return true;
    }
    // A skinned position may be a sum of matrix results scaled by separate vertex
    // weights. Prove each four-component product and keep all unmatched summands
    // current. Different bone indices may select the same physical palette rows.
    bool weighted(const std::array<Sum,4>& sums, ReplayRows& mask, unsigned depth) {
        std::array<std::bitset<16>,4> used{};
        ReplayRows proven;
        for (unsigned first = 0; first < sums[0].size(); ++first) {
            int value = sums[0][first].value;
            if (used[0][first] || value <= 0 || nodes_[value].kind != Multiply) continue;
            const Node& product = nodes_[value];
            int weight = product.a;
            if (weight <= 0 || nodes_[weight].kind != Attribute) weight = product.b;
            if (weight <= 0 || nodes_[weight].kind != Attribute) continue;
            Vec child{};
            std::array<unsigned,4> at{};
            bool unique = true;
            for (unsigned i = 0; i < 4 && unique; ++i) {
                for (unsigned j = 0; j < sums[i].size(); ++j) {
                    int id = sums[i][j].value;
                    if (used[i][j] || id <= 0 || nodes_[id].kind != Multiply) continue;
                    const Node& n = nodes_[id];
                    if (n.a != weight && n.b != weight) continue;
                    int result = n.a == weight ? n.b : n.a;
                    if (child[i] || result <= 0) { unique = false; break; }
                    child[i] = result;
                    at[i] = j;
                }
                if (!child[i]) unique = false;
            }
            ReplayRows rows;
            if (!unique || !widened_matrix(child, rows, depth + 1)) continue;
            proven |= rows;
            for (unsigned i = 0; i < 4; ++i) used[i].set(at[i]);
        }
        if (proven.none()) return false;
        for (unsigned i = 0; i < 4; ++i) for (unsigned j = 0; j < sums[i].size(); ++j) {
            if (!used[i][j] && (dependencies(sums[i][j].value) & proven).any()) return false;
        }
        mask |= proven;
        return true;
    }

    bool widened_matrix(const Vec& out, ReplayRows& mask, unsigned depth) {
        if (depth >= 8 || ++visits_ > 128) return false;
        std::array<Sum,4> sums;
        for (unsigned i = 0; i < 3; ++i) if (!flatten(out[i], sums[i])) return false;
        const bool have_w = flatten(out[3], sums[3]);
        for (unsigned rows : {4u,3u}) {
            if (rows == 4 && !have_w) continue;
            for (const Leaf& leaf : sums[0]) {
                if (leaf.term.coefficient < 0) continue;
                const int r = leaf.term.coefficient / 4;
                if (fit(sums, out, rows, false, r, mask, depth)) return true;
                if (rows == 4 && leaf.term.coefficient % 4 == 0) {
                    for (int axis = 0; axis < 4; ++axis) {
                        if (fit(sums, out, rows, true, r-axis, mask, depth)) return true;
                    }
                }
            }
        }
        return have_w && weighted(sums, mask, depth);
    }

    bool fetch_inputs(const Program& fetch, const ShaderEnvironment& env) {
        using namespace isa;
        for (const auto& cf : fetch.cf) {
            if (cf.kind != CfInstruction::kNormal) return false;
            if (cf.inst == cf::kReturn) return true;
            if (cf.inst == cf::kNop) continue;
            if (cf.inst != cf::kVtx && cf.inst != cf::kVtxTc) return false;
            for (const auto& v : fetch.vtx_clauses[cf.clause]) {
                if (v.src_rel || v.dst_rel) return false;
                unsigned dst = v.semantic_or_gpr;
                if (v.inst == vtx::kSemantic) {
                    unsigned n = 0;
                    while (n < 32 && env.vtx_semantic[n] != dst) ++n;
                    if (n == 32) continue;
                    dst = n + 1;
                }
                if (dst >= 128) return false;
                Vec attributes{};
                for (int& a : attributes) a = node(Attribute);
                for (unsigned i = 0; i < 4; ++i) {
                    const auto sel = v.dst_sel[i];
                    if (sel != kSelMask)
                        gpr_[dst][i] = sel < 4 ? attributes[sel] : (sel == kSel1 && v.num_format != 1 ? 1 : 0);
                }
            }
        }
        return false;
    }

public:
    ProofReason reason() const { return reason_; }
    ReplayRows analyze(const Program& p, const Program* fetch, const ShaderEnvironment& env, const ExportFlow* flow = nullptr) {
        using namespace isa;
        flow_ = flow;
        Vec pos{};
        bool started = false, exported = false;
        for (const auto& c : p.cf) {
            if (c.kind == CfInstruction::kAlu) {
                started = true;
                if (c.inst != cf::kAluClause) {
                    reason_ = c.inst == cf::kAluBreak || c.inst == cf::kAluContinue ? ProofReason::Loop : ProofReason::Predicate;
                    return {};
                }
                for (const auto& g : p.alu_clauses[c.clause]) if (!group(g)) return {};
            } else if (c.kind == CfInstruction::kExport) {
                started = true;
                if ((c.inst != cf::kExp && c.inst != cf::kExpDone) || c.exp.rw_rel) {
                    reason_ = c.exp.rw_rel ? ProofReason::Relative : ProofReason::Export;
                    return {};
                }
                if (c.exp.type == cf::kPosition && c.exp.array_base <= 60 && c.exp.array_base + c.exp.burst_count >= 60) {
                    const unsigned r = c.exp.rw_gpr + 60 - c.exp.array_base;
                    if (exported || r >= 128) { reason_ = ProofReason::Export; return {}; }
                    exported = true;
                    for (unsigned i = 0; i < 4; ++i) {
                        const auto sel = c.exp.sel[i];
                        pos[i] = sel < 4 ? gpr_[r][sel] : (sel == kSel1 ? 1 : 0);
                    }
                }
            } else if (c.inst == cf::kCallFs && c.cond == cf::kActive && !started && fetch) {
                if (!fetch_inputs(*fetch, env)) { reason_ = ProofReason::Fetch; return {}; }
                started = true;
            } else if (c.inst != cf::kNop && !(flow && (c.inst == cf::kWaitAck || c.inst == cf::kTexAck || c.inst == cf::kVtxAck || c.inst == cf::kVtxTcAck))) {
                reason_ = c.inst >= cf::kLoopStart && c.inst <= cf::kLoopBreak ? ProofReason::Loop :
                          c.inst == cf::kTex || c.inst == cf::kVtx || c.inst == cf::kVtxTc ? ProofReason::Fetch : ProofReason::Control;
                return {};
            }
            // The export pass already checked the whole program and its unique POS0.
            if (c.end_of_program || (flow && exported)) {
                std::bitset<256> mask;
                if (!exported) reason_ = ProofReason::MissingPosition;
                else if (flow ? widened_matrix(pos, mask, 0) : matrix(pos, mask)) {
                    reason_ = ProofReason::Known;
                    return mask;
                }
                return {};
            }
        }
        return {};
    }
};

struct ReplayPolicy {
    ReplayRows rows, live;
    ProofReason original = ProofReason::NoRegisters, selected = ProofReason::NoRegisters;

    static ReplayPolicy classify(const Program& p, const Program* fetch, const ShaderEnvironment& env, unsigned mode, unsigned register_count) {
        ReplayPolicy policy;
        PositionTransformAnalysis baseline;
        policy.rows = baseline.analyze(p, fetch, env);
        policy.original = baseline.reason();
        policy.selected = policy.original;
        if (mode == 1 && policy.rows.any()) return policy;

        ExportFlow flow;
        if (!flow.run(p, fetch, env)) {
            policy.rows.reset();
            policy.selected = flow.reason;
        } else if (mode == 2) {
            const auto held = (flow.other & ~flow.position) | flow.predicate_rows;
            const unsigned count = register_count ? std::min(register_count, 256u) : 256u;
            policy.rows = (~ReplayRows{} >> (256 - count)) & ~held;
            policy.live = policy.rows & flow.reads;
            if (policy.live.none()) policy.rows.reset();
            policy.selected = policy.rows.any() ? ProofReason::Known : ProofReason::Protected;
        } else {
            PositionTransformAnalysis wider;
            policy.rows = wider.analyze(p, fetch, env, &flow);
            policy.selected = wider.reason();
        }
        return policy;
    }
};

} // namespace cafe::latte
