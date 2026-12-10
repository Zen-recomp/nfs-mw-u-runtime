// Conservative proof for register-mode vertex shaders. Recognize a matrix times one
// common input vector at POS0, then apply the same proof to the input vector.
#pragma once

#include "latte/translate.h"

#include <algorithm>
#include <array>
#include <vector>

namespace cafe::latte {

class PositionTransformAnalysis {
    using Vec = std::array<int, 4>;
    // Negative IDs encode direct constant-file components. Zero denotes an
    // unsupported expression. Other IDs identify values, including PV/PS copies.
    enum Kind { Unknown, One, Fixed, Attribute, Add, Multiply };
    struct Node { Kind kind; int a = 0, b = 0; };
    std::vector<Node> nodes_{{Unknown}, {One}, {Fixed}};
    Vec gpr_[128]{};
    std::array<int, 5> previous_{};
    int node(Kind kind, int a = 0, int b = 0) {
        // Input unpacking/scaling using only attributes and shader immediates cannot
        // introduce a uniform dependency. Keep each resulting value's own ID.
        if ((kind == Add || kind == Multiply) && a > 0 && b > 0 &&
            (nodes_[a].kind == Attribute || nodes_[b].kind == Attribute) &&
            nodes_[a].kind <= Attribute && nodes_[b].kind <= Attribute) kind = Attribute;
        nodes_.push_back({kind, a, b});
        return static_cast<int>(nodes_.size() - 1);
    }

    int source(const AluSource& s, const AluGroup& group) const {
        using namespace isa::alu;
        if (s.abs || s.neg || s.rel) return 0;
        if (s.sel <= kGprLast) return gpr_[s.sel][s.chan];
        if (s.sel >= kConstFile) return -1 - static_cast<int>((s.sel - kConstFile) * 4 + s.chan);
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
            if (in.dst_rel || in.pred_sel || in.update_exec_mask || in.update_pred) return false;
            for (unsigned i = 0; i < in.info->sources; ++i) {
                if (in.src[i].rel) return false;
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

    bool matrix(const Vec& out, std::bitset<256>& mask, unsigned depth = 0) const {
        if (depth == 8) return false;
        const unsigned rows = out[3] == 1 ? 3u : 4u;
        std::array<Term, 4> row[4]{};
        int base = 1024;
        for (unsigned i = 0; i < rows; ++i) {
            unsigned n = 0;
            if (!terms(out[i], row[i], n) || n != 4) return false;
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
            if (!attributes && !matrix(inputs, mask, depth + 1)) continue;
            for (unsigned i = 0; i < rows; ++i) mask.set(base + i);
            return true;
        }
        return false;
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
    static std::bitset<256> analyze(const Program& p, const Program* fetch, const ShaderEnvironment& env) {
        using namespace isa;
        PositionTransformAnalysis a;
        Vec pos{};
        bool started = false, exported = false;
        for (const auto& c : p.cf) {
            if (c.kind == CfInstruction::kAlu) {
                started = true;
                if (c.inst != cf::kAluClause) return {};
                for (const auto& g : p.alu_clauses[c.clause]) if (!a.group(g)) return {};
            } else if (c.kind == CfInstruction::kExport) {
                started = true;
                if ((c.inst != cf::kExp && c.inst != cf::kExpDone) || c.exp.rw_rel) return {};
                if (c.exp.type == cf::kPosition && c.exp.array_base <= 60 && c.exp.array_base + c.exp.burst_count >= 60) {
                    const unsigned r = c.exp.rw_gpr + 60 - c.exp.array_base;
                    if (exported || r >= 128) return {};
                    exported = true;
                    for (unsigned i = 0; i < 4; ++i) {
                        const auto sel = c.exp.sel[i];
                        pos[i] = sel < 4 ? a.gpr_[r][sel] : (sel == kSel1 ? 1 : 0);
                    }
                }
            } else if (c.inst == cf::kCallFs && c.cond == cf::kActive && !started && fetch) {
                if (!a.fetch_inputs(*fetch, env)) return {};
                started = true;
            } else if (c.inst != cf::kNop) {
                return {};
            }
            if (c.end_of_program) {
                std::bitset<256> mask;
                if (exported && a.matrix(pos, mask)) return mask;
                return {};
            }
        }
        return {};
    }
};

} // namespace cafe::latte
