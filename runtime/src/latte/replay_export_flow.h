// Row dependencies for every VS export. Run once, on the translated straight-line
// program. Preserve uncertain shared rows when constructing the broader replay mask.
#pragma once
#include "latte/translate.h"
#include <array>
#include <algorithm>
#include <unordered_map>

namespace cafe::latte {

using ReplayRows = std::bitset<256>;
enum class ProofReason {
    Known, NoRegisters, Relative, Palette, Predicate, Loop, Control, Fetch, Export,
    MissingPosition, MissingW, Matrix, Inputs, Protected, Count
};
inline constexpr const char* proof_names[] = {
    "known", "no-register-file", "relative-address", "unbounded-or-wrapping-palette",
    "predicate", "loop", "control-flow", "fetch", "unsupported-export",
    "no-position", "missing-or-unproved-W", "non-matrix-form", "extra-input-dependencies",
    "all-rows-protected"
};
static_assert(std::size(proof_names) == static_cast<unsigned>(ProofReason::Count));

struct ExportFlow {
    struct Value {
        ReplayRows may, direct;
        // Possible small unsigned attribute-derived integer values, for MOVA_INT.
        ReplayRows indices;
        bool attribute = false;
    };
    using Vec = std::array<Value,4>;
    Vec gpr[128]{};
    std::array<Value,5> pv{};
    struct Address { ReplayRows offsets; unsigned version = 0; };
    std::array<Address,4> ar{};
    std::vector<ReplayRows> domains;
    std::unordered_map<const AluSource*, unsigned> source_bank;
    ReplayRows reads, static_reads, position, other;
    ReplayRows predicate, predicate_rows;
    bool exported = false;
    ProofReason reason = ProofReason::Known;

    bool fail(ProofReason why) { reason = why; return false; }

    static bool immediate(const AluSource& s, const AluGroup& g, uint32_t& v) {
        using namespace isa::alu;
        if (s.rel || s.abs || s.neg) return false;
        switch (s.sel) {
        case kImm0: v = 0; return true;
        case kImm1Int: v = 1; return true;
        case kLiteral: v = g.literals[s.chan]; return true;
        default: return false;
        }
    }
    bool read(const AluSource& s, uint8_t mode, Value& v) {
        using namespace isa::alu;
        if (s.sel >= kConstFile) {
            unsigned row = s.sel - kConstFile;
            if (!s.rel) {
                static_reads.set(row);
                v.may.set(row);
                v.direct.set(row);
            } else {
                if (mode >= ar.size() || ar[mode].offsets.none()) return fail(ProofReason::Palette);
                const Address& addr = ar[mode];
                if ((addr.offsets >> (256 - row)).any()) return fail(ProofReason::Palette);
                source_bank.emplace(&s, addr.version);
                v.may = addr.offsets << row;
                // A dynamic read cannot establish which row is shared by two exports.
                if (v.may.count() == 1) v.direct = v.may;
            }
            reads |= v.may;
        } else {
            if (s.rel) return fail(ProofReason::Relative);
            if (s.sel <= kGprLast) v = gpr[s.sel][s.chan];
            else if (s.sel == kPv) v = pv[s.chan];
            else if (s.sel == kPs) v = pv[4];
            else if (s.sel < kImm0) return fail(ProofReason::Relative);
        }
        if (s.abs || s.neg) { v.indices.reset(); v.attribute = false; }
        return true;
    }

    static void index_result(const AluInstruction& in, const AluGroup& g, const Value (&src)[3], Value& dst) {
        using namespace isa::alu::op2_code;
        if (in.op3 || in.clamp || in.omod) return;
        if (in.opcode == kMov || in.opcode == kMovaInt) {
            dst.attribute = src[0].attribute;
            dst.indices = src[0].indices;
            return;
        }
        // The low-bit mask bounds even an arbitrary packed attribute. Enumerate
        // submasks so a stride or a gap never authorizes unrelated palette rows.
        unsigned value = 0;
        uint32_t literal;
        if (!immediate(in.src[1], g, literal)) {
            if (in.opcode == kLshlInt || !immediate(in.src[0], g, literal)) return;
            value = 1;
        }
        if (!src[value].attribute || literal > 255) return;
        if (in.opcode == kAndInt) {
            for (unsigned i = 0; i <= literal; ++i) if ((i & ~literal) == 0) dst.indices.set(i);
        } else {
            if (in.opcode != kLshlInt && in.opcode != kMulloInt && in.opcode != kMulloUint) return;
            if (in.opcode == kLshlInt && literal > 7) return;
            const unsigned scale = in.opcode == kLshlInt ? 1u << literal : literal;
            for (unsigned i = 0; i < 256; ++i) if (src[value].indices[i]) {
                if (i * scale >= 256) { dst.indices.reset(); return; }
                dst.indices.set(i * scale);
            }
        }
        dst.attribute = dst.indices.any();
    }

    bool group(const AluGroup& g) {
        using namespace isa::alu;
        std::array<Value,5> next{};
        std::array<bool,5> writes{};
        Value reduction;
        bool dot = true, reduced = false;
        for (const auto& in : g.instructions) {
            if (in.dst_rel) return fail(ProofReason::Relative);
            if (in.update_exec_mask || (in.pred_sel && in.pred_sel != kPredZero && in.pred_sel != kPredOne))
                return fail(ProofReason::Predicate);
            if (!in.op3 && in.opcode == op2_code::kNop) continue;
            Value src[3];
            Value& dst = next[in.slot];
            for (unsigned i = 0; i < in.info->sources; ++i) {
                if (!read(in.src[i], in.index_mode, src[i])) return false;
                dst.may |= src[i].may;
                dst.direct |= src[i].direct;
            }
            if (in.op3 && in.opcode >= op3_code::kCndE && in.opcode <= op3_code::kCndGeInt) {
                dst.direct = src[0].direct | (src[1].direct & src[2].direct);
            }
            if (!in.op3) {
                switch (in.opcode) {
                case op2_code::kMin: case op2_code::kMax: case op2_code::kMinDx10: case op2_code::kMaxDx10:
                case op2_code::kMinInt: case op2_code::kMaxInt: case op2_code::kMinUint: case op2_code::kMaxUint:
                    dst.direct = src[0].direct & src[1].direct;
                    break;
                }
            }
            index_result(in, g, src, dst);
            if (!in.op3 && (in.info->flags & kReduction)) {
                reduced = true;
                dot &= in.opcode == op2_code::kDot4 || in.opcode == op2_code::kDot4Ieee;
                reduction.may |= dst.may;
                reduction.direct |= dst.direct;
            }
            writes[in.slot] = true;
        }
        if (reduced) {
            if (!dot) reduction.direct.reset(); // e.g. CUBE has different output components
            for (unsigned i = 0; i < 4; ++i) next[i] = reduction;
        }
        // emit_group updates the predicate before its guarded GPR writes. A
        // possible write merges both paths, while PV/PS remain unconditional.
        for (const auto& in : g.instructions) {
            if (in.update_pred && (in.info->flags & kPredSet)) predicate = next[in.slot].may;
        }
        for (const auto& in : g.instructions) {
            if (!writes[in.slot]) continue;
            const Value& v = next[in.slot];
            pv[in.slot] = v;
            if (in.write) {
                Value& dest = gpr[in.dst_gpr][in.dst_chan];
                if (in.pred_sel) {
                    dest.may |= v.may | predicate;
                    dest.direct &= v.direct;
                    dest.indices.reset();
                    dest.attribute = false;
                    predicate_rows |= predicate;
                } else dest = v;
            }
            if (!in.op3 && (in.opcode == op2_code::kMovaInt || in.opcode == op2_code::kMova || in.opcode == op2_code::kMovaFloor)) {
                Address address{};
                if (in.opcode == op2_code::kMovaInt && v.indices.any()) {
                    domains.push_back(v.indices);
                    address = {v.indices, static_cast<unsigned>(domains.size())};
                }
                ar[in.dst_chan] = address;
            }
        }
        return true;
    }
    bool fetch_inputs(const Program& f, const ShaderEnvironment& env) {
        using namespace isa;
        for (const auto& c : f.cf) {
            if (c.kind != CfInstruction::kNormal) return fail(ProofReason::Fetch);
            if (c.inst == cf::kReturn) return true;
            if (c.inst == cf::kNop) continue;
            if (c.inst != cf::kVtx && c.inst != cf::kVtxTc) return fail(ProofReason::Fetch);
            for (const auto& v : f.vtx_clauses[c.clause]) {
                if (v.src_rel || v.dst_rel) return fail(ProofReason::Relative);
                unsigned r = v.semantic_or_gpr;
                if (v.inst == vtx::kSemantic) {
                    auto it = std::find(std::begin(env.vtx_semantic), std::end(env.vtx_semantic), r);
                    if (it == std::end(env.vtx_semantic)) continue;
                    r = 1 + static_cast<unsigned>(it - env.vtx_semantic);
                }
                if (r >= 128) return fail(ProofReason::Fetch);
                for (unsigned i = 0; i < 4; ++i) if (v.dst_sel[i] != kSelMask) {
                    gpr[r][i] = {};
                    gpr[r][i].attribute = v.dst_sel[i] < 4;
                }
            }
        }
        return fail(ProofReason::Fetch);
    }
    bool run(const Program& p, const Program* fetch, const ShaderEnvironment& env) {
        using namespace isa;
        bool started = false;
        for (const auto& c : p.cf) {
            if (c.kind == CfInstruction::kAlu) {
                if (c.inst == cf::kAluBreak || c.inst == cf::kAluContinue) return fail(ProofReason::Loop);
                if (c.inst != cf::kAluClause) return fail(ProofReason::Predicate);
                for (const auto& g : p.alu_clauses[c.clause]) if (!group(g)) return false;
            } else if (c.kind == CfInstruction::kExport) {
                if (c.exp.rw_rel) return fail(ProofReason::Relative);
                if (c.inst != cf::kExp && c.inst != cf::kExpDone) return fail(ProofReason::Export);
                for (unsigned n = 0; n <= c.exp.burst_count; ++n) {
                    const unsigned r = c.exp.rw_gpr + n;
                    if (r >= 128) return fail(ProofReason::Export);
                    const bool pos = c.exp.type == cf::kPosition && c.exp.array_base + n == 60;
                    if (pos && exported) return fail(ProofReason::Export);
                    exported |= pos;
                    for (unsigned i = 0; i < 4; ++i) {
                        const unsigned s = c.exp.sel[i];
                        if (s >= 4) continue;
                        if (pos) {
                            position |= gpr[r][s].direct;
                        } else other |= gpr[r][s].may;
                    }
                }
            } else if (c.inst == cf::kCallFs && !started && c.cond == cf::kActive && fetch) {
                if (!fetch_inputs(*fetch, env)) return false;
            } else if (c.inst == cf::kNop || c.inst == cf::kWaitAck || c.inst == cf::kTexAck ||
                       c.inst == cf::kVtxAck || c.inst == cf::kVtxTcAck) {
                if (c.end_of_program) break;
                continue;
            } else {
                if (c.inst >= cf::kLoopStart && c.inst <= cf::kLoopBreak) return fail(ProofReason::Loop);
                return fail(c.inst == cf::kTex || c.inst == cf::kVtx || c.inst == cf::kVtxTc ? ProofReason::Fetch : ProofReason::Control);
            }
            started = true;
            if (c.end_of_program) break;
        }
        return exported || fail(ProofReason::MissingPosition);
    }
};

} // namespace cafe::latte
