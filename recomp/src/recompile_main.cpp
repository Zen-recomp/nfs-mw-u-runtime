// cafe-recomp: translate an RPX into a C++ project, one function per guest
// function. See docs/ARCHITECTURE.md.

#include "codegen.h"
#include "direct_hooks.h"
#include "mid_hooks.h"
#include "program.h"
#include "rpx.h"
#include "text.h"

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <limits>
#elif defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/evp.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace cafe;
namespace fs = std::filesystem;

namespace {

std::string sha256_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    const std::vector<char> data{std::istreambuf_iterator<char>(input), {}};
    unsigned char digest[32];
    unsigned int length = 0;
#ifdef _WIN32
    if (data.size() > std::numeric_limits<ULONG>::max())
        throw std::runtime_error("RPX is too large to hash");
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0)
        throw std::runtime_error("cannot open Windows SHA-256 provider");
    BCRYPT_HASH_HANDLE hash = nullptr;
    auto status = BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0);
    if (status >= 0)
        status = BCryptHashData(hash,
            reinterpret_cast<PUCHAR>(const_cast<char*>(data.data())),
            static_cast<ULONG>(data.size()), 0);
    if (status >= 0) status = BCryptFinishHash(hash, digest, sizeof(digest), 0);
    if (hash) BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(algorithm, 0);
    if (status < 0) throw std::runtime_error("Windows SHA-256 failed");
    length = sizeof(digest);
#elif defined(__APPLE__)
    CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest);
    length = sizeof(digest);
#else
    if (EVP_Digest(data.data(), data.size(), digest, &length, EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("SHA-256 failed");
#endif
    std::string hex;
    for (unsigned int i = 0; i < length; ++i) {
        hex += text::format("{:02x}", digest[i]);
    }
    return hex;
}

// Rewrites only when the content changed, so unchanged shards keep their
// timestamps and are not recompiled.
bool write_if_changed(const fs::path& path, const std::string& content) {
    std::ifstream existing(path, std::ios::binary);
    if (existing) {
        std::ostringstream current;
        current << existing.rdbuf();
        if (current.str() == content) {
            return false;
        }
    }
    const fs::path temporary = path.string() + ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary);
        output << content;
        if (!output) {
            throw std::runtime_error("cannot write " + temporary.string());
        }
    }
    fs::rename(temporary, path);
    return true;
}

// The executable the runtime is written for: TEKKEN TAG 2 Wii U EDITION,
// Europe, update 16 (other versions differ in code and data layout).
constexpr const char* kSupportedRpx = "fc0270465d384386f67804e48716e30bfbe85a5a1004e3a6bfe3ac75f9de5019";

struct Options {
    fs::path rpx;
    fs::path output;
    bool any_rpx = false;
    bool all = false;
    bool comments = true;
    bool direct_calls = false; // NFS_DIRECT_CALLS=1 or --direct-calls (default off)
    bool no_retcheck = false;  // NFS_NO_RETCHECK=1 or --no-retcheck (default off)
    bool fp_lean = false;      // NFS_FP_LEAN=1 or --fp-lean (default off)
    std::set<uint32_t> extra_weak_hooks; // NFS_KEEP_WEAK or --keep-weak
    size_t shard_instructions = 24000;
    std::vector<std::pair<uint32_t, uint32_t>> only; // address ranges, for tests
};

bool env_flag_enabled(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

uint32_t parse_hook_address(std::string token) {
    while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.erase(token.begin());
    while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) token.pop_back();
    if (token.size() > 4 && (token.rfind("sub_", 0) == 0 || token.rfind("SUB_", 0) == 0)) {
        token = token.substr(4);
    }
    if (token.size() > 2 && (token.rfind("0x", 0) == 0 || token.rfind("0X", 0) == 0)) {
        token = token.substr(2);
    }
    if (token.empty()) {
        throw std::runtime_error("empty hook address in --keep-weak / NFS_KEEP_WEAK");
    }
    size_t parsed = 0;
    const unsigned long addr = std::stoul(token, &parsed, 16);
    if (parsed != token.size() || addr > 0xFFFFFFFFul) {
        throw std::runtime_error("invalid hook address: " + token);
    }
    return static_cast<uint32_t>(addr);
}

void parse_hook_list(const std::string& list, std::set<uint32_t>& out) {
    size_t pos = 0;
    while (pos < list.size()) {
        const size_t comma = list.find(',', pos);
        const std::string item = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!item.empty()) {
            out.insert(parse_hook_address(item));
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
}

const char* kHeader =
    "// Generated by cafe-recomp. Do not edit: replace a function by defining\n"
    "// it elsewhere (see runtime/include/cafe/ppc_ops.h).\n";

int run(const Options& options) {
    const auto started = std::chrono::steady_clock::now();
    const std::string digest = sha256_file(options.rpx);
    if (digest != kSupportedRpx && !options.any_rpx) {
        throw std::runtime_error(options.rpx.string() + " is not the Tekken.rpx of TEKKEN TAG 2 Wii U EDITION (EU) v16 (sha256 " +
                                 digest + "), the version the runtime is written for; --any-rpx translates it anyway");
    }
    if (options.direct_calls && digest == kSupportedRpx) {
        throw std::runtime_error("NFS_DIRECT_CALLS/--direct-calls hook allowlist is for Hawaii.rpx (NFS MW U), not Tekken.rpx");
    }
    const recomp::Program program = recomp::Program::analyze(rpx::load(options.rpx));

    std::vector<const recomp::Entry*> chosen;
    size_t reachable = 0;
    for (const auto& [address, entry] : program.entries) {
        reachable += entry.reachable;
        bool wanted = options.all || entry.reachable;
        if (!options.only.empty()) {
            wanted = std::any_of(options.only.begin(), options.only.end(),
                                 [&](const auto& range) {
                                     return address >= range.first && address < range.second;
                                 });
        }
        if (wanted) {
            chosen.push_back(&entry);
        }
    }

    // Group entries into shards of roughly equal instruction counts.
    std::vector<std::vector<const recomp::Entry*>> shards(1);
    size_t in_shard = 0;
    for (const recomp::Entry* entry : chosen) {
        const size_t words = program.functions[entry->function].size / 4;
        if (in_shard != 0 && in_shard + words > options.shard_instructions) {
            shards.emplace_back();
            in_shard = 0;
        }
        shards.back().push_back(entry);
        in_shard += words;
    }

    fs::create_directories(options.output);
    std::vector<std::string> shard_names(shards.size());
    std::vector<int> changed(shards.size());
    std::atomic<size_t> fp_lean_hits{0};
    std::atomic<size_t> fp_lean_total{0};
    recomp::EmitOptions emit{options.comments, true, options.direct_calls, {}, options.fp_lean,
                             options.fp_lean ? &fp_lean_hits : nullptr,
                             options.fp_lean ? &fp_lean_total : nullptr};
    if (options.direct_calls) {
        emit.weak_hooks.insert(std::begin(recomp::kNfsDirectCallHooks),
                               std::end(recomp::kNfsDirectCallHooks));
        emit.weak_hooks.insert(options.extra_weak_hooks.begin(), options.extra_weak_hooks.end());
    }
    const auto emit_shard = [&](size_t index) {
        std::set<std::string> referenced;
        std::set<std::string> defined;
        std::set<std::string> weak_defined;
        std::string bodies;
        for (const recomp::Entry* entry : shards[index]) {
            const std::string name = recomp::function_name(entry->address);
            defined.insert(name);
            if (!options.direct_calls || emit.weak_hooks.count(entry->address)) {
                weak_defined.insert(name);
            }
            bodies += recomp::emit_entry(program, *entry, emit, referenced);
        }
        std::string text = kHeader;
        static const int arm_strict = [] {
            const char* e = std::getenv("NFS_ARM_STRICT");
            return e ? std::atoi(e) : 0;
        }();
        if (arm_strict > 0) {
            text += text::format("#ifndef NFS_ARM_STRICT\n#define NFS_ARM_STRICT {}\n#endif\n", arm_strict);
        }
        if (options.direct_calls) {
            text += "#define PPC_DIRECT_CALLS_GENERATED 1\n";
        }
        if (options.no_retcheck) {
            text += "#ifndef PPC_CHECK_RETURNS\n#define PPC_CHECK_RETURNS 0\n#endif\n";
        }
        if (options.fp_lean) {
            text += "#ifndef NFS_FP_LEAN\n#define NFS_FP_LEAN 1\n#endif\n";
        }
        text += "#include \"cafe/ppc_ops.h\"\n\nnamespace ppc = ::cafe::ppc;\n\n";
        for (const auto& name : defined) {
            if (weak_defined.count(name)) {
                text += text::format("PPC_WEAK_ALIAS({});\n", name);
            } else {
                text += text::format("PPC_FUNC({});\n", name);
            }
        }
        text += "\n";
        for (const auto& name : referenced) {
            if (!defined.count(name)) {
                text += text::format("PPC_FUNC({});\n", name);
            }
        }
        text += "\n" + bodies;
        shard_names[index] = text::format("shard_{:04}.cpp", index);
        changed[index] = write_if_changed(options.output / shard_names[index], text);
    };
    {
        const unsigned workers = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> threads;
        std::atomic<size_t> next{0};
        for (unsigned t = 0; t < workers; ++t) {
            threads.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < shards.size();) {
                    emit_shard(i);
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
    }

    // Indirect-call table: every entry, compiled or not, so a call into
    // something left out is reported by address instead of crashing blindly.
    std::set<uint32_t> compiled;
    for (const recomp::Entry* entry : chosen) {
        compiled.insert(entry->address);
    }
    std::string table = kHeader;
    table += "#include \"cafe/generated.h\"\n#include \"cafe/ppc_ops.h\"\n\n";
    for (const uint32_t address : compiled) {
        table += text::format("PPC_FUNC({});\n", recomp::function_name(address));
    }
    table += "\nextern \"C\" const cafe::GuestFunction cafe_guest_functions[] = {\n";
    for (const auto& [address, entry] : program.entries) {
        table += compiled.count(address)
                     ? text::format("\t{{0x{:08X}u, {}}},\n", address,
                                    recomp::function_name(address))
                     : text::format("\t{{0x{:08X}u, nullptr}},\n", address);
    }
    table += text::format("}};\nextern \"C\" const size_t cafe_guest_function_count = {};\n",
                          program.entries.size());
    write_if_changed(options.output / "function_table.cpp", table);

    // Imports: weak defaults that stop with a clear message; the runtime
    // provides strong definitions as it implements each one.
    std::string imports = kHeader;
    imports += "#include \"cafe/generated.h\"\n#include \"cafe/ppc_ops.h\"\n\n";
    for (const auto& import : program.image.imports) {
        if (import.is_data) {
            continue;
        }
        const std::string& symbol = program.import_symbols.at(import.stub_address);
        imports += text::format(
            "extern \"C\" __attribute__((weak)) void {}(::cafe::PPCContext& ctx, uint8_t*) {{\n"
            "\tcafe_unimplemented_import(ctx, \"{}\", \"{}\");\n}}\n",
            symbol, import.module, import.name);
    }
    // Mid-function hooks (mid_hooks.h): weak no-ops the runtime may replace.
    for (const uint32_t address : recomp::kMidHooks) {
        imports += text::format(
            "extern \"C\" __attribute__((weak)) void {}(::cafe::PPCContext&, uint8_t*) {{}}\n",
            recomp::mid_hook_name(address));
    }
    imports += "\nextern \"C\" const cafe::GuestImport cafe_guest_imports[] = {\n";
    for (const auto& import : program.image.imports) {
        imports += text::format(
            "\t{{\"{}\", \"{}\", 0x{:08X}u, 0x{:08X}u, {}, {}}},\n", import.module, import.name,
            import.stub_address, import.address,
            import.is_data ? "nullptr" : program.import_symbols.at(import.stub_address),
            import.is_data);
    }
    imports += text::format("}};\nextern \"C\" const size_t cafe_guest_import_count = {};\n",
                            program.image.imports.size());
    const auto& fi = program.image.file_info;
    imports += text::format(
        "\nextern \"C\" const cafe::ProgramInfo cafe_program_info = {{\n"
        "\t\"{}\", 0x{:08X}u, 0x{:08X}u, 0x{:08X}u, 0x{:X}u, 0x{:X}u, {}, {}}};\n",
        digest, program.image.entry_point, fi.sda_base, fi.sda2_base, fi.stack_size,
        fi.heap_size, compiled.size(), program.entries.size());
    write_if_changed(options.output / "imports.cpp", imports);

    std::string cmake = "# Generated by cafe-recomp.\nset(CAFE_GENERATED_SOURCES\n";
    for (const auto& name : shard_names) {
        cmake += "\t${CMAKE_CURRENT_LIST_DIR}/" + name + "\n";
    }
    cmake += "\t${CMAKE_CURRENT_LIST_DIR}/function_table.cpp\n"
             "\t${CMAKE_CURRENT_LIST_DIR}/imports.cpp)\n";
    write_if_changed(options.output / "sources.cmake", cmake);

    // Remove shards left over from a previous, larger run.
    for (size_t index = shards.size();; ++index) {
        const fs::path stale = options.output / text::format("shard_{:04}.cpp", index);
        if (!fs::exists(stale)) {
            break;
        }
        fs::remove(stale);
    }

    size_t words = 0;
    for (const recomp::Entry* entry : chosen) {
        words += program.functions[entry->function].size / 4;
    }
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("rpx sha256 %s\n", digest.c_str());
    std::printf("entries: %zu total, %zu reachable, %zu emitted (%zu instructions)\n",
                program.entries.size(), reachable, chosen.size(), words);
    std::printf("shards: %zu (%d rewritten) in %.1f s\n", shards.size(),
                static_cast<int>(std::count(changed.begin(), changed.end(), 1)), seconds);
    if (options.direct_calls) {
        size_t weak_count = 0;
        for (const recomp::Entry* entry : chosen) {
            weak_count += emit.weak_hooks.count(entry->address) ? 1 : 0;
        }
        std::printf("direct calls: ON (%zu direct, %zu weak hooks)\n",
                    chosen.size() - weak_count, weak_count);
    }
    if (options.no_retcheck) {
        std::printf("return checks: OFF (NFS_NO_RETCHECK=1 -> PPC_CHECK_RETURNS=0)\n");
    }
    if (options.fp_lean) {
        const size_t hits = fp_lean_hits.load(std::memory_order_relaxed);
        const size_t total = fp_lean_total.load(std::memory_order_relaxed);
        const double pct = total ? 100.0 * static_cast<double>(hits) / static_cast<double>(total) : 0.0;
        std::printf("fp lean: ON (%zu/%zu single/ps ops lowered to native f32, %.1f%%)\n",
                    hits, total, pct);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    options.direct_calls = env_flag_enabled("NFS_DIRECT_CALLS");
    options.no_retcheck = env_flag_enabled("NFS_NO_RETCHECK");
    options.fp_lean = env_flag_enabled("NFS_FP_LEAN");
    try {
        if (const char* extra = std::getenv("NFS_KEEP_WEAK")) {
            parse_hook_list(extra, options.extra_weak_hooks);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 2;
    }
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--all") {
            options.all = true;
        } else if (arg == "--any-rpx") {
            options.any_rpx = true;
        } else if (arg == "--no-comments") {
            options.comments = false;
        } else if (arg == "--direct-calls") {
            options.direct_calls = true;
        } else if (arg == "--no-retcheck") {
            options.no_retcheck = true;
        } else if (arg == "--fp-lean") {
            options.fp_lean = true;
        } else if (arg == "--keep-weak" && i + 1 < argc) {
            try {
                parse_hook_list(argv[++i], options.extra_weak_hooks);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "error: %s\n", error.what());
                return 2;
            }
        } else if (arg == "--shard-instructions" && i + 1 < argc) {
            options.shard_instructions = std::stoul(argv[++i]);
        } else if (arg == "--only" && i + 1 < argc) {
            // --only 0x02000000-0x02100000
            const std::string range = argv[++i];
            const size_t dash = range.find('-');
            options.only.emplace_back(std::stoul(range.substr(0, dash), nullptr, 0),
                                      std::stoul(range.substr(dash + 1), nullptr, 0));
        } else if (!arg.empty() && arg[0] == '-') {
            std::fprintf(stderr, "unknown option %s\n", arg.c_str());
            return 2;
        } else {
            positional.push_back(arg);
        }
    }
    if (positional.size() != 2) {
        std::fprintf(stderr,
                     "usage: %s Tekken.rpx OUTPUT_DIR [--all] [--no-comments] [--any-rpx]\n"
                     "       [--direct-calls] [--no-retcheck] [--fp-lean] [--keep-weak ADDR[,ADDR]...]\n"
                     "       [--shard-instructions N] [--only LO-HI]...\n",
                     argv[0]);
        return 2;
    }
    options.rpx = positional[0];
    options.output = positional[1];
    try {
        return run(options);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
