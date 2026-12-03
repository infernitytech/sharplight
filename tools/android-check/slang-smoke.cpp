// tools/android-check/slang-smoke.cpp: compiles one Sharplight kernel to SPIR-V through a Slang library loaded with dlopen, with the
// session settings of SlangKernelSession (spirv_1_6, SPIR-V emitted directly, optimization level 0, row-major matrices, the kernel folder as search path), and
// writes the code. Built for linux-bionic with the NDK and run in Android's user space (tools/android-check/bionic-run.sh), and built for
// the desktop against the SlangShaderSharp package's library: the same inputs must give the same bytes (#849, docs/android.md
// "Vulkan kernels on the device"). FILE is a module name on the search path (`data`) or a file
// (a SHARPLIGHT_DUMP_KERNELS dump; give its `// macros:` line as the arguments). Needs Slang's include/ of the same version (tools/android-check/build-slang.sh's checkout).
//
//   slang-smoke LIBRARY KERNEL_DIR FILE ENTRY OUT.spv [NAME=VALUE ...]
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "slang.h"

using CreateGlobalSession = SlangResult (*)(const SlangGlobalSessionDesc*, slang::IGlobalSession**);

static void printDiagnostics(slang::IBlob* diagnostics)
{
    if (diagnostics != nullptr && diagnostics->getBufferSize() > 0)
    {
        std::fprintf(stderr, "%s\n", static_cast<const char*>(diagnostics->getBufferPointer()));
    }
}

int main(int argc, char** argv)
{
    if (argc < 6)
    {
        std::fprintf(stderr, "usage: slang-smoke LIBRARY KERNEL_DIR FILE ENTRY OUT.spv [NAME=VALUE ...]\n");
        return 2;
    }

    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr)
    {
        std::fprintf(stderr, "dlopen %s: %s\n", argv[1], dlerror());
        return 1;
    }

    auto create = reinterpret_cast<CreateGlobalSession>(dlsym(library, "slang_createGlobalSession2"));
    auto buildTag = reinterpret_cast<const char* (*)()>(dlsym(library, "spGetBuildTagString"));
    if (create == nullptr || buildTag == nullptr)
    {
        std::fprintf(stderr, "dlsym: %s\n", dlerror());
        return 1;
    }

    std::printf("slang %s\n", buildTag());
    SlangGlobalSessionDesc globalDesc = {};
    slang::IGlobalSession* global = nullptr;
    if (SLANG_FAILED(create(&globalDesc, &global)))
    {
        std::fprintf(stderr, "slang_createGlobalSession2 failed\n");
        return 1;
    }

    std::vector<std::string> names;
    std::vector<std::string> values;
    for (int i = 6; i < argc; i++)
    {
        const char* equals = std::strchr(argv[i], '=');
        names.emplace_back(argv[i], equals != nullptr ? equals - argv[i] : std::strlen(argv[i]));
        values.emplace_back(equals != nullptr ? equals + 1 : "1");
    }

    std::vector<slang::PreprocessorMacroDesc> macros;
    for (size_t i = 0; i < names.size(); i++)
    {
        macros.push_back({names[i].c_str(), values[i].c_str()});
    }

    slang::TargetDesc target = {};
    target.format = SLANG_SPIRV;
    target.profile = global->findProfile("spirv_1_6");
    target.flags = SLANG_TARGET_FLAG_GENERATE_SPIRV_DIRECTLY;
    // As SlangKernelSession: optimization level 0 (no spirv-opt, #1112), and kernels with SL_VULKAN_MEMORY_MODEL compile with the
    // vk_mem_model capability.
    slang::CompilerOptionEntry options[2] = {};
    options[0].name = slang::CompilerOptionName::Optimization;
    options[0].value.kind = slang::CompilerOptionValueKind::Int;
    options[0].value.intValue0 = SLANG_OPTIMIZATION_LEVEL_NONE;
    options[1].name = slang::CompilerOptionName::Capability;
    options[1].value.kind = slang::CompilerOptionValueKind::String;
    options[1].value.stringValue0 = "vk_mem_model";
    target.compilerOptionEntries = options;
    target.compilerOptionEntryCount = 1;
    for (const auto& name : names)
    {
        if (name == "SL_VULKAN_MEMORY_MODEL")
        {
            target.compilerOptionEntryCount = 2;
        }
    }

    const char* searchPath = argv[2];
    slang::SessionDesc sessionDesc = {};
    sessionDesc.targets = &target;
    sessionDesc.targetCount = 1;
    sessionDesc.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_ROW_MAJOR;
    sessionDesc.searchPaths = &searchPath;
    sessionDesc.searchPathCount = 1;
    sessionDesc.preprocessorMacros = macros.data();
    sessionDesc.preprocessorMacroCount = static_cast<SlangInt>(macros.size());
    slang::ISession* session = nullptr;
    if (SLANG_FAILED(global->createSession(sessionDesc, &session)))
    {
        std::fprintf(stderr, "createSession failed\n");
        return 1;
    }

    slang::IBlob* diagnostics = nullptr;
    slang::IModule* module = session->loadModule(argv[3], &diagnostics);
    printDiagnostics(diagnostics);
    if (module == nullptr)
    {
        return 1;
    }

    slang::IEntryPoint* entry = nullptr;
    if (SLANG_FAILED(module->findEntryPointByName(argv[4], &entry)))
    {
        std::fprintf(stderr, "no entry point %s\n", argv[4]);
        return 1;
    }

    slang::IComponentType* parts[] = {module, entry};
    slang::IComponentType* composite = nullptr;
    diagnostics = nullptr;
    if (SLANG_FAILED(session->createCompositeComponentType(parts, 2, &composite, &diagnostics)))
    {
        printDiagnostics(diagnostics);
        return 1;
    }

    slang::IComponentType* linked = nullptr;
    diagnostics = nullptr;
    if (SLANG_FAILED(composite->link(&linked, &diagnostics)))
    {
        printDiagnostics(diagnostics);
        return 1;
    }

    slang::IBlob* code = nullptr;
    diagnostics = nullptr;
    if (SLANG_FAILED(linked->getEntryPointCode(0, 0, &code, &diagnostics)))
    {
        printDiagnostics(diagnostics);
        return 1;
    }

    printDiagnostics(diagnostics);
    const auto* words = static_cast<const unsigned*>(code->getBufferPointer());
    if (code->getBufferSize() < 20 || words[0] != 0x07230203u)
    {
        std::fprintf(stderr, "not SPIR-V (%zu bytes)\n", code->getBufferSize());
        return 1;
    }

    FILE* out = std::fopen(argv[5], "wb");
    if (out == nullptr || std::fwrite(code->getBufferPointer(), 1, code->getBufferSize(), out) != code->getBufferSize())
    {
        std::fprintf(stderr, "cannot write %s\n", argv[5]);
        return 1;
    }

    std::fclose(out);
    std::printf("%s:%s -> %zu bytes of SPIR-V\n", argv[3], argv[4], code->getBufferSize());
    return 0;
}
