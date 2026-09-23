// retro delta: the RIR-generated shaders, addressed by artifact name.
//
// This header is hand-written and stable: it names no kernel. Adding a
// generated kernel changes only `ggml-vulkan-rir-shaders.hpp` - which the
// generator writes and which exactly one small translation unit includes -
// so the 20 000 lines of ggml-vulkan.cpp are not recompiled for two lines of
// wiring.
#pragma once

#include <cstddef>

// Returns the shader descriptor the fork carries for `artifact` - the name the
// registry publishes in `rir_variant_desc.artifact` - in the form
// ggml_vk_create_pipeline takes, or nullptr when this build has no such
// shader. `len` is only written on success.
const char * ggml_vk_rir_shader(const char * artifact, size_t * len);
