#include "fastembed.hpp"

#include <stdexcept>
#include <vector>

extern "C" {
#include "fastembed_ffi.h"
}

namespace fastembed
{

struct TextEmbedder::Handle
{
    FembedHandle *raw = nullptr;

    explicit Handle(FembedHandle *p) : raw(p) {}

    ~Handle()
    {
        if (raw != nullptr)
        {
            fastembed_destroy(raw);
        }
    }

    Handle(const Handle &) = delete;
    Handle &operator=(const Handle &) = delete;

    Handle(Handle &&o) noexcept : raw(o.raw) { o.raw = nullptr; }
    Handle &operator=(Handle &&o) noexcept
    {
        if (this != &o)
        {
            if (raw != nullptr)
            {
                fastembed_destroy(raw);
            }
            raw = o.raw;
            o.raw = nullptr;
        }
        return *this;
    }
};

TextEmbedder::TextEmbedder(EmbedderConfig config) : config_(std::move(config))
{
    auto *raw = fastembed_create(config_.modelDir.c_str());
    if (raw == nullptr)
    {
        const char *err = fastembed_last_error();
        throw std::runtime_error(
            err != nullptr ? err : "fastembed_create failed"
        );
    }
    handle_ = std::make_unique<Handle>(raw);
}

TextEmbedder::~TextEmbedder() = default;
TextEmbedder::TextEmbedder(TextEmbedder &&) noexcept = default;
TextEmbedder &TextEmbedder::operator=(TextEmbedder &&) noexcept = default;

std::size_t TextEmbedder::Dimensions() const
{
    if (!handle_ || handle_->raw == nullptr)
    {
        return 0;
    }
    return fastembed_dimensions(handle_->raw);
}

std::expected<std::vector<float>, std::string>
TextEmbedder::Embed(std::string_view text)
{
    if (!handle_ || handle_->raw == nullptr)
    {
        return std::unexpected("embedder is not initialised");
    }

    std::string buf{text};
    std::size_t len = 0;
    float *ptr = fastembed_embed(handle_->raw, buf.c_str(), &len);

    if (ptr == nullptr)
    {
        const char *err = fastembed_last_error();
        return std::unexpected(err != nullptr ? err : "fastembed_embed failed");
    }

    std::vector<float> result(ptr, ptr + len);
    fastembed_free_vec(ptr, len);
    return result;
}

std::expected<std::vector<std::vector<float>>, std::string>
TextEmbedder::EmbedBatch(std::span<const std::string> texts)
{
    if (!handle_ || handle_->raw == nullptr)
    {
        return std::unexpected("embedder is not initialised");
    }

    if (texts.empty())
    {
        return std::vector<std::vector<float>>{};
    }

    std::vector<const char *> ptrs;
    ptrs.reserve(texts.size());
    for (const auto &s : texts)
    {
        ptrs.push_back(s.c_str());
    }

    std::size_t dims = 0;
    std::size_t count = 0;
    float *flat = fastembed_embed_batch(
        handle_->raw, ptrs.data(), ptrs.size(), &dims, &count
    );

    if (flat == nullptr)
    {
        const char *err = fastembed_last_error();
        return std::unexpected(
            err != nullptr ? err : "fastembed_embed_batch failed"
        );
    }

    std::vector<std::vector<float>> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        result.emplace_back(flat + i * dims, flat + (i + 1) * dims);
    }
    fastembed_free_vec(flat, count * dims);
    return result;
}

} // namespace fastembed
