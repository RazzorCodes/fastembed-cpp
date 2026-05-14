#pragma once

#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fastembed
{

struct EmbedderConfig
{
    std::filesystem::path modelDir;
    std::size_t batchSize = 32;
};

/**
 * @brief C++23 wrapper around fastembed-rs for local text embeddings.
 *
 * Loads a BAAI/bge-small-en-v1.5 ONNX model from `modelDir` and produces
 * L2-normalised 384-dimensional embeddings. All inference runs in-process
 * via ONNX Runtime — no network calls at runtime.
 *
 * ## Lifetime
 * TextEmbedder is move-only. The underlying Rust handle is destroyed when
 * the object goes out of scope.
 *
 * ## Thread safety
 * Not thread-safe. Wrap in a mutex if shared across threads.
 */
class TextEmbedder
{
public:
    /**
     * @brief Construct and load the model from `config.modelDir`.
     * @throws std::runtime_error if the model cannot be loaded.
     */
    explicit TextEmbedder(EmbedderConfig config);
    ~TextEmbedder();

    TextEmbedder(const TextEmbedder &) = delete;
    TextEmbedder &operator=(const TextEmbedder &) = delete;
    TextEmbedder(TextEmbedder &&) noexcept;
    TextEmbedder &operator=(TextEmbedder &&) noexcept;

    /**
     * @brief Embed a single text.
     * @return 384-dimensional normalised embedding, or an error string.
     */
    [[nodiscard]] std::expected<std::vector<float>, std::string>
    Embed(std::string_view text);

    /**
     * @brief Embed a batch of texts.
     *
     * Returns one embedding vector per input, in the same order.
     * Internally batched according to `EmbedderConfig::batchSize`.
     *
     * @return Vector of 384-dim embeddings, or an error string.
     */
    [[nodiscard]] std::expected<std::vector<std::vector<float>>, std::string>
    EmbedBatch(std::span<const std::string> texts);

    /**
     * @brief Returns the embedding dimension (384 for bge-small-en-v1.5).
     */
    [[nodiscard]] std::size_t Dimensions() const;

private:
    struct Handle;
    std::unique_ptr<Handle> handle_;
    EmbedderConfig config_;
};

} // namespace fastembed
