#ifndef FASTEMBED_FFI_H
#define FASTEMBED_FFI_H

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct FembedHandle FembedHandle;

/**
 * Returns the last error message from any fastembed operation.
 * The returned pointer is valid until the next fastembed call on this thread.
 */
const char *fastembed_last_error(void);

/**
 * Create a TextEmbedder loading the model from `model_dir`.
 * Returns null on failure; call `fastembed_last_error` for details.
 */
struct FembedHandle *fastembed_create(const char *model_dir);

/**
 * Returns the embedding dimension of the loaded model.
 */
uintptr_t fastembed_dimensions(struct FembedHandle *h);

/**
 * Embed a single text. Returns a heap-allocated float array of length `*out_len`.
 * Caller must free with `fastembed_free_vec`. Returns null on failure.
 */
float *fastembed_embed(struct FembedHandle *h, const char *text, uintptr_t *out_len);

/**
 * Embed a batch of texts. Returns a flat row-major float matrix (count × dims).
 * Sets `*out_dims` to embedding dimension and `*out_count` to number of embeddings.
 * Caller must free with `fastembed_free_vec`. Returns null on failure.
 */
float *fastembed_embed_batch(struct FembedHandle *h,
                             const char *const *texts,
                             uintptr_t count,
                             uintptr_t *out_dims,
                             uintptr_t *out_count);

/**
 * Free a float vector previously returned by `fastembed_embed` or
 * `fastembed_embed_batch`. `len` must match `*out_len` / `(*out_dims * *out_count)`.
 */
void fastembed_free_vec(float *ptr, uintptr_t len);

/**
 * Destroy the embedder handle created by `fastembed_create`.
 */
void fastembed_destroy(struct FembedHandle *h);

#endif  /* FASTEMBED_FFI_H */
