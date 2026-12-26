#pragma once

struct AttentionLayout;

#include <cstddef>
#include <vector>

// Rotary position embedding (RoPE) gives the Q-K dot product a way to use
// relative token position. Apply it after projection, before computing scores.
// Q and K are separate row-major [tokens, heads, head_dim] buffers, rotated in place.
// Row i of a new chunk has absolute position position_offset + i.
// Cached keys already carry their rotations and stay outside these buffers.
//
// For an even head_dim D, the Hugging Face Llama layout pairs component i
// with i + D/2. This pairing must match the checkpoint's projection layout.
// Each pair has a rotation rate in radians per token. For i = 0 .. D/2 - 1:
//     rate  = 1 / rope_theta^(2*i/D)
//     angle = p * rate                 (p is the zero-based prompt position)
// Treat the two components as a point (x, y). Rotate it about its own origin:
//     x_new = x*cos(angle) - y*sin(angle)
//     y_new = x*sin(angle) + y*cos(angle)
// This preserves the pair's length. Angles can exceed a full turn because
// sine and cosine repeat. Q and K use the same rate for corresponding pairs.
//
// Example: with D = 4 and rope_theta = 10000, pairs (0, 2) and (1, 3)
// rotate by 1 and 0.01 radians per token. In [t2, t0, t2, t1], the first
// t2 has angles (0, 0) and the second t2 has angles (2, 0.02).
//
// Why rotation? Let R(a) rotate one pair by angle a. For a query at p and
// a key at s, dot(R(p*rate) q, R(s*rate) k) = dot(q, R((s-p)*rate) k).
// Thus each pair's contribution depends on its Q and K content and their
// relative position s-p. The attention dot product sums those contributions.
void apply_rope(std::vector<float>& queries, std::vector<float>& keys,
                const AttentionLayout& layout, float rope_theta, std::size_t position_offset = 0);
