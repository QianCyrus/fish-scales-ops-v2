// Experimental two-rank RTX 5090 MoE AllGather. Build instructions in bench/README.md.
// One P2PComm belongs exclusively to this kernel. Its four slots have 4160 bytes
// per staged row, with a contiguous payload plane and a separate metadata plane.
#include <cuda_runtime.h>
#include <cstdint>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "This experiment is only for SM120"
#endif

namespace {
constexpr int kThreads = 256;  // 2048 BF16 activations, 16 bytes per thread
constexpr int kMeta = 4;       // two uint4 IDs and two uint4 probability bit patterns
constexpr int kSlots = 4;
constexpr int kLocalExperts = 128;
constexpr int kMaxRows = 1 << 20;

// Must match _Ring in p2p_5090.py. All pointers are device addresses reported
// by P2PComm.kernel_descriptors(). The host descriptor is copied at launch.
struct Ring {
    uint4* local;
    uint4* peer;
    char* local_flags;
    char* peer_flags;
    unsigned* epochs;
    int rank;
    int stage_rows;
    int max_ctas;
    int flag_stride;
};
static_assert(sizeof(Ring) == 56);
static_assert(sizeof(uint4) == 16);

__device__ __forceinline__ void push(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 receive(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long timer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void signal_and_wait(char* peer, char* local, unsigned epoch) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer), "r"(epoch) : "memory");
    const auto start = timer_ns();
    for (unsigned spin = 1;; ++spin) {
        unsigned seen;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(local) : "memory");
        // A peer can already have published its next slot. Compare modulo 2^32.
        if (static_cast<int32_t>(seen - epoch) >= 0) return;
        if ((spin & 4095u) == 0 && timer_ns() - start >= 10000000000ULL) {
            asm volatile("trap;" ::: "memory");
        }
    }
}

__device__ __forceinline__ unsigned local_id(unsigned id, unsigned offset) {
    const unsigned local = id - offset;
    return local < kLocalExperts ? local : 0xffffffffu;
}

__device__ __forceinline__ uint4 localize(uint4 v, int rank) {
    const unsigned offset = rank * kLocalExperts;
    return make_uint4(local_id(v.x, offset), local_id(v.y, offset),
                      local_id(v.z, offset), local_id(v.w, offset));
}

__global__ __launch_bounds__(kThreads) void gather(
        Ring ring, int rows,
        const uint4* __restrict__ x, const uint4* __restrict__ ids, const uint4* __restrict__ probs,
        uint4* __restrict__ out_x, uint4* __restrict__ out_ids, uint4* __restrict__ out_probs) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const int own = ring.rank * rows;
    const int other = (1 - ring.rank) * rows;
    const int stride = ring.max_ctas;
    const int flag = b * ring.flag_stride;
    const int plane = ring.stage_rows * kThreads;
    const int slot_vectors = plane + ring.stage_rows * kMeta;
    unsigned epoch = ring.epochs[b];

    for (int chunk = 0; chunk < rows; chunk += ring.stage_rows) {
        const int count = min(rows - chunk, ring.stage_rows);
        const int slot = (++epoch & (kSlots - 1)) * slot_vectors;
        // Each CTA owns exactly the rows b + k*stride across all graph shapes.
        // A rank never advances to another epoch before observing this one's
        // peer release. The four private slots outlive all in-flight accesses.
        for (int r = b; r < count; r += stride) {
            const int row = chunk + r;
            const uint4 v = x[row * kThreads + lane];
            push(ring.peer + slot + r * kThreads + lane, v);
            out_x[(own + row) * kThreads + lane] = v;
            if (lane < kMeta) {
                const int word = lane & 1;
                const uint4 meta = (lane < 2 ? ids : probs)[row * 2 + word];
                push(ring.peer + slot + plane + r * kMeta + lane, meta);
                (lane < 2 ? out_ids : out_probs)[(own + row) * 2 + word] =
                    lane < 2 ? localize(meta, ring.rank) : meta;
            }
        }
        // All threads' writes precede the system-scope publication. Only
        // thread zero polls, and only on its local device. Empty tails publish too.
        __syncthreads();
        if (lane == 0) {
            signal_and_wait(ring.peer_flags + flag, ring.local_flags + flag, epoch);
        }
        __syncthreads();
        for (int r = b; r < count; r += stride) {
            const int dst = other + chunk + r;
            out_x[dst * kThreads + lane] = receive(ring.local + slot + r * kThreads + lane);
            if (lane < kMeta) {
                const uint4 meta = receive(ring.local + slot + plane + r * kMeta + lane);
                (lane < 2 ? out_ids : out_probs)[dst * 2 + (lane & 1)] =
                    lane < 2 ? localize(meta, ring.rank) : meta;
            }
        }
    }
    if (lane == 0) ring.epochs[b] = epoch;
}
}  // namespace

// Keep the translation-unit-private Ring and CUDA types out of the public C ABI.
// CUDA 13 toolchains can build shared libraries with hidden visibility by default.
extern "C" __attribute__((visibility("default"), used)) int launch_moe_ag_5090(
        const void* descriptor, int rows, const void* x, const void* ids, const void* probs,
        void* out_x, void* out_ids, void* out_probs, void* stream) {
    const auto* ring = static_cast<const Ring*>(descriptor);
    if (!ring || rows < 1 || rows > kMaxRows || ring->max_ctas < 1 || ring->max_ctas > 128 ||
        ring->rank < 0 || ring->rank > 1 || ring->stage_rows < ring->max_ctas ||
        ring->stage_rows > 2048 || ring->flag_stride < 4 || ring->flag_stride % 4 ||
        !ring->local || !ring->peer || !ring->local_flags || !ring->peer_flags || !ring->epochs ||
        !x || !ids || !probs || !out_x || !out_ids || !out_probs) return cudaErrorInvalidValue;
    const int blocks = rows < ring->max_ctas ? rows : ring->max_ctas;
    gather<<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        *ring, rows, static_cast<const uint4*>(x), static_cast<const uint4*>(ids),
        static_cast<const uint4*>(probs), static_cast<uint4*>(out_x),
        static_cast<uint4*>(out_ids), static_cast<uint4*>(out_probs));
    return static_cast<int>(cudaGetLastError());
}
