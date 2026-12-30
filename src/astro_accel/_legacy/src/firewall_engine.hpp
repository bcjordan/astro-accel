#pragma once
// : Portable C++17 Zero-Copy Coordinate & Astronomical ID Extractor
// + Compact Binary Memory-Mapped HEALPix-RING Spatial & CSR Inverted ID Index.
// Supports Linux x86_64 (GCC/Clang), macOS Apple Silicon ARM64 (Clang).

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace fw {

static constexpr char FWIDX_MAGIC[8] = {'F', 'W', 'I', 'D', 'X', '0', '2', '\0'};
static constexpr uint32_t FWIDX_VERSION = 2;
static constexpr uint32_t DEFAULT_NSIDE = 8192;

// Fixed-point degree encoding: 1e-7 deg = 0.36 milliarcseconds precision
static constexpr double DEG_SCALE = 1e7;

#pragma pack(push, 1)
struct FwIdxHeader {
    char     magic[8];          // "FWIDX02\0"
    uint32_t version;           // 2
    uint32_t nside;             // HEALPix RING NSIDE (default 8192)
    uint32_t n_files;           // Number of indexed files/documents
    uint32_t n_unique_ids;      // Number of unique string canonical IDs (non-NUMID)
    uint32_t n_unique_numids;   // Number of unique 64-bit numeric IDs (Gaia/DESI/Euclid)
    uint32_t reserved_pad0;
    uint64_t n_coords;          // Number of deduplicated (coord, file) records
    uint64_t n_id_postings;     // Number of string (id, file) postings
    uint64_t n_numid_postings;  // Number of numeric (numid, file) postings
    uint64_t off_ring_offsets;  // uint32_t[4 * nside + 1] (byte offset, 64-byte aligned)
    uint64_t off_hp_file_keys;  // uint64_t[n_coords]: (hp_ring << 32) | file_id
    uint64_t off_ra_u32;        // uint32_t[n_coords]: round(ra_deg * 1e7)
    uint64_t off_dec_i32;       // int32_t[n_coords]:  round(dec_deg * 1e7)
    uint64_t off_id_hashes;     // uint64_t[n_unique_ids]: sorted 64-bit hash (string IDs)
    uint64_t off_id_str_off;    // uint32_t[n_unique_ids + 1]: offset into id_str_blob
    uint64_t off_id_post_off;   // uint32_t[n_unique_ids + 1]: offset into id_postings
    uint64_t off_id_postings;   // uint32_t[n_id_postings]: file_id
    uint64_t off_id_str_blob;   // char[id_str_blob_bytes]: packed canonical non-NUMID strings
    uint64_t id_str_blob_bytes;
    uint64_t off_numid_vals;    // uint64_t[n_unique_numids]: sorted exact 64-bit Gaia/DESI IDs!
    uint64_t off_numid_post_off;// uint32_t[n_unique_numids + 1]
    uint64_t off_numid_postings;// uint32_t[n_numid_postings]: file_id
    uint64_t off_file_meta;     // FileMeta[n_files]
    uint64_t off_file_str_blob; // char[file_str_blob_bytes]: null-terminated relpaths / provenance
    uint64_t file_str_blob_bytes;
    char     git_head[64];      // Git HEAD SHA (or "arxiv-stream" / "")
    uint64_t build_epoch_ns;    // Build timestamp
    uint64_t total_files_seen;  // Total files walked (including non-text)
    uint64_t total_bytes_scanned;
    uint8_t  reserved[32];
};

struct FileMeta {
    uint32_t path_off;    // Offset into file_str_blob
    uint32_t path_len;    // Byte length of path
    uint64_t mtime_ns;    // File modification time (ns since epoch)
    uint64_t file_size;   // File size in bytes
};
#pragma pack(pop)

// Deterministic 64-bit hash (wyhash/xxh-grade avalanche, zero platform divergence)
inline uint64_t hash64(const char* data, size_t len) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (len * 0xbf58476d1ce4e5b9ULL);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t k = 0;
        // Little-endian safe unaligned load
        for (int b = 0; b < 8; ++b) {
            k |= (uint64_t)(uint8_t)data[i + b] << (b * 8);
        }
        k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 31;
        k *= 0x94d049bb133111ebULL;
        h ^= k;
        h = (h << 27) | (h >> 37);
        h = h * 5ULL + 0x52dce729ULL;
        i += 8;
    }
    uint64_t tail = 0;
    for (size_t b = 0; i + b < len; ++b) {
        tail |= (uint64_t)(uint8_t)data[i + b] << (b * 8);
    }
    if (len & 7) {
        tail *= 0xbf58476d1ce4e5b9ULL;
        tail ^= tail >> 31;
        tail *= 0x94d049bb133111ebULL;
        h ^= tail;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

struct ExtractedCoord {
    uint32_t ra_u32;
    int32_t  dec_i32;
};

struct ExtractedFile {
    std::string relpath;
    uint64_t mtime_ns = 0;
    uint64_t file_size = 0;
    std::vector<ExtractedCoord> coords;
    std::vector<std::string> ids;
};

// HEALPix RING functions (exact Gorski et al. 2005)
uint32_t ang2pix_ring(uint32_t nside, double ra_deg, double dec_deg) noexcept;
uint32_t ring_start_pix(uint32_t nside, uint32_t iz) noexcept;
uint32_t ring_npix(uint32_t nside, uint32_t iz) noexcept;
double   ring_z(uint32_t nside, uint32_t iz) noexcept;
uint32_t z_to_ring(uint32_t nside, double z) noexcept;

// Single-pass zero-copy coordinate + ID extractor over raw bytes
void extract_buffer(const uint8_t* data, size_t len,
                    std::vector<ExtractedCoord>& out_coords,
                    std::vector<std::string>& out_ids,
                    bool latex_mode = false,
                    bool json_mode = false);

// Exact Haversine angular separation in arcseconds
double angsep_arcsec(double ra1_deg, double dec1_deg, double ra2_deg, double dec2_deg) noexcept;

} // namespace fw
