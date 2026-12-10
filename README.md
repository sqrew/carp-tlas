# carp-tlas

Payload-agnostic, multi-scale world-space Top-Level Acceleration Structure (`TLAS` + `80-Byte` `CWBVH8`) for Carp, built on [`carp-math`](../carp-math), [`carp-physics-3d`](../carp-physics-3d) (`BVH`), [`carp-blas`](../carp-blas), and [`carp-ecs-lite`](../carp-ecs-lite):

- **`TlasIndex` (`tlas_core.carp`)**: Indexes arbitrarily positioned, rotated, and scaled `BLAS` instances (`voxel-size` from `0.25 mm` props to `4×`-coarser scalar field grids) inside a Dynamic Fat-AABB `SAH` `BVH` with layer-bitmask filtering (`TLAS_LAYER_MATTER`, `TLAS_LAYER_HEAT`, `TLAS_LAYER_PRESSURE`, `TLAS_LAYER_RIGID`).
- **`Cwbvh8` (`tlas_cwbvh8.h` + `tlas_cwbvh8.carp`)**: Exact **`80-byte` (`5 × vec4<u32>`)** Compressed Wide 8-Way `u8`-Quantized BVH (Ylitie-Karras-Laine `e8` power-of-2 conservative `floor`/`ceil` quantization, full 32-bit `child_base` & `prim_base`, 1:1 `mlas_node_id` slot pairing, 8-bin centroid SAH + greedy 3-level 8-way collapse, `build-from-tlas!`, `build-from-raw-aabbs!`, `build-from-gpu-instances!`, `query-aabb-into!`, `raycast-ordered-into!`, and front-to-back early-out `raycast-pyramids`).
- **Cross-Scale Field Mapping**: `world->local-voxel`, `local-voxel->world`, `map-voxel-between` (e.g. mapping a rotated `256³` Matter voxel directly into an overlapping `64³` `4×`-coarser Heat `BLAS`), ordered `raycast-pyramids`, and `64`-byte `pack-gpu-instances!` upload packing.
- **`TlasECS` & `TlasCoords` (`tlas_ecs.carp`, `tlas_coords.carp`)**: `TlasPlacement` and `TlasLink` components implementing `zero` for `ECS.defworld`, `sync-entity-placement!`, and camera-relative `WorldPos128` split-anchor rebasing.
- **`TlasWGSL` (`tlas_wgsl.carp`)**: Dawn/Tint-strict WGSL `TlasInstanceGPU` transforms, `80-byte` `Cwbvh8NodeGPU`, `ctlas_cwbvh8_child_t`, `ctlas_cwbvh8_collect_ray_hits`, and stateful 24-slot priority-stack iterator `ctlas_cwbvh8_next_leaf` (`O(log_8 N)` front-to-back traversal with dynamic `cur_best_t` pruning and zero candidate buffer cap).

## Usage

```clojure
(load-once "../carp-tlas/carp-tlas.carp")
```
