//! A one-part prompt chunk's attention tiles and delta-rule chain (uncaptured: the host passes the stream's pointers).
const std = @import("std");
const cuda = @import("cuda");
const E = @import("cuda_engine.zig");
const geometry = @import("cuda_geometry.zig");
const Seg = @import("cuda_cache.zig").Seg;
const head_dim = geometry.head_dim;

/// Two 32-key slots of 256 dims beside eight warps' staged queries (hpattn_kernel<256, 8, 2, 2>).
pub const smem: u32 = 98304;
/// hpattn_p256_ids_kernel's page ids in shared memory past smem: 3 KiB, so the block stays within 99 KiB.
pub const page_ids: u32 = 768;
/// Query heads a block (the kernels' HPC) and rows a block (16 a warp, four warp rows).
const hpc = 2;
const block_rows = 16 * (8 / hpc);

pub const Fns = struct { bf16: cuda.Function, fp8: cuda.Function, bf16_whole: cuda.Function, fp8_whole: cuda.Function, bf16_p256: cuda.Function, bf16_p256_ids: cuda.Function, chain: cuda.Function, x: Exact };
/// Local patch (engine-splitk-exact): prefill_attention_exact.cuh's passes; [0] whole window, [1] pages.
pub const Exact = struct { a: [2]cuda.Function, b: [2]cuda.Function, c: [2]cuda.Function, scan: cuda.Function, diff: cuda.Function };

pub const symbols = struct {
    pub const bf16 = "_ZN20tf_prefill_attention13hpattn_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi";
    pub const fp8 = "_ZN20tf_prefill_attention14hpattn8_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi";
    pub const bf16_whole = "_ZN20tf_prefill_attention19hpattn_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifi";
    pub const fp8_whole = "_ZN20tf_prefill_attention20hpattn8_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifi";
    pub const bf16_p256 = "_ZN20tf_prefill_attention18hpattn_p256_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi";
    pub const bf16_p256_ids = "_ZN20tf_prefill_attention22hpattn_p256_ids_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi";
    pub const chain = "_ZN14tf_gdn_prefill12chain_kernelI13__nv_bfloat16S1_Li64ELi32EEEvPKT_S4_PKS1_PKfPKT0_S8_PfPS1_iii";
    // local patch (engine-splitk-exact)
    pub const xa = [2][*:0]const u8{ "_ZN26tf_prefill_attention_exact13scores_kernelILi0ELb0EEEvPK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiiiiiPfS7_PjSA_", "_ZN26tf_prefill_attention_exact13scores_kernelILi0ELb1EEEvPK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiiiiiPfS7_PjSA_" };
    pub const xb = [2][*:0]const u8{ "_ZN26tf_prefill_attention_exact13scores_kernelILi1ELb0EEEvPK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiiiiiPfS7_PjSA_", "_ZN26tf_prefill_attention_exact13scores_kernelILi1ELb1EEEvPK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiiiiiPfS7_PjSA_" };
    pub const xc = [2][*:0]const u8{ "_ZN26tf_prefill_attention_exact12chain_kernelILb0EEEvPK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiiiiPKjS7_S7_PS1_", "_ZN26tf_prefill_attention_exact12chain_kernelILb1EEEvPK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiiiiPKjS7_S7_PS1_" };
    pub const xscan = "_ZN26tf_prefill_attention_exact11scan_kernelEPKfPfS2_iii";
    pub const xdiff = "_ZN26tf_prefill_attention_exact11diff_kernelEPKtS1_iPj";
};
/// gdn_prefill.cu's value rows a block (two threads a row).
const chain_rows = 64;

pub fn resolve(attention: cuda.Module, gdn: cuda.Module) !Fns {
    const f: Fns = .{ .bf16 = try attention.function(symbols.bf16), .fp8 = try attention.function(symbols.fp8), .bf16_whole = try attention.function(symbols.bf16_whole), .fp8_whole = try attention.function(symbols.fp8_whole), .bf16_p256 = try attention.function(symbols.bf16_p256), .bf16_p256_ids = try attention.function(symbols.bf16_p256_ids), .chain = try gdn.function(symbols.chain), .x = undefined };
    var x: Exact = undefined;
    for (0..2) |i| {
        x.a[i] = try attention.function(std.mem.span(symbols.xa[i]));
        x.b[i] = try attention.function(std.mem.span(symbols.xb[i]));
        x.c[i] = try attention.function(std.mem.span(symbols.xc[i]));
        try x.a[i].allowDynamicShared(exact_smem_a);
        try x.b[i].allowDynamicShared(exact_smem_a);
    }
    x.scan = try attention.function(symbols.xscan);
    x.diff = try attention.function(symbols.xdiff);
    try f.bf16.allowDynamicShared(smem);
    try f.fp8.allowDynamicShared(smem);
    try f.bf16_whole.allowDynamicShared(smem);
    try f.fp8_whole.allowDynamicShared(smem);
    try f.bf16_p256.allowDynamicShared(smem);
    try f.bf16_p256_ids.allowDynamicShared(smem + 4 * page_ids);
    var out = f;
    out.x = x;
    return out;
}

fn arguments(e: *const E.Engine, sg: Seg, layer: usize, rows: usize, at: u64) cuda.Args {
    const g = e.g;
    const kvh: u64 = g.kv_heads;
    const cap: u64 = @intCast(sg.cap);
    const paged = sg.pt != 0;
    const heads = kvh * (if (paged) @as(u64, @intCast(sg.ptok)) else cap); // rows of one layer's keys (or values): a slab's, or a page's
    const group = g.q_heads / g.kv_heads;
    var a: cuda.Args = .{};
    if (e.kv8) {
        const base = sg.kv + layer * 2 * heads * (head_dim + 4);
        const keys = base;
        const values = keys + heads * head_dim;
        const kscale = values + heads * head_dim;
        for ([_]u64{ e.qn + at, keys, values, kscale, kscale + heads * 4, e.y + at }) |v| a.add(v);
    } else {
        const base = sg.kv + layer * 2 * heads * head_dim * 2;
        for ([_]u64{ e.qn + at, base, base + heads * head_dim * 2, e.y + at }) |v| a.add(v);
    }
    for ([_]usize{ @intCast(sg.len), rows, g.q_heads, g.kv_heads, group }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(@as(f32, 1.0 / 16.0));
    a.add(@as(c_int, @intCast(cap)));
    if (paged) {
        a.add(sg.pt);
        a.add(@as(i64, @intCast(sg.ps)));
        a.add(@as(c_int, if (p256(e, sg)) @intCast(pageIds(sg, rows)) else sg.ptok));
    }
    return a;
}

/// Whether a chunk takes hpattn_p256_kernel: bf16 pages of 256 positions.
fn p256(e: *const E.Engine, sg: Seg) bool {
    return sg.pt != 0 and !e.kv8 and sg.ptok == 256;
}

/// The page ids hpattn_p256_ids_kernel keeps in shared memory: every page the chunk reads; 0 past page_ids.
pub fn pageIds(sg: Seg, rows: usize) u32 {
    const pages = (@as(usize, @intCast(sg.len)) + rows + 255) / 256;
    return if (pages <= page_ids) @intCast(pages) else 0;
}

/// Attention layer `layer` into e.y: a chunk's queries (e.qn) over cache positions 0 .. len + row (rope wrote its own).
pub fn run(e: *E.Engine, layer: usize, rows: usize) !void {
    return runFrom(e, layer, 0, rows);
}

/// `run` for the chunk's rows from `from` to `end` only: each row's queries over its own keys, the same key tiles.
pub fn runFrom(e: *E.Engine, layer: usize, from: usize, end: usize) !void {
    const g = e.g;
    const group = g.q_heads / g.kv_heads;
    const rows = end - from;
    var sg = std.mem.bytesToValue(Seg, e.staged.bytes[E.Engine.segs_at..][0..@sizeOf(Seg)]);
    sg.len += @intCast(from); // row `from` is the first query: its keys end at len + from
    const paged = sg.pt != 0;
    var a = arguments(e, sg, layer, rows, from * g.q_heads * head_dim * 2);
    const ids = if (p256(e, sg)) pageIds(sg, rows) else 0;
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast((rows + block_rows - 1) / block_rows), .y = @intCast(g.kv_heads * (group / hpc)) }, .block = .{ .x = 256 }, .shared = smem + 4 * ids };
    // 256-position pages: the kernel with the page size a constant, page ids in shared memory if they fit
    const f = if (paged) (if (e.kv8) e.prompt_attn.fp8 else if (sg.ptok == 256) (if (ids > 0) e.prompt_attn.bf16_p256_ids else e.prompt_attn.bf16_p256) else e.prompt_attn.bf16) else (if (e.kv8) e.prompt_attn.fp8_whole else e.prompt_attn.bf16_whole);
    if (exactOk(e, sg, rows)) {
        const out = e.y + from * g.q_heads * head_dim * 2;
        try exact(e, sg, layer, rows, from * g.q_heads * head_dim * 2, out);
        if (verify()) {
            // the old kernel into e.pm (unused by a prompt chunk), then a bitwise comparison with the exact rows
            var b = oldInto(e, sg, layer, rows, from * g.q_heads * head_dim * 2, e.pm);
            try cuda.launch.launch(f, cfg, e.stream, &b);
            try checkSame(e, out, rows * g.q_heads * head_dim, layer, sg, rows);
        }
        return;
    }
    try cuda.launch.launch(f, cfg, e.stream, &a);
}

/// Local patch (engine-splitk-exact): TF_QWEN_PROMPT_SPLITK=1 runs a prompt chunk of at most 64 rows over an e4m3
/// cache through prefill_attention_exact.cuh (pass A tile maxima, scan, pass B weights and sums over key segments on
/// every SM, then the l/o chain per head and output-dim slice), bit-identical to hpattn8(_whole)_kernel by
/// construction and checked by TF_QWEN_PROMPT_SPLITK_VERIFY=1 (both kernels, abort on any differing bit).
/// Scratch: the weights in e.po (most_verify x heads x 64 chunks x 256 x 4 bytes = 24 heads x 4096 tiles x 2 KiB),
/// tile maxima, scale factors and sums in e.logits (written only by the head after the last layer); no new memory.
pub const exact_rows = 64; // the tile kernel's one row block; the passes run once a group of 16 rows
const exact_smem_a: u32 = (2 * 32 * 32 + 6 * 16 * 32) * 16; // prefill_attention_exact.cuh A_SMEM
const exact_threads = 32 * 6;
const exact_cw = 2; // XCW: fragments a chain warp
const exact_smem_c: u32 = 4 * 64 * exact_cw * 16; // XCNS x BN x XCW x 16
const exact_segs = 88; // key segments a key head for passes A and B (4 key heads: 352 blocks)
var knob_cached: ?bool = null;
pub fn knob() bool {
    if (knob_cached) |v| return v;
    const v = if (std.c.getenv("TF_QWEN_PROMPT_SPLITK")) |x| std.mem.eql(u8, std.mem.span(x), "1") else false;
    knob_cached = v;
    if (v) std.log.info("TF_QWEN_PROMPT_SPLITK=1: prompt chunks of 1..{d} rows take the exact split attention{s}", .{ exact_rows, if (verify()) " (verified against the tile kernel)" else "" });
    return v;
}
var verify_cached: ?bool = null;
fn verify() bool {
    if (verify_cached) |v| return v;
    const v = if (std.c.getenv("TF_QWEN_PROMPT_SPLITK_VERIFY")) |x| std.mem.eql(u8, std.mem.span(x), "1") else false;
    verify_cached = v;
    return v;
}
pub var exact_calls: u64 = 0;

/// Tiles the tile kernel's block folds: those of its last row (one block up to 64 rows).
fn tilesOf(sg: Seg, rows: usize) usize {
    return (@as(usize, @intCast(sg.len)) + rows - 1) / 64 + 1;
}

/// Whether this chunk takes the exact split: knob, e4m3 cache, the 27B's geometry, few rows, and the scratch fits.
pub fn exactOk(e: *const E.Engine, sg: Seg, rows: usize) bool {
    const g = e.g;
    if (!knob() or !e.kv8 or rows == 0 or rows > exact_rows or g.kv_heads == 0) return false;
    if (g.q_heads / g.kv_heads != 6 or g.q_heads % g.kv_heads != 0 or !g.heads or e.logits == 0) return false;
    const tiles = tilesOf(sg, rows);
    const pa_bytes = g.q_heads * tiles * 2048;
    const stat_bytes = 3 * g.q_heads * tiles * 16 * 4;
    // e.po: most_verify x heads x 64 chunks (cuda_scratch.zig max_chunks) x 256 x 4 bytes
    return pa_bytes <= E.most_verify * g.q_heads * 64 * head_dim * 4 and stat_bytes <= E.most_verify * g.vocab * 2;
}

const Cache = struct { keys: u64, values: u64, kscale: u64, vscale: u64 };
fn cacheOf(e: *const E.Engine, sg: Seg, layer: usize) Cache {
    const kvh: u64 = e.g.kv_heads;
    const cap: u64 = @intCast(sg.cap);
    const heads = kvh * (if (sg.pt != 0) @as(u64, @intCast(sg.ptok)) else cap);
    const keys = sg.kv + layer * 2 * heads * (head_dim + 4);
    const values = keys + heads * head_dim;
    const kscale = values + heads * head_dim;
    return .{ .keys = keys, .values = values, .kscale = kscale, .vscale = kscale + heads * 4 };
}

/// The cache arguments every exact pass takes first (prefill_attention_exact.cuh's flat parameter list).
fn geoArgs(a: *cuda.Args, e: *const E.Engine, sg: Seg, layer: usize, rows: usize, at: u64, r0: usize) void {
    const g = e.g;
    const c = cacheOf(e, sg, layer);
    for ([_]u64{ e.qn + at, c.keys, c.values, c.kscale, c.vscale }) |v| a.add(v);
    for ([_]usize{ @intCast(sg.len), rows, g.q_heads, g.kv_heads, g.q_heads / g.kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(@as(f32, 1.0 / 16.0));
    a.add(@as(c_int, @intCast(sg.cap)));
    a.add(@as(u64, if (sg.pt != 0) sg.pt else 0));
    a.add(@as(i64, if (sg.pt != 0) @as(i64, @intCast(sg.ps)) else 0));
    a.add(@as(c_int, if (sg.pt != 0) sg.ptok else 1));
    a.add(@as(c_int, @intCast(r0))); // R0: this group's first row
    a.add(@as(c_int, @intCast(rows - 1))); // LAST: the block's last row, whose tiles every group folds
}

fn exact(e: *E.Engine, sg: Seg, layer: usize, rows: usize, at: u64, out: u64) !void {
    var r0: usize = 0;
    while (r0 < rows) : (r0 += 16) try exactGroup(e, sg, layer, rows, at, out, r0);
    exact_calls += 1;
}

/// One group of 16 rows (from r0): pass A, scan, pass B, chain; the scratch is reused group after group.
fn exactGroup(e: *E.Engine, sg: Seg, layer: usize, rows: usize, at: u64, out: u64, r0: usize) !void {
    const g = e.g;
    const pg: usize = @intFromBool(sg.pt != 0);
    const tiles = tilesOf(sg, rows);
    const segs = @min(tiles, exact_segs);
    const tps = (tiles + segs - 1) / segs;
    const nseg = (tiles + tps - 1) / tps;
    const stat = g.q_heads * tiles * 16 * 4;
    const tm = e.logits; // the scan writes n over the tile maxima in place
    const sa = tm + stat;
    const rs = sa + stat;
    const pa = e.po;
    const x = e.prompt_attn.x;
    const acfg: cuda.Config = .{ .grid = .{ .x = 1, .y = @intCast(g.kv_heads), .z = @intCast(nseg) }, .block = .{ .x = exact_threads }, .shared = exact_smem_a };
    inline for (0..2) |pass| {
        if (pass == 1) {
            var s: cuda.Args = .{};
            for ([_]u64{ tm, tm, sa }) |v| s.add(v);
            for ([_]usize{ g.q_heads, tiles, tiles }) |v| s.add(@as(c_int, @intCast(v)));
            const scfg: cuda.Config = .{ .grid = .{ .x = @intCast((g.q_heads * 16 + 127) / 128) }, .block = .{ .x = 128 } };
            try cuda.launch.launch(x.scan, scfg, e.stream, &s);
        }
        var a: cuda.Args = .{};
        geoArgs(&a, e, sg, layer, rows, at, r0);
        a.add(@as(c_int, @intCast(tps)));
        a.add(@as(c_int, @intCast(tiles)));
        for ([_]u64{ tm, tm, pa, rs }) |v| a.add(v);
        try cuda.launch.launch(if (pass == 0) x.a[pg] else x.b[pg], acfg, e.stream, &a);
    }
    var c: cuda.Args = .{};
    geoArgs(&c, e, sg, layer, rows, at, r0);
    c.add(@as(c_int, @intCast(tiles)));
    for ([_]u64{ pa, rs, sa, out }) |v| c.add(v);
    const ccfg: cuda.Config = .{ .grid = .{ .x = @intCast(g.kv_heads), .y = @intCast(head_dim / 8 / exact_cw) }, .block = .{ .x = exact_threads }, .shared = exact_smem_c };
    try cuda.launch.launch(x.c[pg], ccfg, e.stream, &c);
}

/// `arguments`' fp8 list with the output at `out` (TF_QWEN_PROMPT_SPLITK_VERIFY's run of the tile kernel).
fn oldInto(e: *const E.Engine, sg: Seg, layer: usize, rows: usize, at: u64, out: u64) cuda.Args {
    const g = e.g;
    const c = cacheOf(e, sg, layer);
    var a: cuda.Args = .{};
    for ([_]u64{ e.qn + at, c.keys, c.values, c.kscale, c.vscale, out }) |v| a.add(v);
    for ([_]usize{ @intCast(sg.len), rows, g.q_heads, g.kv_heads, g.q_heads / g.kv_heads }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(@as(f32, 1.0 / 16.0));
    a.add(@as(c_int, @intCast(sg.cap)));
    if (sg.pt != 0) {
        a.add(sg.pt);
        a.add(@as(i64, @intCast(sg.ps)));
        a.add(@as(c_int, sg.ptok));
    }
    return a;
}

fn checkSame(e: *E.Engine, out: u64, n: usize, layer: usize, sg: Seg, rows: usize) !void {
    try e.d.check(e.d.api.cuMemsetD8Async(e.pl, 0, 4, e.stream.handle), "cuMemsetD8Async");
    var a: cuda.Args = .{};
    for ([_]u64{ out, e.pm }) |v| a.add(v);
    a.add(@as(c_int, @intCast(n)));
    a.add(e.pl);
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast((n + 255) / 256) }, .block = .{ .x = 256 } };
    try cuda.launch.launch(e.prompt_attn.x.diff, cfg, e.stream, &a);
    try e.stream.synchronize();
    var bad: u32 = 0;
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(@ptrCast(&bad), e.pl, 4), "cuMemcpyDtoH");
    verified += 1;
    if (bad != 0) {
        std.log.err("TF_QWEN_PROMPT_SPLITK_VERIFY: {d} of {d} attention words differ (layer {d}, {d} rows at {d}, paged {})", .{ bad, n, layer, rows, sg.len, sg.pt != 0 });
        @panic("TF_QWEN_PROMPT_SPLITK_VERIFY: the exact split attention differs from the tile kernel");
    }
}
pub var verified: u64 = 0;

/// Linear layer `layer`'s delta rule: e.q, e.k, e.v, e.g_, e.beta into e.y, the stream's recurrence updated in place.
pub fn delta(e: *E.Engine, layer: usize, rows: usize) !void {
    const g = e.g;
    const sg = std.mem.bytesToValue(Seg, e.staged.bytes[E.Engine.segs_at..][0..@sizeOf(Seg)]);
    const state = sg.rec + layer * g.v_heads * geometry.dk * geometry.dk * 4;
    var a: cuda.Args = .{};
    for ([_]u64{ e.q, e.k, e.v, e.g_, e.beta, state, state, e.y }) |v| a.add(v);
    for ([_]usize{ rows, g.k_heads, g.v_heads }) |v| a.add(@as(c_int, @intCast(v)));
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(g.v_heads), .y = @intCast(geometry.dk / chain_rows) }, .block = .{ .x = 2 * chain_rows } };
    try cuda.launch.launch(e.prompt_attn.chain, cfg, e.stream, &a);
}

test "Qwen prompt layout: whole ABI omits page metadata and keeps original layer and head strides" {
    const t = std.testing;
    var e: E.Engine = undefined;
    e.g.q_heads = 24;
    e.g.kv_heads = 4;
    e.qn = 0x10000;
    e.y = 0x20000;
    for ([_]bool{ false, true }) |fp8| for ([_]bool{ false, true }) |paged| {
        e.kv8 = fp8;
        var sg = std.mem.zeroes(Seg);
        sg.kv = 0x400000;
        sg.cap = 65536;
        sg.len = 8191;
        sg.pt = if (paged) 0xdead0000 else 0;
        sg.ps = if (paged) 0x100000 else std.math.maxInt(u64);
        sg.ptok = if (paged) 48 else 0;
        for ([_]usize{ 0, 1, 15 }) |layer| for ([_]usize{ 1, 63, 64, 65, 2048 }) |rows| {
            const a = arguments(&e, sg, layer, rows, 0);
            const np: usize = if (fp8) 6 else 4;
            const heads: u64 = 4 * @as(u64, if (paged) 48 else 65536);
            const base = sg.kv + layer * 2 * heads * @as(u64, if (fp8) head_dim + 4 else head_dim * 2);
            try t.expectEqual(np + 7 + @as(usize, if (paged) 3 else 0), a.count);
            try t.expectEqual(e.qn, a.integer(0).?);
            try t.expectEqual(base, a.integer(1).?);
            try t.expectEqual(base + heads * head_dim * @as(u64, if (fp8) 1 else 2), a.integer(2).?);
            if (fp8) {
                try t.expectEqual(base + heads * head_dim * 2, a.integer(3).?);
                try t.expectEqual(base + heads * (head_dim * 2 + 4), a.integer(4).?);
            }
            try t.expectEqual(e.y, a.integer(np - 1).?);
            for ([_]usize{ 8191, rows, 24, 4, 6 }, 0..) |v, i| try t.expectEqual(v, a.integer(np + i).?);
            try t.expectEqual(@as(u32, @bitCast(@as(f32, 1.0 / 16.0))), a.integer(np + 5).?);
            try t.expectEqual(@as(u64, 65536), a.integer(np + 6).?);
            if (paged) {
                try t.expectEqual(sg.pt, a.integer(np + 7).?);
                try t.expectEqual(sg.ps, a.integer(np + 8).?);
                try t.expectEqual(@as(u64, 48), a.integer(np + 9).?);
            }
        };
    };
}

test "Qwen prompt layout: 256-position pages pass their page-id count while every id fits shared memory, else 0" {
    const t = std.testing;
    var e: E.Engine = undefined;
    e.g.q_heads = 24;
    e.g.kv_heads = 4;
    e.qn = 0x10000;
    e.y = 0x20000;
    var sg = std.mem.zeroes(Seg);
    sg.kv = 0x400000;
    sg.cap = 1 << 20;
    sg.pt = 0xdead0000;
    sg.ps = 0x100000;
    sg.ptok = 256;
    // filled positions (prefix + chunk) against the ids it passes: 768 pages of 256 is the shared table's ceiling
    for ([_][3]usize{ .{ 0, 1, 1 }, .{ 255, 1, 1 }, .{ 256, 1, 2 }, .{ 28672, 4096, 128 }, .{ 192512, 4096, 768 }, .{ 192513, 4096, 0 }, .{ 196608, 1, 0 } }) |c| {
        sg.len = @intCast(c[0]);
        for ([_]bool{ false, true }) |fp8| {
            e.kv8 = fp8;
            const a = arguments(&e, sg, 1, c[1], 0);
            const np: usize = if (fp8) 6 else 4;
            // fp8 pages take hpattn8_kernel, which takes the page size
            try t.expectEqual(@as(u64, if (fp8) 256 else c[2]), a.integer(np + 9).?);
        }
        try t.expectEqual(@as(u32, @intCast(c[2])), pageIds(sg, c[1]));
    }
}
