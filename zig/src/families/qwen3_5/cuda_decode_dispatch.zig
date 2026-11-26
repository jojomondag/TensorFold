//! Local patch (engine-1.2.10-decode): TF_QWEN_DECODE_DISPATCH=1 picks, per verify forward, the fastest decode attention
//! kernel among bit-identical ones (measured in tools/decode-bench/kd: every kernel writes the same PM/PL/PO bits):
//!   1-5 live rows, one stream, e4m3 (whole or paged): MT2 (tf_q35_attn_rows8_mt2[_whole], 32 lines a block, two
//!     blocks an SM): 0.20 against 0.42-0.44 ms a layer at 140k, faster at every measured context from 2k;
//!   6-10 live rows, one stream, whole e4m3 cache of at least w2_min cached tokens: tf_q35_attn_rows8_w2_whole (a warp
//!     a 16-line m-tile): 0.35-0.39 against 0.44 at 140k, 0.59-0.64 against 0.70-0.76 at 245k; below ~136k it is not
//!     reliably faster (8k: 1.4x slower; 49k-131k: up to 1.1x), so those keep the production kernel;
//!   everything else: tf_q35_attn_rows8(_whole), unchanged.
//! TF_QWEN_DECODE_VERIFY=1 runs every dispatched forward uncaptured, the production kernel into spare partials beside
//! the dispatched one, compares every word and panics on a difference, logging counts per kernel, layout and rows;
//! TF_QWEN_DECODE_VERIFY_FAULT=1 flips one bit first (its negative control: it must panic).
//! TF_QWEN_DECODE_DUMP=FILE appends a 64-bit hash of each verified row's logits (every draws/logits forward).
const std = @import("std");
const cuda = @import("cuda");

/// The cached-token floor for the w2 kernel (measured crossover: never slower from ~136k, every row count 6-10).
pub const w2_min: usize = 139264;

fn flag(comptime name: [:0]const u8, cache: *?bool) bool {
    if (cache.*) |v| return v;
    const v = if (std.c.getenv(name.ptr)) |x| std.mem.eql(u8, std.mem.span(x), "1") else false;
    cache.* = v;
    return v;
}
var knob_c: ?bool = null;
var verify_c: ?bool = null;
var fault_c: ?bool = null;
pub fn knob() bool {
    const first = knob_c == null;
    const v = flag("TF_QWEN_DECODE_DISPATCH", &knob_c);
    if (first and v) std.log.info("TF_QWEN_DECODE_DISPATCH=1: decode attention 1-5 rows MT2, 6-10 rows over {d}+ whole cached tokens w2{s}", .{ w2_min, if (verifyOn()) " (verified against tf_q35_attn_rows8)" else "" });
    return v;
}
pub fn verifyOn() bool {
    return flag("TF_QWEN_DECODE_VERIFY", &verify_c);
}
fn faultOn() bool {
    return flag("TF_QWEN_DECODE_VERIFY_FAULT", &fault_c);
}

/// The kernel a verify forward of `rows` live rows takes; sets shape.mt2 / shape.w2 (both part of the graph key).
pub fn choose(shape: anytype, fp8: bool, rows: usize, segments: usize, cached: usize) void {
    if (!fp8 or segments != 1 or shape.join or rows == 0) return;
    if (rows <= 5) {
        shape.mt2 = true;
    } else if (rows <= 10 and !shape.paged and cached >= w2_min) {
        shape.w2 = true;
    }
}

/// Live rows of the forward under way (the body sees the window bucket).
pub var live_rows: usize = 0;

const Spare = struct { pm: cuda.DeviceBuffer, pl: cuda.DeviceBuffer, po: cuda.DeviceBuffer, bad: cuda.DeviceBuffer };
var spare: ?Spare = null;
var counts: [3][2][17]u64 = std.mem.zeroes([3][2][17]u64);
var checks: u64 = 0;

fn spareOf(e: anytype) !Spare {
    if (spare) |s| return s;
    const g = e.g;
    const parts = @import("cuda_engine.zig").most_verify * g.q_heads * 64;
    const s: Spare = .{
        .pm = try cuda.DeviceBuffer.alloc(e.d, parts * 4),
        .pl = try cuda.DeviceBuffer.alloc(e.d, parts * 4),
        .po = try cuda.DeviceBuffer.alloc(e.d, parts * 256 * 4),
        .bad = try cuda.DeviceBuffer.alloc(e.d, 64),
    };
    spare = s;
    return s;
}

fn words(e: anytype) [2]usize {
    const n = live_rows * e.g.q_heads * 64;
    return .{ n, n * 256 };
}

/// Before a dispatched layer's launches: the live partials zeroed in both sets, so no stale word can differ.
pub fn clear(e: anytype) !void {
    const s = try spareOf(e);
    const w = words(e);
    for ([_]u64{ e.pm, e.pl, s.pm.ptr, s.pl.ptr }) |p| try e.d.check(e.d.api.cuMemsetD8Async(p, 0, w[0] * 4, e.stream.handle), "cuMemsetD8Async");
    for ([_]u64{ e.po, s.po.ptr }) |p| try e.d.check(e.d.api.cuMemsetD8Async(p, 0, w[1] * 4, e.stream.handle), "cuMemsetD8Async");
}

/// After the dispatched kernel: the production kernel into the spare partials, every word compared; panics on any.
pub fn check(e: anytype, mt2: bool, w2: bool, paged: bool, layer: c_int, a: anytype, ra: anytype, total: usize, groups: usize) !void {
    const s = try spareOf(e);
    const g = e.g;
    // a's and ra's last three fields are the partials: the same launches into the spare set
    const args = .{ a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], s.pm.ptr, s.pl.ptr, s.po.ptr };
    const rows_args = .{ ra[0], ra[1], ra[2], ra[3], ra[4], ra[5], ra[6], ra[7], ra[8], s.pm.ptr, s.pl.ptr, s.po.ptr };
    try e.run(if (paged) e.fp8.attn_partial else e.fp8.attn_partial8_whole, .{ total, 64, g.kv_heads }, .{ 128, 1, 1 }, args);
    try e.run(if (paged) e.fp8.attn_rows else e.fp8.attn_rows8_whole, .{ groups, 64, g.kv_heads }, .{ 256, 1, 1 }, rows_args);
    if (faultOn()) {
        var f: cuda.Args = .{};
        f.add(e.po);
        try cuda.launch.launch(e.mt2.flip, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1 } }, e.stream, &f);
    }
    try e.d.check(e.d.api.cuMemsetD8Async(s.bad.ptr, 0, 4, e.stream.handle), "cuMemsetD8Async");
    const w = words(e);
    for ([_][2]u64{ .{ e.pm, s.pm.ptr }, .{ e.pl, s.pl.ptr }, .{ e.po, s.po.ptr } }, [_]usize{ w[0], w[0], w[1] }) |pair, n| {
        var d: cuda.Args = .{};
        d.add(pair[0]);
        d.add(pair[1]);
        d.add(@as(u64, n));
        d.add(s.bad.ptr);
        try cuda.launch.launch(e.mt2.diff, .{ .grid = .{ .x = @intCast((n + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &d);
    }
    try e.stream.synchronize();
    var bad: u32 = 0;
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(@ptrCast(&bad), s.bad.ptr, 4), "cuMemcpyDtoH");
    const kind: usize = if (w2) 1 else if (mt2) 0 else 2; // 2: the production kernel against itself (every round is
    // verified, so the lane host's live round costs stay comparable across window sizes and keep choosing as it would)
    counts[kind][@intFromBool(paged)][@min(live_rows, 16)] += 1;
    checks += 1;
    if (bad != 0) {
        std.log.err("TF_QWEN_DECODE_VERIFY: {d} partial words differ: {s} {s}, {d} rows, layer {d}", .{ bad, if (w2) "w2" else if (mt2) "mt2" else "rows8", if (paged) "paged" else "whole", live_rows, layer });
        @panic("TF_QWEN_DECODE_VERIFY: a dispatched decode attention kernel differs from tf_q35_attn_rows8");
    }
    if (checks == 1 or checks % 2048 == 0) logCounts();
}

fn logCounts() void {
    var buf: [2048]u8 = undefined;
    var n: usize = 0;
    for (0..3) |k| for (0..2) |p| for (0..17) |r| if (counts[k][p][r] > 0) {
        const piece = std.fmt.bufPrint(buf[n..], " {s}/{s}/{d}rows={d}", .{ if (k == 1) "w2" else if (k == 0) "mt2" else "rows8", if (p == 1) "paged" else "whole", r, counts[k][p][r] }) catch break;
        n += piece.len;
    };
    std.log.info("decodeverify: {d} layer calls equal bit for bit:{s}", .{ checks, buf[0..n] });
}

/// TF_QWEN_DECODE_DUMP: each verified row's logits (bf16, before penalties) hashed into row_hash; the host's verify and
/// one-row paths then write (key, hash) records, key = the row's whole token prefix hashed (context through the cache
/// plus its window path), so rows verified in both runs can be paired whatever windows the lane host chose.
pub var row_hash: [@import("cuda_engine.zig").most_verify]u64 = undefined;
var dump_path_c: ?[*:0]const u8 = null;
var dump_checked = false;
pub fn dumpPath() ?[*:0]const u8 {
    if (!dump_checked) {
        dump_path_c = std.c.getenv("TF_QWEN_DECODE_DUMP");
        dump_checked = true;
    }
    return dump_path_c;
}
pub fn dump(e: anytype, rows: usize) !void {
    if (dumpPath() == null) return;
    const g = e.g;
    try e.stream.synchronize();
    const host = e.host_logits.bytes[0 .. rows * g.vocab * 2];
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(@ptrCast(host.ptr), e.logits, host.len), "cuMemcpyDtoH");
    for (0..rows) |r| row_hash[r] = std.hash.Wyhash.hash(0, host[r * g.vocab * 2 ..][0 .. g.vocab * 2]);
}

/// The prefix key of a stream's context through `len` tokens (the cache's rows).
pub fn prefixKey(context: []const u32, len: usize) u64 {
    return std.hash.Wyhash.hash(0x5eed, std.mem.sliceAsBytes(context[0..@min(len, context.len)]));
}

/// One record: the row's key (prefix key, then its path tokens) and its logits hash.
pub fn record(base: u64, path: []const u32, logits: u64) void {
    const path_ = dumpPath() orelse return;
    const key = std.hash.Wyhash.hash(base, std.mem.sliceAsBytes(path));
    const fp = std.c.fopen(path_, "ab") orelse return;
    defer _ = std.c.fclose(fp);
    const rec = [2]u64{ key, logits };
    _ = std.c.fwrite(@ptrCast(&rec), 16, 1, fp);
}
