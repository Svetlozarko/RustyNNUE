//! Leela Chess Zero (Lc0) training data converted to data format v4: the `lc0conv` command.
//! Nothing else in the engine calls this module.
//!
//! Lc0 publishes its self-play training data under the Open Database License (contents under the
//! Database Contents License; the obligations are in `logs/ideas/leela/NOTES.md`) as hourly tar
//! files of gzip "chunks": one game per chunk, each a run of fixed-size records in game order,
//! V6TrainingData (8,356 bytes) or V7 (8,396 bytes: V6 plus 40 bytes at the end). This module
//! reads them with its own tar, gzip and inflate code (nothing is extracted to disk and nothing in
//! the files is executed), rebuilds each position and writes the survivors of datagen's
//! write-time filters as v4 records.
//!
//! Fields used (byte offsets): version u32 @0, input_format u32 @4, planes u64[104] @7440 (the
//! current position is planes 0..12: our pawn, knight, bishop, rook, queen, king, then theirs),
//! castling bytes @8272..8276 (only to tell Chess960 / DFRC games apart), side_to_move_or_enpassant @8276, rule50_count @8277, invariance_info @8278, best_q f32 @8284,
//! best_d @8292, result_q @8308, result_d @8312, played_idx u16 @8344, best_idx u16 @8346.
//!
//! Frame of a record: the planes are seen from the side to move (for Black the board is mirrored
//! rank 1 <-> 8 and the colours swapped), every plane is stored with the bits of each byte reversed
//! (stored bit 8r + 7 - f is square (f, r)), and in the canonical input formats (3, 4, 5, 132, 133)
//! the position may be transformed by a board symmetry (invariance_info bits 0-2: flip files,
//! mirror ranks, transpose; applied in that order; only without castling rights, and mirror /
//! transpose only without pawns). The decoder undoes them in reverse order and then the colour
//! flip. Move indices (best_idx, played_idx) refer to the 1858-entry policy list in the same
//! transformed side-to-move frame. Every symmetry used is a symmetry of the positions it is applied
//! to, so even a wrong guess about which diagonal "transpose" means would still give an equivalent
//! position; the played-move continuity check in the statistics tests the whole mapping on real
//! games.
//!
//! Labels: score = 99 ln((1 + q) / (1 - q)) centipawns from best_q (q = W - L for the side to move),
//! so that the trainer's score target sigmoid(score / 99) equals Lc0's expected score (1 + q) / 2.
//! Result from result_q (+1 win, -1 loss, otherwise draw; side to move). Halfmove clock =
//! rule50_count; ply = the record's index in its game. Castling rights and the en-passant square
//! are not stored, exactly as in datagen's records.
//!
//! Filters, as datagen's: fewer than `min_pieces` (6) pieces (datagen ends its games at the 5-man
//! Syzygy positions, so its files hold none), side to move in check, best move a capture or a
//! promotion (noisy), |score| > score_cap (3000), duplicates (64 MB lossy table); further records
//! marked for deletion by Lc0's rescorer, records whose best move is not legal in the rebuilt
//! position, and malformed ones.

use crate::*;

/// Record sizes of V6TrainingData and V7TrainingData.
pub(crate) const LC0_V6_BYTES: usize = 8356;
pub(crate) const LC0_V7_BYTES: usize = 8396;
const OFF_FORMAT: usize = 4;
const OFF_PLANES: usize = 7440;
const OFF_CASTLING: usize = 8272;
const OFF_STM_EP: usize = 8276;
const OFF_RULE50: usize = 8277;
const OFF_INVARIANCE: usize = 8278;
const OFF_BEST_Q: usize = 8284;
const OFF_BEST_D: usize = 8292;
const OFF_RESULT_Q: usize = 8308;
const OFF_RESULT_D: usize = 8312;
const OFF_PLAYED_IDX: usize = 8344;
const OFF_BEST_IDX: usize = 8346;
/// Largest decompressed game accepted (a guard against corrupt or hostile members): 2,000 V7 records.
const MAX_GAME_BYTES: usize = 2000 * LC0_V7_BYTES;
/// Largest tar member read; bigger members are skipped.
const MAX_MEMBER_BYTES: u64 = 64 << 20;
/// Score scale of the conversion: the trainer's wdl_scale (target = sigmoid(score / 99)).
pub(crate) const LC0_CP_SCALE: f64 = 99.0;

// ==========================================
// CRC-32 (gzip trailer check)
// ==========================================

static CRC32_TABLE: LazyLock<[[u32; 256]; 8]> = LazyLock::new(|| {
    let mut t = [[0u32; 256]; 8];
    for (i, e) in t[0].iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *e = c;
    }
    for i in 0..256 {
        for k in 1..8 {
            let p = t[k - 1][i];
            t[k][i] = (p >> 8) ^ t[0][(p & 0xFF) as usize];
        }
    }
    t
});

/// Takes one from a counter that stops at zero: true when it was above zero.
fn take_one(n: &AtomicUsize) -> bool {
    let mut v = n.load(Ordering::Relaxed);
    while v > 0 {
        match n.compare_exchange_weak(v, v - 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(now) => v = now,
        }
    }
    false
}

/// CRC-32 (IEEE, as in gzip), eight bytes at a time.
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let t = &*CRC32_TABLE;
    let mut c = !0u32;
    let (chunks, rest) = data.as_chunks::<8>();
    for w in chunks {
        let lo = c ^ u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        c = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][w[4] as usize]
            ^ t[2][w[5] as usize]
            ^ t[1][w[6] as usize]
            ^ t[0][w[7] as usize];
    }
    for &b in rest {
        c = t[0][((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

// ==========================================
// INFLATE (RFC 1951) AND GZIP (RFC 1952)
// ==========================================

/// LSB-first bit reader. Past the end of the input it reads zeros; `overrun` tells whether any of
/// them were consumed.
struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    buf: u64,
    n: u32,
}

impl<'a> Bits<'a> {
    fn new(d: &'a [u8]) -> Self {
        Self { d, pos: 0, buf: 0, n: 0 }
    }

    /// Makes at least 56 bits available.
    #[inline(always)]
    fn refill(&mut self) {
        if self.n >= 56 {
            return;
        }
        if self.pos + 8 <= self.d.len() {
            let w = u64::from_le_bytes(self.d[self.pos..self.pos + 8].try_into().expect("8 bytes"));
            self.buf |= w << self.n;
            let take = (63 - self.n) / 8;
            self.pos += take as usize;
            self.n += take * 8;
        } else {
            while self.n <= 56 {
                let b = self.d.get(self.pos).copied().unwrap_or(0);
                self.buf |= u64::from(b) << self.n;
                self.pos += 1;
                self.n += 8;
            }
        }
    }

    #[inline(always)]
    fn peek(&self, k: u32) -> u32 {
        (self.buf & ((1u64 << k) - 1)) as u32
    }

    #[inline(always)]
    fn skip(&mut self, k: u32) {
        self.buf >>= k;
        self.n -= k;
    }

    /// Reads `k` <= 32 bits.
    #[inline(always)]
    fn take(&mut self, k: u32) -> u32 {
        self.refill();
        let v = self.peek(k);
        self.skip(k);
        v
    }

    /// Bytes consumed so far, counting a partly used byte as used.
    fn consumed(&self) -> usize {
        (self.pos * 8 - self.n as usize).div_ceil(8)
    }

    fn overrun(&self) -> bool {
        self.consumed() > self.d.len()
    }
}

/// Canonical Huffman decoder: one table indexed by the next `bits` input bits (bit-reversed codes);
/// an entry is symbol << 4 | code length, 0 for bit patterns no code starts with.
struct Huff {
    t: Vec<u16>,
    bits: u32,
}

impl Huff {
    fn new(lens: &[u8]) -> Result<Self, &'static str> {
        let max = u32::from(lens.iter().copied().max().unwrap_or(0));
        if max > 15 {
            return Err("code length above 15");
        }
        let bits = max.max(1);
        let mut count = [0u32; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut left = 1i64;
        for &c in &count[1..] {
            left = 2 * left - i64::from(c);
            if left < 0 {
                return Err("over-subscribed code");
            }
        }
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for l in 1..16 {
            code = (code + count[l - 1]) << 1;
            next[l] = code;
        }
        let mut t = vec![0u16; 1 << bits];
        for (sym, &l) in lens.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let l = u32::from(l);
            let c = next[l as usize];
            next[l as usize] += 1;
            let mut i = (c.reverse_bits() >> (32 - l)) as usize;
            while i < t.len() {
                t[i] = ((sym as u16) << 4) | l as u16;
                i += 1 << l;
            }
        }
        Ok(Self { t, bits })
    }

    /// Next symbol; the caller has refilled the reader.
    #[inline(always)]
    fn decode(&self, b: &mut Bits) -> Result<usize, &'static str> {
        let e = self.t[b.peek(self.bits) as usize];
        let l = u32::from(e & 15);
        if l == 0 {
            return Err("invalid Huffman code");
        }
        b.skip(l);
        Ok(usize::from(e >> 4))
    }
}

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
/// Order in which the code-length code lengths of a dynamic block are stored.
const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

static FIXED_CODES: LazyLock<(Huff, Huff)> = LazyLock::new(|| {
    let mut lit = [8u8; 288];
    lit[144..256].fill(9);
    lit[256..280].fill(7);
    (Huff::new(&lit).expect("fixed literal code"), Huff::new(&[5u8; 30]).expect("fixed distance code"))
});

/// Decodes the symbols of one compressed block into `out`.
fn inflate_codes(b: &mut Bits, out: &mut Vec<u8>, lit: &Huff, dist: &Huff, limit: usize) -> Result<(), &'static str> {
    loop {
        b.refill();
        let s = lit.decode(b)?;
        if s < 256 {
            out.push(s as u8);
            if out.len() > limit {
                return Err("output above the size limit");
            }
            continue;
        }
        if s == 256 {
            return if b.overrun() { Err("truncated stream") } else { Ok(()) };
        }
        let s = s - 257;
        if s >= 29 {
            return Err("invalid length symbol");
        }
        let len = usize::from(LEN_BASE[s]) + b.peek(u32::from(LEN_EXTRA[s])) as usize;
        b.skip(u32::from(LEN_EXTRA[s]));
        let d = dist.decode(b)?;
        if d >= 30 {
            return Err("invalid distance symbol");
        }
        let dd = usize::from(DIST_BASE[d]) + b.peek(u32::from(DIST_EXTRA[d])) as usize;
        b.skip(u32::from(DIST_EXTRA[d]));
        if dd > out.len() {
            return Err("distance before the start of the output");
        }
        if out.len() + len > limit {
            return Err("output above the size limit");
        }
        let start = out.len() - dd;
        if dd >= len {
            out.extend_from_within(start..start + len);
        } else {
            for k in 0..len {
                let c = out[start + k];
                out.push(c);
            }
        }
        if b.pos > b.d.len() + 16 {
            return Err("truncated stream");
        }
    }
}

/// Inflates one raw deflate stream from `data`, appending at most `limit` bytes in all to `out`.
/// Returns the number of input bytes the stream used.
pub(crate) fn inflate(data: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<usize, &'static str> {
    let mut b = Bits::new(data);
    loop {
        b.refill();
        let last = b.peek(1);
        b.skip(1);
        let kind = b.peek(2);
        b.skip(2);
        match kind {
            0 => {
                let k = b.n % 8;
                b.skip(k);
                // Rewind the reader to the byte boundary and copy straight from the input.
                let mut p = b.pos - (b.n / 8) as usize;
                if p + 4 > data.len() {
                    return Err("truncated stored block");
                }
                let len = usize::from(u16::from_le_bytes([data[p], data[p + 1]]));
                let nlen = u16::from_le_bytes([data[p + 2], data[p + 3]]);
                if len != usize::from(!nlen) {
                    return Err("stored block length check");
                }
                p += 4;
                if p + len > data.len() {
                    return Err("truncated stored block");
                }
                if out.len() + len > limit {
                    return Err("output above the size limit");
                }
                out.extend_from_slice(&data[p..p + len]);
                b = Bits { d: data, pos: p + len, buf: 0, n: 0 };
            }
            1 => {
                let (lit, dist) = &*FIXED_CODES;
                inflate_codes(&mut b, out, lit, dist, limit)?;
            }
            2 => {
                let hlit = b.take(5) as usize + 257;
                let hdist = b.take(5) as usize + 1;
                let hclen = b.take(4) as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err("too many length or distance codes");
                }
                let mut cl = [0u8; 19];
                for &i in &CL_ORDER[..hclen] {
                    cl[i] = b.take(3) as u8;
                }
                let clh = Huff::new(&cl)?;
                let mut lens = [0u8; 286 + 30];
                let mut i = 0;
                while i < hlit + hdist {
                    b.refill();
                    let (v, r) = match clh.decode(&mut b)? {
                        s @ 0..=15 => (s as u8, 1),
                        16 => {
                            if i == 0 {
                                return Err("repeat with no previous length");
                            }
                            (lens[i - 1], 3 + b.take(2) as usize)
                        }
                        17 => (0, 3 + b.take(3) as usize),
                        _ => (0, 11 + b.take(7) as usize),
                    };
                    if i + r > hlit + hdist {
                        return Err("code lengths overflow");
                    }
                    lens[i..i + r].fill(v);
                    i += r;
                }
                if lens[256] == 0 {
                    return Err("no end-of-block code");
                }
                let lit = Huff::new(&lens[..hlit])?;
                let dist = Huff::new(&lens[hlit..hlit + hdist])?;
                inflate_codes(&mut b, out, &lit, &dist, limit)?;
            }
            _ => return Err("invalid block type"),
        }
        if b.overrun() {
            return Err("truncated stream");
        }
        if last == 1 {
            return Ok(b.consumed());
        }
    }
}

/// Decompresses a gzip file (one or more members; trailing zero bytes are ignored) into `out`,
/// checking every member's CRC-32 and length.
pub(crate) fn gunzip(data: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<(), &'static str> {
    out.clear();
    let mut p = 0;
    loop {
        let d = &data[p..];
        if d.len() < 18 || d[0] != 0x1f || d[1] != 0x8b || d[2] != 8 {
            return Err("not a gzip member");
        }
        let flg = d[3];
        if flg & 0xE0 != 0 {
            return Err("reserved gzip flags");
        }
        let mut h = 10;
        if flg & 4 != 0 {
            if h + 2 > d.len() {
                return Err("truncated gzip header");
            }
            h += 2 + usize::from(u16::from_le_bytes([d[h], d[h + 1]]));
        }
        for bit in [8u8, 16] {
            if flg & bit != 0 {
                h += d.get(h..).and_then(|r| r.iter().position(|&x| x == 0)).ok_or("truncated gzip header")? + 1;
            }
        }
        if flg & 2 != 0 {
            h += 2;
        }
        if h > d.len() {
            return Err("truncated gzip header");
        }
        let start = out.len();
        let used = inflate(&d[h..], out, limit)?;
        let t = h + used;
        if t + 8 > d.len() {
            return Err("truncated gzip trailer");
        }
        let crc = u32::from_le_bytes(d[t..t + 4].try_into().expect("4 bytes"));
        let size = u32::from_le_bytes(d[t + 4..t + 8].try_into().expect("4 bytes"));
        if crc32(&out[start..]) != crc || (out.len() - start) as u32 != size {
            return Err("gzip CRC or length mismatch");
        }
        p += t + 8;
        if p >= data.len() || data[p..].iter().all(|&x| x == 0) {
            return Ok(());
        }
    }
}

// ==========================================
// TAR
// ==========================================

fn parse_octal(f: &[u8]) -> Option<u64> {
    let s: Vec<u8> = f.iter().copied().take_while(|&c| c != 0).filter(|&c| c != b' ').collect();
    if s.is_empty() {
        return Some(0);
    }
    s.iter().try_fold(0u64, |a, &c| (b'0'..=b'7').contains(&c).then(|| a.checked_mul(8).map(|v| v + u64::from(c - b'0')))?)
}

/// Member size: octal, or the base-256 form (high bit of the first byte set) for large members.
fn parse_tar_size(f: &[u8]) -> Option<u64> {
    if f[0] & 0x80 != 0 {
        f[1..].iter().try_fold(u64::from(f[0] & 0x7F), |a, &c| a.checked_mul(256).map(|v| v + u64::from(c)))
    } else {
        parse_octal(f)
    }
}

/// Fills `buf` completely; `Ok(false)` at a clean end of input.
fn read_block(r: &mut impl Read, buf: &mut [u8]) -> io::Result<bool> {
    let mut got = 0;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) if got == 0 => return Ok(false),
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated tar block")),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn skip_bytes(r: &mut impl Read, n: u64) -> io::Result<()> {
    let got = io::copy(&mut r.take(n), &mut io::sink())?;
    if got == n {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated tar member"))
    }
}

/// Calls `f(name, bytes)` for every regular file of the tar stream `r` (ustar, GNU long names;
/// other entries and members above 64 MB are skipped). Header checksums are checked. Returns the
/// number of files passed to `f`.
pub(crate) fn tar_members(r: &mut impl Read, mut f: impl FnMut(&str, &[u8])) -> io::Result<u64> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let mut h = [0u8; 512];
    let mut data = Vec::new();
    let mut long_name: Option<String> = None;
    let mut n = 0;
    while read_block(r, &mut h)? {
        if h.iter().all(|&x| x == 0) {
            break;
        }
        let sum: u64 = h.iter().enumerate().map(|(i, &x)| if (148..156).contains(&i) { 32 } else { u64::from(x) }).sum();
        if parse_octal(&h[148..156]) != Some(sum) {
            return Err(bad("tar header checksum mismatch"));
        }
        let size = parse_tar_size(&h[124..136]).ok_or_else(|| bad("bad tar member size"))?;
        let padding = size.div_ceil(512) * 512 - size;
        let kind = h[156];
        let field = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]).into_owned();
        let name = long_name.take().unwrap_or_else(|| {
            let (prefix, base) = (field(&h[345..500]), field(&h[0..100]));
            if &h[257..262] == b"ustar" && !prefix.is_empty() {
                format!("{}/{}", prefix, base)
            } else {
                base
            }
        });
        if (kind == b'0' || kind == 0) && size <= MAX_MEMBER_BYTES {
            data.resize(size as usize, 0);
            r.read_exact(&mut data)?;
            skip_bytes(r, padding)?;
            f(&name, &data);
            n += 1;
        } else if kind == b'L' && size <= 4096 {
            data.resize(size as usize, 0);
            r.read_exact(&mut data)?;
            skip_bytes(r, padding)?;
            long_name = Some(field(&data));
        } else {
            skip_bytes(r, size + padding)?;
        }
    }
    Ok(n)
}

// ==========================================
// POLICY INDEX AND RECORDS
// ==========================================

/// Lc0's 1858 policy moves in index order as (from, to, promotion role or 0), in the side-to-move
/// frame (a1 = 0). From squares a1, b1, ..., h8; for each, every queen-line and knight destination
/// in ascending square order (1792 moves; among them a pawn move from rank 7 to rank 8 is the knight
/// promotion); then the 66 queen / rook / bishop promotions: a7..h7 by file, destination file
/// ascending, q, r, b.
pub(crate) static LC0_POLICY: LazyLock<Vec<(u8, u8, u8)>> = LazyLock::new(|| {
    let mut v = Vec::with_capacity(1858);
    for from in 0..64i32 {
        let (ff, fr) = (from % 8, from / 8);
        for to in 0..64i32 {
            let (df, dr) = ((to % 8 - ff).abs(), (to / 8 - fr).abs());
            let line = to != from && (df == 0 || dr == 0 || df == dr);
            let knight = (df == 1 && dr == 2) || (df == 2 && dr == 1);
            if line || knight {
                v.push((from as u8, to as u8, 0));
            }
        }
    }
    for f in 0..8i32 {
        for tf in (f - 1)..=(f + 1) {
            if (0..8).contains(&tf) {
                for role in [QUEEN, ROOK, BISHOP] {
                    v.push((48 + f as u8, 56 + tf as u8, role as u8));
                }
            }
        }
    }
    v
});

/// The fields of one Lc0 record that the conversion uses.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Lc0Record {
    pub(crate) version: u32,
    pub(crate) format: u32,
    /// Piece masks of the current position (our P N B R Q K, their P N B R Q K), a1 = bit 0, in the
    /// record's (transformed, side-to-move) frame.
    pub(crate) planes: [u64; 12],
    /// Castling bytes (us O-O-O, us O-O, them O-O-O, them O-O; non-zero = the right; rook file masks from format 2).
    pub(crate) castling: [u8; 4],
    pub(crate) black: bool,
    pub(crate) transform: u8,
    pub(crate) rule50: u8,
    /// Marked for deletion by the rescorer (invariance_info bit 6).
    pub(crate) deleted: bool,
    pub(crate) best_q: f32,
    pub(crate) best_d: f32,
    pub(crate) result_q: f32,
    pub(crate) result_d: f32,
    pub(crate) played_idx: u16,
    pub(crate) best_idx: u16,
}

#[inline(always)]
fn reverse_bits_in_bytes(v: u64) -> u64 {
    v.reverse_bits().swap_bytes()
}

fn f32_at(r: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(r[o..o + 4].try_into().expect("4 bytes"))
}

/// Record size of an Lc0 data version (6 or 7; the earlier versions lack the result fields).
pub(crate) fn lc0_record_bytes(version: u32) -> Option<usize> {
    match version {
        6 => Some(LC0_V6_BYTES),
        7 => Some(LC0_V7_BYTES),
        _ => None,
    }
}

pub(crate) fn parse_lc0_record(r: &[u8]) -> Result<Lc0Record, &'static str> {
    if r.len() < LC0_V6_BYTES {
        return Err("short record");
    }
    let version = u32::from_le_bytes(r[0..4].try_into().expect("4 bytes"));
    if lc0_record_bytes(version).is_none() {
        return Err("unsupported version");
    }
    let format = u32::from_le_bytes(r[OFF_FORMAT..OFF_FORMAT + 4].try_into().expect("4 bytes"));
    let inv = r[OFF_INVARIANCE];
    let (black, transform) = match format {
        1 | 2 => (r[OFF_STM_EP] != 0, 0),
        3 | 4 | 5 | 132 | 133 => (inv & 0x80 != 0, inv & 7),
        _ => return Err("unknown input format"),
    };
    let mut planes = [0u64; 12];
    for (i, p) in planes.iter_mut().enumerate() {
        let o = OFF_PLANES + 8 * i;
        *p = reverse_bits_in_bytes(u64::from_le_bytes(r[o..o + 8].try_into().expect("8 bytes")));
    }
    Ok(Lc0Record {
        version,
        format,
        castling: [r[OFF_CASTLING], r[OFF_CASTLING + 1], r[OFF_CASTLING + 2], r[OFF_CASTLING + 3]],
        planes,
        black,
        transform,
        rule50: r[OFF_RULE50],
        deleted: inv & 0x40 != 0,
        best_q: f32_at(r, OFF_BEST_Q),
        best_d: f32_at(r, OFF_BEST_D),
        result_q: f32_at(r, OFF_RESULT_Q),
        result_d: f32_at(r, OFF_RESULT_D),
        played_idx: u16::from_le_bytes([r[OFF_PLAYED_IDX], r[OFF_PLAYED_IDX + 1]]),
        best_idx: u16::from_le_bytes([r[OFF_BEST_IDX], r[OFF_BEST_IDX + 1]]),
    })
}

/// A square of the record's frame on the real board: undo transpose, mirror, flip (the reverse of
/// the order Lc0 applies them), then the side-to-move flip.
#[inline(always)]
pub(crate) fn lc0_square(sq: usize, transform: u8, black: bool) -> usize {
    let mut s = sq;
    if transform & 4 != 0 {
        s = (s % 8) * 8 + s / 8;
    }
    if transform & 2 != 0 {
        s ^= 56;
    }
    if transform & 1 != 0 {
        s ^= 7;
    }
    if black {
        s ^= 56;
    }
    s
}

/// The real board of a record: pieces, side to move and the 50-move counter (no castling rights,
/// no en-passant square), round-tripped through FEN so that every hash is right and illegal
/// positions are rejected. None for malformed records.
pub(crate) fn lc0_board(rec: &Lc0Record) -> Option<Board> {
    let mut b = Board::empty();
    let us = usize::from(rec.black);
    for (i, &m) in rec.planes.iter().enumerate() {
        let color = if i < 6 { us } else { 1 - us };
        let p = color * 6 + i % 6;
        let mut bits = m;
        while bits != 0 {
            let sq = lc0_square(pop_lsb(&mut bits), rec.transform, rec.black);
            if b.mailbox[sq] != NO_PIECE {
                return None;
            }
            b.put(p, sq);
        }
    }
    let mut pr = PosRec::from_board(&b, 0, 0.5);
    pr.stm = us as u8;
    pr.halfmoves = rec.rule50.min(100);
    pr.to_board()
}

/// Whether a game whose first record is `rec` (rebuilt as `board`) starts from a Chess960 / DFRC
/// position: either a full start position (32 pieces, every pawn and piece on its home rank)
/// whose back rank differs from RNBQKBNR for either side, or a side with a castling right whose
/// king is not on its e-file home square or whose castling rook is not in its corner. Standard
/// chess (from the start or a book position) never shows either.
pub(crate) fn lc0_nonstandard_start(rec: &Lc0Record, board: &Board) -> bool {
    const BACK: [usize; 8] = [3, 1, 2, 4, 5, 2, 1, 3];
    let kind = |sq: usize| -> Option<(usize, usize)> {
        let p = board.mailbox[sq];
        (p != NO_PIECE).then(|| (usize::from(p) / 6, usize::from(p) % 6))
    };
    let full = board.occ[2].count_ones() == 32
        && (0..8).all(|f| kind(8 + f) == Some((0, 0)) && kind(48 + f) == Some((1, 0)) && kind(f).is_some_and(|(c, _)| c == 0) && kind(56 + f).is_some_and(|(c, _)| c == 1));
    if full && (0..8).any(|f| kind(f) != Some((0, BACK[f])) || kind(56 + f) != Some((1, BACK[f]))) {
        return true;
    }
    // Castling bytes are from the side to move: us = the side to move.
    let us = usize::from(rec.black);
    (0..2).any(|side| {
        let color = if side == 0 { us } else { 1 - us };
        let (ooo, oo) = (rec.castling[2 * side] != 0, rec.castling[2 * side + 1] != 0);
        let home = if color == 0 { 0 } else { 56 };
        let rook_at = |sq: usize| kind(sq) == Some((color, 3));
        (ooo || oo) && board.king_sq(color) != home + 4 || ooo && !rook_at(home) || oo && !rook_at(home + 7)
    })
}

/// A policy move on the real board.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Lc0Move {
    /// A legal move of the rebuilt board.
    Legal(Mv),
    /// Castling (king to its own rook's square or two files sideways): quiet, not playable on the
    /// rebuilt board, which has no castling rights.
    Castle,
    /// A pawn capturing en passant (diagonal move to an empty square): a capture.
    EnPassant,
    /// Not a legal move of the position.
    Bad,
}

impl Lc0Move {
    /// Captures and promotions, as datagen's noisy filter.
    pub(crate) fn noisy(self) -> bool {
        match self {
            Lc0Move::Legal(m) => m.is_capture() || m.promo().is_some(),
            Lc0Move::EnPassant => true,
            _ => false,
        }
    }
}

/// Policy index `idx` of record `rec` as a move of `board` (the record's rebuilt board).
pub(crate) fn lc0_move(idx: u16, rec: &Lc0Record, board: &Board) -> Lc0Move {
    let Some(&(f, t, promo)) = LC0_POLICY.get(usize::from(idx)) else {
        return Lc0Move::Bad;
    };
    let from = lc0_square(usize::from(f), rec.transform, rec.black);
    let to = lc0_square(usize::from(t), rec.transform, rec.black);
    let us = board.stm;
    let p = board.mailbox[from];
    if p == NO_PIECE || usize::from(p) / 6 != us {
        return Lc0Move::Bad;
    }
    let role = usize::from(p) % 6;
    let target = board.mailbox[to];
    if role == KING && from / 8 == to / 8 && (target == (us * 6 + ROOK) as u8 || (from % 8).abs_diff(to % 8) == 2) {
        return Lc0Move::Castle;
    }
    if role == PAWN && from % 8 != to % 8 && target == NO_PIECE {
        return Lc0Move::EnPassant;
    }
    let last_rank = if us == WHITE { 7 } else { 0 };
    let want = if role == PAWN && to / 8 == last_rank {
        Some(if promo == 0 { KNIGHT } else { usize::from(promo) })
    } else if promo != 0 {
        return Lc0Move::Bad;
    } else {
        None
    };
    board.gen_legal().as_slice().iter().copied().find(|m| m.from() == from && m.to() == to && m.promo() == want).map_or(Lc0Move::Bad, Lc0Move::Legal)
}

/// Centipawns of an Lc0 value q = W - L (side to move) on the trainer's scale:
/// 99 ln((1 + q) / (1 - q)), so sigmoid(cp / 99) = (1 + q) / 2. None for values outside [-1, 1]
/// or not finite; +-infinity for q = +-1.
pub(crate) fn lc0_q_to_cp(q: f32) -> Option<f64> {
    if !q.is_finite() || q.abs() > 1.0 {
        return None;
    }
    let q = f64::from(q);
    Some(LC0_CP_SCALE * ((1.0 + q) / (1.0 - q)).ln())
}

// ==========================================
// CONVERSION
// ==========================================

/// Options of `lc0conv`.
#[derive(Clone, Debug)]
pub(crate) struct Lc0ConvConfig {
    pub(crate) inputs: Vec<PathBuf>,
    pub(crate) out: PathBuf,
    pub(crate) threads: usize,
    pub(crate) score_cap: i32,
    /// Positions with fewer pieces (kings included) are skipped.
    pub(crate) min_pieces: u32,
    pub(crate) dedup_mb: usize,
    /// Stop after this many written positions (0 = all).
    pub(crate) max: u64,
    /// Print the first N written positions as text.
    pub(crate) txt: usize,
    /// Skip every game that starts from a Chess960 / DFRC position (see `lc0_nonstandard_start`).
    pub(crate) std_only: bool,
    /// Scores are multiplied by this many hundredths (100 = as converted; e.g. 90 puts BT4 labels near our calibration).
    pub(crate) cp_scale_pct: u32,
}

#[derive(Default)]
pub(crate) struct Lc0Stats {
    pub(crate) files: AtomicU64,
    pub(crate) members: AtomicU64,
    pub(crate) games: AtomicU64,
    pub(crate) bad_gzip: AtomicU64,
    pub(crate) bad_game: AtomicU64,
    pub(crate) records: AtomicU64,
    pub(crate) v6: AtomicU64,
    pub(crate) v7: AtomicU64,
    pub(crate) canonical: AtomicU64,
    pub(crate) transformed: AtomicU64,
    pub(crate) bad_record: AtomicU64,
    pub(crate) deleted: AtomicU64,
    pub(crate) skip_pieces: AtomicU64,
    pub(crate) skip_check: AtomicU64,
    pub(crate) skip_noisy: AtomicU64,
    pub(crate) skip_badmove: AtomicU64,
    pub(crate) skip_cap: AtomicU64,
    pub(crate) skip_dup: AtomicU64,
    pub(crate) written: AtomicU64,
    /// Written positions by result for the side to move: loss, draw, win.
    pub(crate) wdl: [AtomicU64; 3],
    /// Best moves that were castling (kept as quiet).
    pub(crate) castles: AtomicU64,
    /// Played-move continuity: position i + its played move equals position i + 1.
    pub(crate) cont_checked: AtomicU64,
    pub(crate) cont_ok: AtomicU64,
    /// Sign agreement of best_q and the result over decisive written positions.
    pub(crate) sign_agree: AtomicU64,
    pub(crate) sign_total: AtomicU64,
    /// Written positions whose result_q / result_d are not exactly a win, draw or loss (rescored data).
    pub(crate) soft_result: AtomicU64,
    /// Games that start from a Chess960 / DFRC position, their records, and those written / skipped (std_only).
    pub(crate) games_960: AtomicU64,
    pub(crate) records_960: AtomicU64,
    pub(crate) written_960: AtomicU64,
    pub(crate) skip_960: AtomicU64,
    pub(crate) txt_left: AtomicUsize,
}

fn add(c: &AtomicU64, n: u64) {
    c.fetch_add(n, Ordering::Relaxed);
}

/// Converts one decompressed game (a run of V6 or V7 records); appends the v4 records of the
/// positions that pass the filters to `out`.
pub(crate) fn convert_lc0_game(bytes: &[u8], cfg: &Lc0ConvConfig, dedup: Option<&DedupTable>, st: &Lc0Stats, out: &mut Vec<u8>) {
    if bytes.len() < 4 {
        add(&st.bad_game, 1);
        return;
    }
    let version = u32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes"));
    let Some(size) = lc0_record_bytes(version) else {
        add(&st.bad_game, 1);
        return;
    };
    if !bytes.len().is_multiple_of(size) {
        add(&st.bad_game, 1);
    }
    add(&st.games, 1);
    let parsed: Vec<Option<(Lc0Record, Board)>> = bytes
        .chunks_exact(size)
        .map(|r| {
            let rec = parse_lc0_record(r).ok().filter(|rec| rec.version == version)?;
            Some((rec, lc0_board(&rec)?))
        })
        .collect();
    add(&st.records, parsed.len() as u64);
    add(if version == 6 { &st.v6 } else { &st.v7 }, parsed.len() as u64);
    let nonstd = matches!(parsed.first(), Some(Some((rec, board))) if lc0_nonstandard_start(rec, board));
    if nonstd {
        add(&st.games_960, 1);
        add(&st.records_960, parsed.len() as u64);
        if cfg.std_only {
            add(&st.skip_960, parsed.len() as u64);
            return;
        }
    }
    for (i, entry) in parsed.iter().enumerate() {
        let Some((rec, board)) = entry else {
            add(&st.bad_record, 1);
            continue;
        };
        if rec.format >= 3 {
            add(&st.canonical, 1);
        }
        if rec.transform != 0 {
            add(&st.transformed, 1);
        }
        // Statistics only: does the played move lead to the next record's position?
        if let Some(Some((_, next))) = parsed.get(i + 1) {
            if let Lc0Move::Legal(m) = lc0_move(rec.played_idx, rec, board) {
                let mut b = *board;
                b.make_move(m);
                add(&st.cont_checked, 1);
                if b.mailbox == next.mailbox && b.stm == next.stm {
                    add(&st.cont_ok, 1);
                }
            }
        }
        if rec.deleted {
            add(&st.deleted, 1);
            continue;
        }
        if board.occ[2].count_ones() < cfg.min_pieces {
            add(&st.skip_pieces, 1);
            continue;
        }
        if board.in_check() {
            add(&st.skip_check, 1);
            continue;
        }
        let best = lc0_move(rec.best_idx, rec, board);
        if best == Lc0Move::Bad {
            add(&st.skip_badmove, 1);
            continue;
        }
        if best.noisy() {
            add(&st.skip_noisy, 1);
            continue;
        }
        let Some(cp) = lc0_q_to_cp(rec.best_q) else {
            add(&st.bad_record, 1);
            continue;
        };
        let cp = cp * f64::from(cfg.cp_scale_pct) / 100.0;
        if cp.abs() > f64::from(cfg.score_cap) {
            add(&st.skip_cap, 1);
            continue;
        }
        let stm_result = if rec.result_q > 0.5 {
            1.0
        } else if rec.result_q < -0.5 {
            0.0
        } else {
            0.5
        };
        let mut pr = PosRec::from_board(board, cp.round() as i32, stm_result);
        pr.ply = (i as u64).min(u64::from(PLY_UNKNOWN) - 1) as u16;
        if dedup.is_some_and(|d| d.seen(pr.split_hash())) {
            add(&st.skip_dup, 1);
            continue;
        }
        if best == Lc0Move::Castle {
            add(&st.castles, 1);
        }
        pr.encode_as(DATA_VERSION_V4, out);
        add(&st.written, 1);
        if nonstd {
            add(&st.written_960, 1);
        }
        add(&st.wdl[usize::from(pr.result)], 1);
        let exact = |x: f32, v: f32| (x - v).abs() < 1e-4;
        if !((exact(rec.result_q, 1.0) || exact(rec.result_q, -1.0)) && exact(rec.result_d, 0.0) || exact(rec.result_q, 0.0) && exact(rec.result_d, 1.0)) {
            add(&st.soft_result, 1);
        }
        if pr.result != 1 && rec.best_q.abs() > 0.05 {
            add(&st.sign_total, 1);
            if (rec.best_q > 0.0) == (pr.result == 2) {
                add(&st.sign_agree, 1);
            }
        }
        if take_one(&st.txt_left) {
            let best_uci = match best {
                Lc0Move::Legal(m) => m.to_uci(),
                _ => "O-O".to_string(),
            };
            println!("lc0 | {} | cp {} | q {:.4} d {:.4} | result {} | best {} | ply {} | v{} fmt {} tr {}", board.to_fen(), pr.score, rec.best_q, rec.best_d, stm_result, best_uci, i, rec.version, rec.format, rec.transform);
        }
    }
}

/// Input files: the named .tar / .gz files, and the .tar / .gz files of named folders (natural order).
pub(crate) fn lc0_input_files(args: &[&str]) -> Vec<PathBuf> {
    let mut v = Vec::new();
    for a in args {
        let p = PathBuf::from(a);
        if p.is_dir() {
            let mut files: Vec<PathBuf> = fs::read_dir(&p)
                .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).filter(|f| f.is_file() && matches!(f.extension().and_then(|x| x.to_str()), Some("tar" | "gz"))).collect())
                .unwrap_or_default();
            files.sort_by_key(|f| natural_key(&f.to_string_lossy()));
            v.extend(files);
        } else {
            v.push(p);
        }
    }
    v
}

/// `lc0conv`: converts the input files into one v4 file (refuses to overwrite). Files are shared
/// out to `threads` workers; each game's positions stay together in the output.
pub(crate) fn run_lc0conv(cfg: &Lc0ConvConfig) -> io::Result<Arc<Lc0Stats>> {
    if cfg.out.exists() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} exists", cfg.out.display())));
    }
    let writer = Mutex::new(DataWriter::create(&cfg.out, DATA_VERSION_V4)?);
    let dedup = DedupTable::new(cfg.dedup_mb);
    let st = Arc::new(Lc0Stats::default());
    st.txt_left.store(cfg.txt, Ordering::Relaxed);
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let errors = Mutex::new(Vec::<String>::new());
    let t0 = Instant::now();
    let flush = |buf: &mut Vec<u8>| -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let mut w = writer.lock().expect("writer lock");
        let mut n = (buf.len() / V3_RECORD) as u64;
        if cfg.max > 0 {
            n = n.min(cfg.max.saturating_sub(w.records));
            if w.records + n >= cfg.max {
                stop.store(true, Ordering::Relaxed);
            }
        }
        w.append(&buf[..n as usize * V3_RECORD])?;
        buf.clear();
        Ok(())
    };
    std::thread::scope(|s| {
        for _ in 0..cfg.threads.max(1) {
            s.spawn(|| {
                let mut out = Vec::with_capacity(16 << 20);
                let mut game = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= cfg.inputs.len() || stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let path = &cfg.inputs[i];
                    let mut one = |data: &[u8], out: &mut Vec<u8>| {
                        add(&st.members, 1);
                        match gunzip(data, &mut game, MAX_GAME_BYTES) {
                            Ok(()) => convert_lc0_game(&game, cfg, dedup.as_ref(), &st, out),
                            Err(_) => add(&st.bad_gzip, 1),
                        }
                    };
                    let r = (|| -> io::Result<()> {
                        let mut f = BufReader::with_capacity(8 << 20, File::open(path)?);
                        if path.extension().and_then(|x| x.to_str()) == Some("tar") {
                            let mut pending: io::Result<()> = Ok(());
                            tar_members(&mut f, |name, data| {
                                if name.ends_with(".gz") && pending.is_ok() && !stop.load(Ordering::Relaxed) {
                                    one(data, &mut out);
                                    if out.len() >= 8 << 20 {
                                        pending = flush(&mut out);
                                    }
                                }
                            })?;
                            pending?;
                        } else {
                            let mut data = Vec::new();
                            f.read_to_end(&mut data)?;
                            one(&data, &mut out);
                        }
                        flush(&mut out)
                    })();
                    add(&st.files, 1);
                    if let Err(e) = r {
                        errors.lock().expect("errors lock").push(format!("{}: {}", path.display(), e));
                    }
                    let w = st.written.load(Ordering::Relaxed);
                    println!("info string lc0conv: {}/{} files | {} games | {} written | {:.0} s", st.files.load(Ordering::Relaxed), cfg.inputs.len(), st.games.load(Ordering::Relaxed), w, t0.elapsed().as_secs_f64());
                }
            });
        }
    });
    writer.lock().expect("writer lock").sync()?;
    for e in errors.lock().expect("errors lock").iter() {
        println!("info string lc0conv error: {}", e);
    }
    Ok(st)
}

pub(crate) fn print_lc0_stats(st: &Lc0Stats, out: &Path) {
    let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
    let rec = l(&st.records).max(1) as f64;
    let pct = |c: &AtomicU64| 100.0 * l(c) as f64 / rec;
    let w = l(&st.written).max(1) as f64;
    println!(
        "lc0conv | files {} | members {} | games {} ({} bad gzip, {} bad games) | records {} (v6 {}, v7 {}; canonical {}, transformed {}) | {:.1} records/game",
        l(&st.files),
        l(&st.members),
        l(&st.games),
        l(&st.bad_gzip),
        l(&st.bad_game),
        l(&st.records),
        l(&st.v6),
        l(&st.v7),
        l(&st.canonical),
        l(&st.transformed),
        rec / l(&st.games).max(1) as f64
    );
    println!(
        "lc0conv | skipped: bad {} ({:.2} %) deleted {} few pieces {} ({:.1} %) check {} ({:.1} %) noisy {} ({:.1} %) bad best move {} ({:.3} %) cap {} ({:.1} %) dup {} ({:.1} %) | castling best moves kept {}",
        l(&st.bad_record),
        pct(&st.bad_record),
        l(&st.deleted),
        l(&st.skip_pieces),
        pct(&st.skip_pieces),
        l(&st.skip_check),
        pct(&st.skip_check),
        l(&st.skip_noisy),
        pct(&st.skip_noisy),
        l(&st.skip_badmove),
        pct(&st.skip_badmove),
        l(&st.skip_cap),
        pct(&st.skip_cap),
        l(&st.skip_dup),
        pct(&st.skip_dup),
        l(&st.castles)
    );
    println!(
        "lc0conv | written {} ({:.1} %) to {} | results (side to move) loss {:.1} % draw {:.1} % win {:.1} %, not exact {} | played-move continuity {} of {} ({:.3} %) | sign(best_q) = result in {:.1} % of {} decisive",
        l(&st.written),
        pct(&st.written),
        out.display(),
        100.0 * l(&st.wdl[0]) as f64 / w,
        100.0 * l(&st.wdl[1]) as f64 / w,
        100.0 * l(&st.wdl[2]) as f64 / w,
        l(&st.soft_result),
        l(&st.cont_ok),
        l(&st.cont_checked),
        100.0 * l(&st.cont_ok) as f64 / l(&st.cont_checked).max(1) as f64,
        100.0 * l(&st.sign_agree) as f64 / l(&st.sign_total).max(1) as f64,
        l(&st.sign_total)
    );
    println!(
        "lc0conv | Chess960 / DFRC starts: games {} ({:.1} %), records {} ({:.1} %), written {} ({:.1} % of written), skipped (std_only) {}",
        l(&st.games_960),
        100.0 * l(&st.games_960) as f64 / l(&st.games).max(1) as f64,
        l(&st.records_960),
        pct(&st.records_960),
        l(&st.written_960),
        100.0 * l(&st.written_960) as f64 / w,
        l(&st.skip_960)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds an Lc0 record of `board` (real frame) with the given transform, move indices and labels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_record(board: &Board, version: u32, format: u32, transform: u8, best: &str, played: &str, best_q: f32, result_q: f32) -> Vec<u8> {
        let size = lc0_record_bytes(version).unwrap();
        let mut r = vec![0u8; size];
        r[0..4].copy_from_slice(&version.to_le_bytes());
        r[4..8].copy_from_slice(&format.to_le_bytes());
        let black = board.stm == BLACK;
        let fwd = |sq: usize| {
            let mut s = if black { sq ^ 56 } else { sq };
            if transform & 1 != 0 {
                s ^= 7;
            }
            if transform & 2 != 0 {
                s ^= 56;
            }
            if transform & 4 != 0 {
                s = (s % 8) * 8 + s / 8;
            }
            s
        };
        for i in 0..12 {
            let color = if i < 6 { board.stm } else { 1 - board.stm };
            let mut m = 0u64;
            let mut bb = board.bb(color, i % 6);
            while bb != 0 {
                m |= 1u64 << fwd(pop_lsb(&mut bb));
            }
            let o = OFF_PLANES + 8 * i;
            r[o..o + 8].copy_from_slice(&reverse_bits_in_bytes(m).to_le_bytes());
        }
        if format >= 3 {
            r[OFF_INVARIANCE] = transform | if black { 0x80 } else { 0 };
        } else {
            r[OFF_STM_EP] = u8::from(black);
        }
        r[OFF_RULE50] = board.halfmoves as u8;
        let idx = |uci: &str| -> u16 {
            let sq = |s: &[u8]| usize::from(s[0] - b'a') + 8 * usize::from(s[1] - b'1');
            let u = uci.as_bytes();
            let (f, t) = (fwd(sq(&u[0..2])), fwd(sq(&u[2..4])));
            let promo = match u.get(4) {
                Some(b'q') => QUEEN as u8,
                Some(b'r') => ROOK as u8,
                Some(b'b') => BISHOP as u8,
                _ => 0,
            };
            LC0_POLICY.iter().position(|&e| e == (f as u8, t as u8, promo)).unwrap() as u16
        };
        r[OFF_BEST_IDX..OFF_BEST_IDX + 2].copy_from_slice(&idx(best).to_le_bytes());
        r[OFF_PLAYED_IDX..OFF_PLAYED_IDX + 2].copy_from_slice(&idx(played).to_le_bytes());
        r[OFF_BEST_Q..OFF_BEST_Q + 4].copy_from_slice(&best_q.to_le_bytes());
        r[OFF_RESULT_Q..OFF_RESULT_Q + 4].copy_from_slice(&result_q.to_le_bytes());
        r[OFF_RESULT_D..OFF_RESULT_D + 4].copy_from_slice(&(if result_q == 0.0 { 1.0f32 } else { 0.0 }).to_le_bytes());
        r
    }

    /// A gzip member of stored (uncompressed) deflate blocks.
    pub(crate) fn gzip_stored(payload: &[u8]) -> Vec<u8> {
        let mut g = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
        let mut chunks: Vec<&[u8]> = payload.chunks(65535).collect();
        if chunks.is_empty() {
            chunks.push(&[]);
        }
        for (i, c) in chunks.iter().enumerate() {
            g.push(u8::from(i + 1 == chunks.len()));
            g.extend_from_slice(&(c.len() as u16).to_le_bytes());
            g.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
            g.extend_from_slice(c);
        }
        g.extend_from_slice(&crc32(payload).to_le_bytes());
        g.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        g
    }

    /// A ustar archive of the given members.
    pub(crate) fn tar_of(members: &[(&str, &[u8])]) -> Vec<u8> {
        let mut t = Vec::new();
        for (name, data) in members {
            let mut h = [0u8; 512];
            h[..name.len()].copy_from_slice(name.as_bytes());
            h[100..107].copy_from_slice(b"0000644");
            h[124..135].copy_from_slice(format!("{:011o}", data.len()).as_bytes());
            h[156] = b'0';
            h[257..263].copy_from_slice(b"ustar\0");
            h[148..156].fill(b' ');
            let sum: u32 = h.iter().map(|&x| u32::from(x)).sum();
            h[148..155].copy_from_slice(format!("{:06o}\0", sum).as_bytes());
            t.extend_from_slice(&h);
            t.extend_from_slice(data);
            t.resize(t.len().div_ceil(512) * 512, 0);
        }
        t.resize(t.len() + 1024, 0);
        t
    }

    fn test_cfg() -> Lc0ConvConfig {
        Lc0ConvConfig { inputs: Vec::new(), out: PathBuf::new(), threads: 1, score_cap: 3000, min_pieces: 3, dedup_mb: 0, max: 0, txt: 0, std_only: false, cp_scale_pct: 100 }
    }

    fn decode_all(bytes: &[u8]) -> Vec<PosRec> {
        bytes.as_chunks::<V3_RECORD>().0.iter().map(|r| PosRec::decode_v4(r).unwrap()).collect()
    }

    #[test]
    fn lc0_policy_table_matches_lc0_order() {
        let p = &*LC0_POLICY;
        assert_eq!(p.len(), 1858);
        let uci = |&(f, t, pr): &(u8, u8, u8)| {
            let s = format!("{}{}", sq_name(usize::from(f)), sq_name(usize::from(t)));
            match usize::from(pr) {
                QUEEN => s + "q",
                ROOK => s + "r",
                BISHOP => s + "b",
                _ => s,
            }
        };
        // Entries as listed in lczero-training's policy_index.py.
        let first: Vec<String> = p[..40].iter().map(uci).collect();
        let want = "a1b1 a1c1 a1d1 a1e1 a1f1 a1g1 a1h1 a1a2 a1b2 a1c2 a1a3 a1b3 a1c3 a1a4 a1d4 a1a5 a1e5 a1a6 a1f6 a1a7 a1g7 a1a8 a1h8 b1a1 b1c1 b1d1 b1e1 b1f1 b1g1 b1h1 b1a2 b1b2 b1c2 b1d2 b1a3 b1b3 b1c3 b1d3 b1b4 b1e4";
        assert_eq!(first.join(" "), want);
        let last: Vec<String> = p[1848..].iter().map(uci).collect();
        assert_eq!(last.join(" "), "g7g8b g7h8q g7h8r g7h8b h7g8q h7g8r h7g8b h7h8q h7h8r h7h8b");
        assert_eq!(uci(&p[1792]), "a7a8q");
        assert_eq!(p.iter().filter(|e| e.2 == 0).count(), 1792);
    }

    #[test]
    fn inflate_reads_stored_fixed_and_dynamic_blocks() {
        // Dynamic Huffman: made with Python's gzip.compress(payload, 9, mtime=0).
        let payload: Vec<u8> = (0..60u32).flat_map(|i| format!("{:02} rook takes knight on e5; ", i * i % 97).into_bytes()).collect();
        let hex = "1f8b08000000000002ff9dd2c909c3301005d0565482564b22d5e4609260b02171ffa402bf83cf9f99bfc618bec7b185f3b9adbfb0ed9fd7fb0cc71ed6f6083101abc0e63596966b2cb76bace0ae826f81ce217f053af1b3f66bac67f0012bd0b9e06e2a4ff8ebd844025fc3cfa9fe90e784f72a3efc6cdafc40d6c833a3f7819f0d3a33b21eda3c322bf0907037d0dfa26ee1bdc05fc25d04dfc42606bc77e4d975576e6237b5c883bc2bb374b32375ab4d684b7f87b3ba5e90060000";
        let gz: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
        assert_eq!((gz[10] >> 1) & 3, 2, "the vector uses a dynamic block");
        let mut out = Vec::new();
        gunzip(&gz, &mut out, 1 << 20).unwrap();
        assert_eq!(out, payload);
        assert_eq!(crc32(&payload), 0x5eba_b387);
        let mut bad = gz.clone();
        bad[40] ^= 0x10;
        assert!(gunzip(&bad, &mut out, 1 << 20).is_err());
        assert!(gunzip(&gz[..gz.len() - 5], &mut out, 1 << 20).is_err());
        assert!(gunzip(&gz, &mut out, 100).is_err(), "size limit");

        // Stored blocks, two members back to back.
        let big: Vec<u8> = (0..70_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let mut two = gzip_stored(&big);
        two.extend(gzip_stored(b"tail"));
        gunzip(&two, &mut out, 1 << 20).unwrap();
        assert_eq!(out.len(), 70_004);
        assert_eq!(&out[..70_000], &big[..]);
        assert_eq!(&out[70_000..], b"tail");

        // Fixed Huffman, hand-encoded: literals 'a' 'b' 'c', then length 9 at distance 3, end.
        let mut bits: Vec<u8> = vec![1, 1, 0]; // BFINAL, BTYPE = 01 (LSB first)
        let mut put = |code: u32, len: u32| (0..len).rev().for_each(|k| bits.push(((code >> k) & 1) as u8));
        for c in *b"abc" {
            put(0x30 + u32::from(c), 8);
        }
        put(263 - 256, 7); // length 9
        put(2, 5); // distance 3
        put(0, 7); // end of block
        let mut deflate = vec![0u8; bits.len().div_ceil(8)];
        for (i, &b) in bits.iter().enumerate() {
            deflate[i / 8] |= b << (i % 8);
        }
        let text = b"abcabcabcabc";
        let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
        gz.extend_from_slice(&deflate);
        gz.extend_from_slice(&crc32(text).to_le_bytes());
        gz.extend_from_slice(&(text.len() as u32).to_le_bytes());
        gunzip(&gz, &mut out, 1 << 20).unwrap();
        assert_eq!(out, text);
    }

    #[test]
    fn tar_reader_finds_members_and_checks_headers() {
        let long = "x".repeat(120);
        let t = tar_of(&[("game_000001.gz", b"first"), ("notes.txt", b""), ("game_000002.gz", &[7u8; 1000])]);
        let mut seen = Vec::new();
        let n = tar_members(&mut &t[..], |name, data| seen.push((name.to_string(), data.len()))).unwrap();
        assert_eq!(n, 3);
        assert_eq!(seen, vec![("game_000001.gz".to_string(), 5), ("notes.txt".to_string(), 0), ("game_000002.gz".to_string(), 1000)]);
        // GNU long name entry ('L') names the following member.
        let mut gnu = tar_of(&[("././@LongLink", long.as_bytes())]);
        gnu.truncate(gnu.len() - 1024);
        gnu[156] = b'L';
        gnu[148..156].fill(b' ');
        let sum: u32 = gnu[..512].iter().map(|&x| u32::from(x)).sum();
        gnu[148..155].copy_from_slice(format!("{:06o}\0", sum).as_bytes());
        gnu.extend(tar_of(&[("short.gz", b"abc")]));
        let mut names = Vec::new();
        tar_members(&mut &gnu[..], |name, _| names.push(name.to_string())).unwrap();
        assert_eq!(names, vec![long]);
        let mut bad = t.clone();
        bad[0] ^= 1;
        assert!(tar_members(&mut &bad[..], |_, _| {}).is_err());
    }

    #[test]
    fn lc0_chess960_starts_are_told_apart() {
        let rec_of = |fen: &str, castling: [u8; 4]| {
            let b = Board::from_fen(fen).unwrap();
            let mut rec = parse_lc0_record(&encode_record(&b, 7, 1, 0, "a2a3", "a2a3", 0.0, 0.0)).unwrap();
            rec.castling = castling;
            let board = lc0_board(&rec).unwrap();
            (rec, board)
        };
        let check = |fen: &str, castling: [u8; 4], want: bool| {
            let (rec, board) = rec_of(fen, castling);
            assert_eq!(lc0_nonstandard_start(&rec, &board), want, "{} {:?}", fen, castling);
        };
        // The standard start, with and without rights; a book position after 1.e4 e5 2.Nf3 Nc6 (Black to move: us = Black).
        check("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", [1, 1, 1, 1], false);
        check("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", [0; 4], false);
        check("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b - - 3 3", [1, 1, 1, 1], false);
        // After White castled short: White has no rights, Black keeps both.
        check("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 b - - 5 4", [1, 1, 0, 0], false);
        // Chess960 and DFRC starts (full start positions, back ranks not RNBQKBNR), with or without rights.
        check("bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w - - 0 1", [1, 1, 1, 1], true);
        check("bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w - - 0 1", [0; 4], true);
        check("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/NRBKQBRN w - - 0 1", [0; 4], true);
        // After moves: a right with the king off e1 (White to move: us = White), or the rook out of its corner.
        check("bqnbrkrn/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/BQNBRKRN w - - 0 2", [1, 1, 1, 1], true);
        check("rnbqkbnr/pppppppp/8/8/8/7P/PPPPPPPR/RNBQKBN1 w - - 0 1", [0, 1, 0, 0], true);
    }

    #[test]
    fn lc0_records_convert_to_the_same_positions() {
        let st = Lc0Stats::default();
        let cfg = test_cfg();
        // A short game from the start position (castling rights: no transform), V6 and V7.
        let start = Board::startpos();
        let mut after = start;
        let e4 = start.gen_legal().as_slice().iter().copied().find(|m| m.to_uci() == "e2e4").unwrap();
        after.make_move(e4);
        for (version, format) in [(6, 3), (7, 5), (6, 1)] {
            let mut game = encode_record(&start, version, format, 0, "e2e4", "e2e4", 0.1, -1.0);
            game.extend(encode_record(&after, version, format, 0, "e7e5", "c7c5", -0.05, 1.0));
            let mut out = Vec::new();
            convert_lc0_game(&game, &cfg, None, &st, &mut out);
            let got = decode_all(&out);
            assert_eq!(got.len(), 2);
            let mut want0 = PosRec::from_board(&start, lc0_q_to_cp(0.1).unwrap().round() as i32, 0.0);
            want0.ply = 0;
            let mut want1 = PosRec::from_board(&after, lc0_q_to_cp(-0.05).unwrap().round() as i32, 1.0);
            want1.ply = 1;
            assert_eq!(got, vec![want0, want1], "version {} format {}", version, format);
        }
        assert_eq!(st.cont_ok.load(Ordering::Relaxed), 3);
        assert_eq!(st.cont_checked.load(Ordering::Relaxed), 3);
        assert_eq!(lc0_q_to_cp(0.1).unwrap().round(), 20.0);
        // cp_scale: the scores scaled (q 0.5 is 109 cp; 90 hundredths give 98), nothing else changes.
        let game = encode_record(&start, 7, 1, 0, "e2e4", "e2e4", 0.5, 0.0);
        let mut out = Vec::new();
        convert_lc0_game(&game, &Lc0ConvConfig { cp_scale_pct: 90, ..test_cfg() }, None, &Lc0Stats::default(), &mut out);
        let got = decode_all(&out);
        assert_eq!(lc0_q_to_cp(0.5).unwrap().round(), 109.0);
        assert_eq!((got.len(), got[0].score, got[0].result), (1, 98, 1));

        // Pawnless, no castling: every transform, both sides to move, gives the same position.
        for fen in ["8/8/5k2/8/8/2KR4/8/7n w - - 3 60", "8/8/5k2/8/8/2KR4/8/7n b - - 3 60"] {
            let b = Board::from_fen(fen).unwrap();
            let best = if b.stm == WHITE { "d3d4" } else { "f6e6" };
            let mut want = PosRec::from_board(&b, lc0_q_to_cp(0.25).unwrap().round() as i32, 0.5);
            want.ply = 0;
            for t in 0..8u8 {
                let rec = encode_record(&b, 7, 3, t, best, best, 0.25, 0.0);
                assert_eq!(parse_lc0_record(&rec).unwrap().transform, t);
                let mut out = Vec::new();
                convert_lc0_game(&rec, &cfg, None, &st, &mut out);
                assert_eq!(decode_all(&out), vec![want], "{} transform {}", fen, t);
            }
        }

        // Filters: a capture, a promotion (plain index = knight; q suffix = queen), check, a
        // decided q, and a best move that is not legal.
        let cases = [
            ("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "e4d5", 0.0f32, "noisy"),
            ("8/P5k1/8/8/8/8/6K1/8 w - - 0 70", "a7a8", 0.9, "noisy"),
            ("8/P5k1/8/8/8/8/6K1/8 w - - 0 70", "a7a8q", 0.9, "noisy"),
            ("4k3/8/8/8/8/8/4q3/4K3 w - - 0 50", "e1e2", -0.3, "check"),
            ("8/8/5k2/8/8/2KR4/8/8 w - - 0 60", "d3d8", 1.0, "cap"),
            ("8/8/5k2/8/8/2KR4/8/8 w - - 0 60", "d3h7", 0.5, "bad"),
        ];
        for (fen, best, q, why) in cases {
            let b = Board::from_fen(fen).unwrap();
            let before = [st.skip_noisy.load(Ordering::Relaxed), st.skip_check.load(Ordering::Relaxed), st.skip_cap.load(Ordering::Relaxed), st.skip_badmove.load(Ordering::Relaxed)];
            let rec = encode_record(&b, 6, 3, 0, best, best, q, 0.0);
            let r = parse_lc0_record(&rec).unwrap();
            if best == "a7a8q" {
                assert_eq!(lc0_move(r.best_idx, &r, &lc0_board(&r).unwrap()), Lc0Move::Legal(b.gen_legal().as_slice().iter().copied().find(|m| m.to_uci() == "a7a8q").unwrap()));
            }
            if best == "a7a8" {
                assert!(matches!(lc0_move(r.best_idx, &r, &lc0_board(&r).unwrap()), Lc0Move::Legal(m) if m.promo() == Some(KNIGHT)));
            }
            let mut out = Vec::new();
            convert_lc0_game(&rec, &cfg, None, &st, &mut out);
            assert!(out.is_empty(), "{} {}", fen, best);
            let after = [st.skip_noisy.load(Ordering::Relaxed), st.skip_check.load(Ordering::Relaxed), st.skip_cap.load(Ordering::Relaxed), st.skip_badmove.load(Ordering::Relaxed)];
            let k = ["noisy", "check", "cap", "bad"].iter().position(|&w| w == why).unwrap();
            assert_eq!(after[k], before[k] + 1, "{} {} should be skipped as {}", fen, best, why);
        }

        // Fewer pieces than min_pieces: skipped.
        let few = Board::from_fen("8/8/5k2/8/8/2KR4/8/7n w - - 3 60").unwrap();
        let rec = encode_record(&few, 6, 3, 0, "d3d4", "d3d4", 0.2, 0.0);
        let mut out = Vec::new();
        convert_lc0_game(&rec, &Lc0ConvConfig { min_pieces: 6, ..test_cfg() }, None, &st, &mut out);
        assert!(out.is_empty());
        assert_eq!(st.skip_pieces.load(Ordering::Relaxed), 1);

        // Castling as the best move is quiet: kept.
        let b = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 20").unwrap();
        let rec = encode_record(&b, 6, 3, 0, "e1h1", "e1h1", 0.0, 0.0);
        let mut out = Vec::new();
        convert_lc0_game(&rec, &cfg, None, &st, &mut out);
        assert_eq!(decode_all(&out).len(), 1);
    }

    #[test]
    fn lc0conv_converts_a_tar_of_games_end_to_end() {
        let dir = std::env::temp_dir().join(format!("rnnue_lc0conv_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let start = Board::startpos();
        let mut game = encode_record(&start, 7, 3, 0, "d2d4", "d2d4", 0.05, 0.0);
        let mut b = start;
        b.make_move(start.gen_legal().as_slice().iter().copied().find(|m| m.to_uci() == "d2d4").unwrap());
        game.extend(encode_record(&b, 7, 3, 0, "g8f6", "g8f6", -0.02, 0.0));
        let tar = tar_of(&[("game_000001.gz", &gzip_stored(&game)), ("game_000002.gz", b"not gzip"), ("readme", b"x")]);
        let input = dir.join("t.tar");
        fs::write(&input, &tar).unwrap();
        let out = dir.join("o.bin");
        let cfg = Lc0ConvConfig { inputs: lc0_input_files(&[dir.to_str().unwrap()]), out: out.clone(), threads: 2, score_cap: 3000, min_pieces: 6, dedup_mb: 1, max: 0, txt: 0, std_only: false, cp_scale_pct: 100 };
        assert_eq!(cfg.inputs, vec![input]);
        let st = run_lc0conv(&cfg).unwrap();
        assert_eq!(st.written.load(Ordering::Relaxed), 2);
        assert_eq!(st.bad_gzip.load(Ordering::Relaxed), 1);
        let mut r = SampleReader::open(&out).unwrap();
        let mut recs = Vec::new();
        r.read_chunk(10, &mut recs).unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[1].ply, 1);
        assert_eq!(recs[1].to_board().unwrap().to_fen(), b.to_fen().replace(" KQkq ", " - ").replace(" d3 ", " - "));
        assert!(run_lc0conv(&cfg).is_err(), "refuses to overwrite");
        let _ = fs::remove_dir_all(&dir);
    }
}
