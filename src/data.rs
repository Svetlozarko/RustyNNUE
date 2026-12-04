//! Training-data formats (v4 / v3 / v2 / headerless legacy), the append-safe `DataWriter`, the
//! streaming `SampleReader`, text conversion / export, the deterministic validation split and
//! training-file discovery.

use crate::*;

// ==========================================
// TRAINING DATA FORMAT v3 / v4 — compact positions, architecture-independent
// ==========================================
//
// Header (16 bytes): "RNNUEDAT" | u32 version | u32 record size.
// v3 record (32 bytes): occupancy u64 LE | 16 bytes of piece nibbles (piece12 per occupied
//   square, ascending square order, low nibble first) | stm u8 | result u8 (0 loss, 1 draw,
//   2 win for the side to move) | score i16 LE (cp, side to move) | halfmove clock u8 (0..=100;
//   0 in files written before 6.2) | 3 zero bytes. Readers ignore the padding bytes.
// v4 record (32 bytes, 6.4): identical to v3 in bytes 0..29, plus the game ply u16 LE in bytes
//   29..31 (plies since the self-play game started, 0xFFFF = unknown) and one reserved zero byte.
//   v4 is opt-in (`datagen ... format=v4`); v3 stays the default output and is read everywhere.
// Storing positions instead of features keeps data valid across every NNUE layout. v2
// (136-byte feature records) and headerless legacy files are still read: their "us" feature
// list is decoded back into a position (exact up to the colour flip and horizontal mirror
// the feature set is invariant to).

/// Magic of every headered training-data file.
pub(crate) const DATA_MAGIC: &[u8; 8] = b"RNNUEDAT";
/// Header: magic, u32 version, u32 record size.
pub(crate) const DATA_HEADER_BYTES: usize = 16;
/// The default output version (v3) and the opt-in v4 (with the game ply).
pub(crate) const DATA_VERSION: u32 = 3;
pub(crate) const DATA_VERSION_V4: u32 = 4;
/// Record sizes: v3 / v4 positions (32 bytes) and v2 feature records (136 bytes).
pub(crate) const V3_RECORD: usize = 32;
pub(crate) const V2_RECORD: usize = 136;
/// `PosRec::ply` of records that do not carry a game ply (v2 / v3 / legacy).
pub(crate) const PLY_UNKNOWN: u16 = u16::MAX;

#[derive(Clone, Copy, Debug)]
pub(crate) struct PosRec {
    pub(crate) occ: u64,
    pub(crate) pcs: [u8; 16],
    pub(crate) stm: u8,
    pub(crate) result: u8,
    pub(crate) score: i16,
    /// 50-move counter of the recorded position (0..=100); 0 for pre-6.2 / v2 / legacy data.
    pub(crate) halfmoves: u8,
    /// Plies since the self-play game started (v4 only); `PLY_UNKNOWN` otherwise.
    pub(crate) ply: u16,
    /// Fixed target from legacy files (NaN when score/result are available).
    pub(crate) target: f32,
}

/// Records are equal when every stored field is (the legacy target compares by bit pattern,
/// so the NaN "no target" marker equals itself).
impl PartialEq for PosRec {
    fn eq(&self, o: &Self) -> bool {
        (self.occ, self.pcs, self.stm, self.result, self.score, self.halfmoves, self.ply, self.target.to_bits())
            == (o.occ, o.pcs, o.stm, o.result, o.score, o.halfmoves, o.ply, o.target.to_bits())
    }
}

impl PosRec {
    pub(crate) fn from_board(b: &Board, stm_score: i32, stm_result: f32) -> Self {
        let mut pcs = [0u8; 16];
        let mut occ = b.occ[2];
        let mut i = 0;
        while occ != 0 {
            let sq = pop_lsb(&mut occ);
            pcs[i / 2] |= b.mailbox[sq] << (4 * (i % 2));
            i += 1;
        }
        Self {
            occ: b.occ[2],
            pcs,
            stm: b.stm as u8,
            result: (stm_result * 2.0).round().clamp(0.0, 2.0) as u8,
            score: stm_score.clamp(-32_000, 32_000) as i16,
            halfmoves: b.halfmoves.min(100) as u8,
            ply: PLY_UNKNOWN,
            target: f32::NAN,
        }
    }

    /// v3 encoding (the ply is not stored).
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        self.encode_as(DATA_VERSION, out);
    }

    /// 32-byte encoding for data version 3 or 4.
    pub(crate) fn encode_as(&self, version: u32, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.occ.to_le_bytes());
        out.extend_from_slice(&self.pcs);
        out.push(self.stm);
        out.push(self.result);
        out.extend_from_slice(&self.score.to_le_bytes());
        out.push(self.halfmoves);
        if version >= DATA_VERSION_V4 {
            out.extend_from_slice(&self.ply.to_le_bytes());
            out.push(0);
        } else {
            out.extend_from_slice(&[0; 3]);
        }
    }

    /// (piece12, square) pairs; None if the record is malformed.
    pub(crate) fn pieces(&self) -> Option<([(u8, u8); MAX_ACTIVE], usize)> {
        let mut out = [(0u8, 0u8); MAX_ACTIVE];
        let n = self.occ.count_ones() as usize;
        if n > MAX_ACTIVE {
            return None;
        }
        let mut occ = self.occ;
        let mut kings = [0u8; 2];
        for (i, slot) in out.iter_mut().enumerate().take(n) {
            let sq = pop_lsb(&mut occ);
            let p = (self.pcs[i / 2] >> (4 * (i % 2))) & 15;
            if p >= 12 {
                return None;
            }
            if p as usize % 6 == KING {
                kings[p as usize / 6] += 1;
            }
            *slot = (p, sq as u8);
        }
        (kings == [1, 1] && self.stm <= 1).then_some((out, n))
    }

    pub(crate) fn decode_v3(r: &[u8]) -> Option<Self> {
        let rec = Self {
            occ: u64::from_le_bytes(r[0..8].try_into().ok()?),
            pcs: r[8..24].try_into().ok()?,
            stm: r[24],
            result: r[25],
            score: i16::from_le_bytes([r[26], r[27]]),
            halfmoves: r[28].min(100),
            ply: PLY_UNKNOWN,
            target: f32::NAN,
        };
        (rec.result <= 2 && rec.pieces().is_some()).then_some(rec)
    }

    pub(crate) fn decode_v4(r: &[u8]) -> Option<Self> {
        let mut rec = Self::decode_v3(r)?;
        rec.ply = u16::from_le_bytes([r[29], r[30]]);
        Some(rec)
    }

    /// Rebuilds a position from a v2/legacy record's side-to-move feature list.
    pub(crate) fn decode_v2(r: &[u8], legacy: bool) -> Option<Self> {
        let count = r[128] as usize;
        if count > MAX_ACTIVE {
            return None;
        }
        let mut b = Board::empty();
        for i in 0..count {
            let f = u16::from_le_bytes([r[2 * i], r[2 * i + 1]]) as usize;
            if f >= 16 * 768 {
                return None;
            }
            let (enemy, role, sq) = ((f / 384) % 2, (f / 64) % 6, f % 64);
            if b.mailbox[sq] != NO_PIECE {
                return None;
            }
            b.put(enemy * 6 + role, sq);
        }
        if b.bb(WHITE, KING).count_ones() != 1 || b.bb(BLACK, KING).count_ones() != 1 {
            return None;
        }
        let mut rec = Self::from_board(&b, 0, 0.5);
        if legacy {
            let t = f32::from_le_bytes([r[132], r[133], r[134], r[135]]);
            if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                return None;
            }
            rec.target = t;
        } else {
            if r[130] > 2 {
                return None;
            }
            rec.result = r[130];
            rec.score = i16::from_le_bytes([r[132], r[133]]);
        }
        Some(rec)
    }

    /// The pieces placed on an otherwise empty board (no castling, no en passant), with the
    /// side to move and the 50-move clock. No legality check (see `to_board`).
    pub(crate) fn raw_board(&self) -> Option<Board> {
        let (pieces, n) = self.pieces()?;
        let mut b = Board::empty();
        for &(p, sq) in &pieces[..n] {
            b.put(p as usize, sq as usize);
        }
        if self.stm == 1 {
            b.stm = BLACK;
            b.h.key ^= ZOB.side;
        }
        b.halfmoves = u16::from(self.halfmoves);
        Some(b)
    }

    /// Rebuilds the board: pieces, side to move and the 50-move clock (no castling rights, no
    /// en-passant square — exactly the information the network sees). Round-trips through FEN so
    /// every incremental hash is recomputed and illegal positions (side not to move in check)
    /// are rejected.
    pub(crate) fn to_board(self) -> Option<Board> {
        Board::from_fen(&self.raw_board()?.to_fen())
    }

    /// Side to move in check (fast: no FEN round trip). None for malformed records.
    pub(crate) fn in_check(&self) -> Option<bool> {
        Some(self.raw_board()?.in_check())
    }

    /// Deterministic hash of the position (pieces + side to move), independent of file order,
    /// game and score: duplicate positions always fall on the same side of the train /
    /// validation split, so the held-out set never leaks through repeated positions.
    pub(crate) fn split_hash(&self) -> u64 {
        let lo = u64::from_le_bytes(self.pcs[..8].try_into().unwrap_or([0; 8]));
        let hi = u64::from_le_bytes(self.pcs[8..].try_into().unwrap_or([0; 8]));
        splitmix64(splitmix64(self.occ) ^ splitmix64(lo) ^ splitmix64(hi ^ u64::from(self.stm)))
    }

    #[inline(always)]
    pub(crate) fn in_validation(&self, threshold: u64) -> bool {
        self.split_hash() < threshold
    }

    /// Search score with the engine's 50-move damping undone: recorded scores already passed
    /// through `damp_fifty` (factor (200 - hm) / 200), and `finalize_nnue` applies it again at
    /// inference, so the net must learn the undamped value. hm <= 100 keeps the divisor >= 100.
    pub(crate) fn undamped_score(&self) -> i32 {
        let hm = i32::from(self.halfmoves.min(100));
        (i32::from(self.score) * 200 / (200 - hm)).clamp(-EVAL_MAX, EVAL_MAX)
    }
}

/// Writes the default (v3) header.
pub(crate) fn write_data_header(out: &mut impl Write) -> io::Result<()> {
    write_data_header_v(out, DATA_VERSION)
}

/// Writes a header for data `version` (3 or 4).
pub(crate) fn write_data_header_v(out: &mut impl Write, version: u32) -> io::Result<()> {
    out.write_all(DATA_MAGIC)?;
    out.write_all(&version.to_le_bytes())?;
    out.write_all(&(V3_RECORD as u32).to_le_bytes())
}

// ==========================================
// APPEND-SAFE WRITER
// ==========================================

/// Writes complete 32-byte records straight into the final file (no temporary file): a crash
/// can at most leave a partial record at the very end, which every reader ignores and
/// `open_append` truncates away before appending.
pub(crate) struct DataWriter {
    pub(crate) file: File,
    pub(crate) version: u32,
    pub(crate) records: u64,
}

impl DataWriter {
    /// Creates (or truncates) `path` and writes the header.
    pub(crate) fn create(path: &Path, version: u32) -> io::Result<Self> {
        let mut file = File::create(path)?;
        write_data_header_v(&mut file, version)?;
        file.sync_data()?;
        Ok(Self { file, version, records: 0 })
    }

    /// Opens an existing v3 / v4 file for appending. A torn final record (partial bytes from a
    /// crash) is cut off so new records stay aligned. Returns the writer; `records` holds the
    /// complete records already present.
    pub(crate) fn open_append(path: &Path) -> io::Result<Self> {
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        let len = file.metadata()?.len();
        let mut head = [0u8; DATA_HEADER_BYTES];
        if len < DATA_HEADER_BYTES as u64 {
            return Err(bad(format!("{}: no data header", path.display())));
        }
        file.read_exact(&mut head)?;
        let version = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
        let rec = u32::from_le_bytes([head[12], head[13], head[14], head[15]]) as usize;
        if &head[..8] != DATA_MAGIC || rec != V3_RECORD || !(3..=4).contains(&version) {
            return Err(bad(format!("{}: not an appendable v3 / v4 data file", path.display())));
        }
        let records = (len - DATA_HEADER_BYTES as u64) / V3_RECORD as u64;
        let whole = DATA_HEADER_BYTES as u64 + records * V3_RECORD as u64;
        if whole != len {
            file.set_len(whole)?;
        }
        file.seek(io::SeekFrom::Start(whole))?;
        Ok(Self { file, version, records })
    }

    /// Appends complete records (`bytes.len()` must be a multiple of 32).
    pub(crate) fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
        debug_assert!(bytes.len().is_multiple_of(V3_RECORD));
        self.file.write_all(bytes)?;
        self.records += (bytes.len() / V3_RECORD) as u64;
        Ok(())
    }

    /// Pushes everything written so far to the operating system and the disk.
    pub(crate) fn sync(&mut self) -> io::Result<()> {
        self.file.flush()?;
        self.file.sync_data()
    }
}

// ==========================================
// STREAMING DATA LOADER (v4 / v3 / v2 / legacy / txt)
// ==========================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DataFormat {
    V4,
    V3,
    V2,
    Legacy,
}

impl DataFormat {
    /// Data version written for records of this format by tools that preserve the format.
    pub(crate) fn out_version(self) -> u32 {
        if self == DataFormat::V4 {
            DATA_VERSION_V4
        } else {
            DATA_VERSION
        }
    }
}

#[inline]
pub(crate) fn decode_record(fmt: DataFormat, r: &[u8]) -> Option<PosRec> {
    match fmt {
        DataFormat::V4 => PosRec::decode_v4(r),
        DataFormat::V3 => PosRec::decode_v3(r),
        DataFormat::V2 => PosRec::decode_v2(r, false),
        DataFormat::Legacy => PosRec::decode_v2(r, true),
    }
}

/// Streaming reader of every supported format: `open` detects v4 / v3 / v2 / headerless
/// legacy (unknown versions, truncated headers and unrecognised files are errors),
/// `read_chunk` decodes records and silently drops malformed ones, a torn final record is
/// ignored.
pub(crate) struct SampleReader {
    pub(crate) reader: BufReader<File>,
    pub(crate) format: DataFormat,
    pub(crate) record: usize,
    /// Complete records left; a trailing partial record (torn write) is never counted.
    pub(crate) remaining: u64,
    /// Complete records in the file.
    pub(crate) total: u64,
}

impl SampleReader {
    pub(crate) fn open(path: &Path) -> io::Result<Self> {
        let len = fs::metadata(path)?.len();
        let mut head = [0u8; DATA_HEADER_BYTES];
        let has_header = len >= DATA_HEADER_BYTES as u64 && {
            File::open(path)?.read_exact(&mut head)?;
            &head[..8] == DATA_MAGIC
        };
        let mut reader = BufReader::with_capacity(8 << 20, File::open(path)?);
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        if has_header {
            reader.read_exact(&mut head)?;
            let ver = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
            let rec = u32::from_le_bytes([head[12], head[13], head[14], head[15]]) as usize;
            let format = match (ver, rec) {
                (4, V3_RECORD) => DataFormat::V4,
                (3, V3_RECORD) => DataFormat::V3,
                (2, V2_RECORD) => DataFormat::V2,
                _ => return Err(bad(format!("{}: unsupported data v{} / {} bytes", path.display(), ver, rec))),
            };
            let total = (len - DATA_HEADER_BYTES as u64) / rec as u64;
            Ok(Self { reader, format, record: rec, remaining: total, total })
        } else if len.is_multiple_of(V2_RECORD as u64) && len > 0 {
            let total = len / V2_RECORD as u64;
            Ok(Self { reader, format: DataFormat::Legacy, record: V2_RECORD, remaining: total, total })
        } else {
            Err(bad(format!("{}: unrecognised training data", path.display())))
        }
    }

    pub(crate) fn count(path: &Path) -> u64 {
        Self::open(path).map_or(0, |r| r.remaining)
    }

    /// Up to `max` raw records (complete records only) appended to `out`; returns the count.
    pub(crate) fn read_raw(&mut self, max: usize, out: &mut Vec<u8>) -> io::Result<usize> {
        let n = (max as u64).min(self.remaining) as usize;
        if n == 0 {
            return Ok(0);
        }
        let start = out.len();
        out.resize(start + n * self.record, 0);
        self.reader.read_exact(&mut out[start..])?;
        self.remaining -= n as u64;
        Ok(n)
    }

    /// Skips `n` records.
    pub(crate) fn skip(&mut self, n: u64) -> io::Result<()> {
        let n = n.min(self.remaining);
        self.reader.seek_relative((n * self.record as u64) as i64)?;
        self.remaining -= n;
        Ok(())
    }

    /// Reads up to `max` records and appends the valid ones to `out`; returns the number of
    /// records consumed (valid or not).
    pub(crate) fn read_chunk(&mut self, max: usize, out: &mut Vec<PosRec>) -> io::Result<usize> {
        let mut buf = Vec::new();
        let n = self.read_raw(max, &mut buf)?;
        let fmt = self.format;
        out.par_extend(buf.par_chunks_exact(self.record).filter_map(|r| decode_record(fmt, r)));
        Ok(n)
    }
}

/// Converts "fen | white_cp | white_result" text to a v3 binary file.
pub(crate) fn convert_txt_to_bin(txt: &Path, bin: &Path) -> io::Result<usize> {
    let reader = BufReader::with_capacity(8 << 20, File::open(txt)?);
    let tmp = bin.with_extension("bin.tmp");
    let mut out = BufWriter::with_capacity(8 << 20, File::create(&tmp)?);
    write_data_header(&mut out)?;
    let mut total = 0usize;
    let mut lines_iter = reader.lines().map_while(Result::ok).peekable();
    while lines_iter.peek().is_some() {
        let lines: Vec<String> = lines_iter.by_ref().take(1 << 20).collect();
        let recs: Vec<PosRec> = lines
            .par_iter()
            .filter_map(|line| {
                let mut parts = line.split('|');
                let b = Board::from_fen(parts.next()?.trim())?;
                let white_cp: f32 = parts.next()?.trim().parse().ok()?;
                let white_res: f32 = parts.next()?.trim().parse().ok()?;
                let (cp, res) = if b.stm == WHITE { (white_cp, white_res) } else { (-white_cp, 1.0 - white_res) };
                Some(PosRec::from_board(&b, cp as i32, res))
            })
            .collect();
        let mut buf = Vec::with_capacity(recs.len() * V3_RECORD);
        for r in &recs {
            r.encode(&mut buf);
        }
        out.write_all(&buf)?;
        total += recs.len();
    }
    out.flush()?;
    drop(out);
    fs::rename(&tmp, bin)?;
    Ok(total)
}

/// SplitMix64 finaliser (used for the deterministic validation split and seeded RNGs).
#[inline(always)]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Small deterministic, serialisable RNG (SplitMix64 stream) for reproducible shuffles,
/// opening selection and resumable training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SeedRng(pub(crate) u64);

impl SeedRng {
    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, n) (n > 0), by 128-bit multiply-high.
    #[inline]
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next_u64()) * u128::from(n)) >> 64) as u64
    }

    /// Fisher-Yates shuffle.
    pub(crate) fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            v.swap(i, j);
        }
    }

    /// A seed from the clock (for runs where no seed was given).
    pub(crate) fn from_time() -> Self {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        Self(splitmix64(t ^ u64::from(std::process::id()) << 32))
    }
}

/// Split threshold for a dataset: about `target` positions, never less than 0.1% nor more
/// than 2% of the data. A record is held out iff `split_hash() < threshold`.
pub(crate) fn validation_threshold_for(total: u64, target: u64) -> u64 {
    if target == 0 {
        return 0;
    }
    let frac = (target as f64 / total.max(1) as f64).clamp(0.001, 0.02);
    (frac * u64::MAX as f64) as u64
}

/// Writes `fen | white_cp | white_result` lines (the `datagen_txt` / bullet text format) from any
/// v4 / v3 / v2 data file. Scores are written with the 50-move damping undone and the FEN
/// carries half-move clock 0, so the export is exactly what the net should learn and
/// re-importing it with `convert_txt_to_bin` cannot undo the damping twice. Legacy records that
/// only store a blended target are skipped. Returns the number of lines written.
pub(crate) fn export_text(src: &Path, dst: &Path) -> io::Result<usize> {
    let mut reader = SampleReader::open(src)?;
    let tmp = dst.with_extension("txt.tmp");
    let mut w = BufWriter::with_capacity(8 << 20, File::create(&tmp)?);
    let (mut buf, mut n) = (Vec::new(), 0usize);
    while reader.read_chunk(1 << 20, &mut buf)? > 0 {
        let lines: Vec<String> = buf
            .par_iter()
            .filter_map(|r| {
                if r.target.is_finite() {
                    return None; // legacy fixed-target record: no score / result to export
                }
                let mut b = PosRec { halfmoves: 0, ..*r }.to_board()?;
                b.halfmoves = 0;
                let white = b.stm == WHITE;
                let cp = r.undamped_score();
                let res = f32::from(r.result) * 0.5;
                Some(format!("{} | {} | {:.1}", b.to_fen(), if white { cp } else { -cp }, if white { res } else { 1.0 - res }))
            })
            .collect();
        for l in &lines {
            writeln!(w, "{}", l)?;
        }
        n += lines.len();
        buf.clear();
    }
    w.flush()?;
    drop(w);
    fs::rename(&tmp, dst)?;
    Ok(n)
}

/// Natural ordering key: "gen10" sorts after "gen9" (digit runs compare numerically).
pub(crate) fn natural_key(s: &str) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let mut text = String::new();
    let mut num: Option<u64> = None;
    for c in s.chars() {
        match (c.to_digit(10), num) {
            (Some(d), Some(n)) => num = Some(n.saturating_mul(10).saturating_add(u64::from(d))),
            (Some(d), None) => num = Some(u64::from(d)),
            (None, Some(n)) => {
                out.push((std::mem::take(&mut text), n));
                num = None;
                text.push(c);
            }
            (None, None) => text.push(c),
        }
    }
    out.push((text, num.unwrap_or(0)));
    out
}

/// `training_data*.bin` files in `dir` (text files are converted to a `.txt.bin` cache once),
/// in natural order so generation N + 1 follows generation N.
pub(crate) fn discover_training_files_in(dir: &Path) -> Vec<PathBuf> {
    let mut bins = Vec::new();
    let mut txts = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("training_data") || entry.metadata().map(|m| m.len() == 0).unwrap_or(true) {
                continue;
            }
            if name.ends_with(".bin") {
                bins.push(dir.join(&name));
            } else if name.ends_with(".txt") {
                txts.push(dir.join(&name));
            }
        }
    }
    for txt in txts {
        let t = txt.to_string_lossy().to_string();
        let stem_bin = PathBuf::from(format!("{}.bin", t.trim_end_matches(".txt")));
        let cache = PathBuf::from(format!("{}.bin", t));
        if stem_bin.exists() || cache.exists() {
            continue;
        }
        print!("[TRAIN] converting {} -> {} ... ", txt.display(), cache.display());
        let _ = io::stdout().flush();
        match convert_txt_to_bin(&txt, &cache) {
            Ok(n) => {
                println!("{} positions", n);
                bins.push(cache);
            }
            Err(e) => println!("failed: {}", e),
        }
    }
    bins.sort_by_key(|p| natural_key(&p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()));
    bins
}
